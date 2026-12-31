"""Stage 1 - de novo backbone generation.

Generates small alpha-helical bundle backbones, the canonical de novo
mini-binder scaffold class (Cao et al., Nature 2022 used 55-65 residue
3-helix bundles and related topologies).

Method:
  1. NeRF chain building from ideal bond geometry + torsions.
  2. Helices placed parametrically on a superhelical frame (Crick-style:
     radius R0, supercoil pitch, per-helix phase, up/down register).
  3. Loops closed analytically with CCD (Canutescu & Dunbrack, Protein Sci
     2003), so the output is one continuous, chemically valid chain.

This stands in for RFdiffusion. It is the pre-diffusion approach to the same
problem and it runs on a CPU in milliseconds per backbone, which is what makes
a ten-thousand-design funnel demonstrable without a GPU cluster. The stage is
behind the `BackboneGenerator` interface so RFdiffusion can be dropped in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import geom, pdb

# Ideal protein backbone geometry (Engh & Huber 1991)
B_N_CA, B_CA_C, B_C_N = 1.458, 1.525, 1.329
A_N_CA_C, A_CA_C_N, A_C_N_CA = 111.2, 116.2, 121.7

HELIX_PHI, HELIX_PSI = -57.8, -47.0
SHEET_PHI, SHEET_PSI = -139.0, 135.0

# Loop torsion library: (phi, psi) basins sampled by real loops.
# alpha_R, alpha_L, beta, PPII, bridge - covers the accessible Ramachandran map
LOOP_BASINS = np.array([
    [-63.0, -42.0],    # alpha_R
    [57.0, 40.0],      # alpha_L  (Gly/Asn)
    [-120.0, 130.0],   # beta
    [-75.0, 150.0],    # PPII
    [-90.0, 0.0],      # bridge
    [-140.0, 70.0],    # extended-ish
])
LOOP_BASIN_W = np.array([0.30, 0.12, 0.23, 0.20, 0.10, 0.05])


def _nerf(a, b, c, bond, angle_deg, torsion_deg):
    """Place atom D from A,B,C given internal coordinates."""
    ang = np.deg2rad(angle_deg)
    tor = np.deg2rad(torsion_deg)
    # local position
    d = np.array([bond * np.cos(np.pi - ang),
                  bond * np.sin(np.pi - ang) * np.cos(tor),
                  bond * np.sin(np.pi - ang) * np.sin(tor)])
    bc = c - b
    bc /= np.linalg.norm(bc) + 1e-9
    ab = b - a
    n = np.cross(ab, bc)
    nn = np.linalg.norm(n)
    if nn < 1e-7:
        # colinear seed; pick an arbitrary perpendicular
        tmp = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(tmp, bc)) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0])
        n = np.cross(tmp, bc)
        nn = np.linalg.norm(n)
    n /= nn
    M = np.stack([bc, np.cross(n, bc), n], axis=1)
    return c + M @ d


def build_backbone(phis, psis, omegas=None):
    """Build N/CA/C coordinates for a chain from torsion angles.

    phis[0] and psis[-1] are unused (no preceding/following residue), but are
    accepted so the arrays line up with residue index.
    """
    n = len(phis)
    if omegas is None:
        omegas = np.full(n, 180.0)
    N = np.zeros((n, 3)); CA = np.zeros((n, 3)); C = np.zeros((n, 3))

    # seed the first residue in a canonical frame
    N[0] = np.array([0.0, 0.0, 0.0])
    CA[0] = np.array([B_N_CA, 0.0, 0.0])
    ang = np.deg2rad(A_N_CA_C)
    C[0] = CA[0] + B_CA_C * np.array([-np.cos(ang), np.sin(ang), 0.0])

    for i in range(1, n):
        # N(i) from N(i-1), CA(i-1), C(i-1) using psi(i-1)
        N[i] = _nerf(N[i - 1], CA[i - 1], C[i - 1], B_C_N, A_CA_C_N,
                     psis[i - 1])
        # CA(i) from CA(i-1), C(i-1), N(i) using omega(i-1)
        CA[i] = _nerf(CA[i - 1], C[i - 1], N[i], B_N_CA, A_C_N_CA,
                      omegas[i - 1])
        # C(i) from C(i-1), N(i), CA(i) using phi(i)
        C[i] = _nerf(C[i - 1], N[i], CA[i], B_CA_C, A_N_CA_C, phis[i])
    return N, CA, C


def ideal_helix(length):
    """An ideal alpha helix, re-framed so its axis is +z, centroid at origin."""
    phis = np.full(length, HELIX_PHI)
    psis = np.full(length, HELIX_PSI)
    N, CA, C = build_backbone(phis, psis)
    # principal axis of the CA trace
    X = CA - CA.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    axis = Vt[0]
    if np.dot(CA[-1] - CA[0], axis) < 0:
        axis = -axis
    # rotation taking `axis` to +z
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(axis, z)
    s = np.linalg.norm(v)
    if s < 1e-8:
        R = np.eye(3) if np.dot(axis, z) > 0 else -np.eye(3)
    else:
        c = np.dot(axis, z)
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))
    ctr = CA.mean(0)
    return ((N - ctr) @ R.T, (CA - ctr) @ R.T, (C - ctr) @ R.T)


# ---------------------------------------------------------------------------
# Fragment-library loop closure
# ---------------------------------------------------------------------------
#
# Rather than iteratively forcing a loop to reach a pre-placed helix (CCD,
# which converges poorly for short loops), we precompute loops of each length
# and index them by the rigid transform they induce between the backbone frame
# before the loop and the frame after it. Assembly then looks up the loop whose
# transform best matches the one the bundle wants, builds that loop exactly,
# and places the downstream helix on the loop's *actual* output frame.
#
# Chain continuity is therefore exact by construction; the price is a small
# deviation from the idealised bundle geometry, which the best-of-N lookup
# keeps sub-Angstrom.


def _frame_of(n, ca, c):
    """(rotation, origin) of the backbone frame at one residue."""
    return geom.orthonormal_frame(n, ca, c), ca


def _build_loop_from_torsions(upN, upCA, upC, phis, psis):
    """Extend a chain by len(phis) residues, then emit the virtual next frame."""
    L = len(phis)
    lN = np.zeros((L, 3)); lCA = np.zeros((L, 3)); lC = np.zeros((L, 3))
    prevN, prevCA, prevC = upN, upCA, upC
    for i in range(L):
        psi_prev = HELIX_PSI if i == 0 else psis[i - 1]
        lN[i] = _nerf(prevN, prevCA, prevC, B_C_N, A_CA_C_N, psi_prev)
        lCA[i] = _nerf(prevCA, prevC, lN[i], B_N_CA, A_C_N_CA, 180.0)
        lC[i] = _nerf(prevC, lN[i], lCA[i], B_CA_C, A_N_CA_C, phis[i])
        prevN, prevCA, prevC = lN[i], lCA[i], lC[i]
    # virtual first residue of the downstream segment
    nx_N = _nerf(lN[-1], lCA[-1], lC[-1], B_C_N, A_CA_C_N, psis[-1])
    nx_CA = _nerf(lCA[-1], lC[-1], nx_N, B_N_CA, A_C_N_CA, 180.0)
    nx_C = _nerf(lC[-1], nx_N, nx_CA, B_CA_C, A_N_CA_C, HELIX_PHI)
    return lN, lCA, lC, np.stack([nx_N, nx_CA, nx_C])


class LoopLibrary:
    """Pre-built loops, stored in the local frame of the residue before them.

    Storing coordinates (not just torsions) is what makes junction search
    cheap: placing a candidate loop becomes one rigid transform instead of
    rebuilding the chain atom by atom, so a whole candidate set can be scored
    with batched numpy.
    """

    _CANON = None

    @classmethod
    def _canonical_anchor(cls):
        if cls._CANON is None:
            N, CA, C = build_backbone(np.full(2, HELIX_PHI),
                                      np.full(2, HELIX_PSI))
            cls._CANON = (N[1], CA[1], C[1])
        return cls._CANON

    def __init__(self, lengths=(3, 4, 5), n_samples=4000, seed=12345,
                 cache=None):
        self.lengths = tuple(lengths)
        self.entries = {}
        if cache is not None and self._load(cache):
            return
        rng = np.random.default_rng(seed)
        upN, upCA, upC = self._canonical_anchor()
        Fu, Ou = _frame_of(upN, upCA, upC)
        for L in self.lengths:
            locN = np.zeros((n_samples, L, 3))
            locCA = np.zeros((n_samples, L, 3))
            locC = np.zeros((n_samples, L, 3))
            Rrel = np.zeros((n_samples, 3, 3))
            trel = np.zeros((n_samples, 3))
            for s in range(n_samples):
                idx = rng.choice(len(LOOP_BASINS), size=L, p=LOOP_BASIN_W)
                ph = LOOP_BASINS[idx, 0] + rng.normal(0, 14, L)
                ps = LOOP_BASINS[idx, 1] + rng.normal(0, 14, L)
                lN, lCA, lC, nxt = _build_loop_from_torsions(
                    upN, upCA, upC, ph, ps)
                Fd, Od = _frame_of(*nxt)
                # express loop coords in the upstream local frame
                locN[s] = (lN - Ou) @ Fu
                locCA[s] = (lCA - Ou) @ Fu
                locC[s] = (lC - Ou) @ Fu
                Rrel[s] = Fu.T @ Fd
                trel[s] = Fu.T @ (Od - Ou)
            self.entries[L] = {"N": locN, "CA": locCA, "C": locC,
                               "R": Rrel, "t": trel}
        if cache is not None:
            self._save(cache)

    def _save(self, path):
        flat = {}
        for L, e in self.entries.items():
            for k, v in e.items():
                flat[f"{L}__{k}"] = v
        np.savez_compressed(path, **flat)

    def _load(self, path):
        import os
        if not os.path.exists(path):
            return False
        try:
            z = np.load(path)
        except Exception:
            return False
        ent = {}
        for key in z.files:
            Ls, k = key.split("__")
            ent.setdefault(int(Ls), {})[k] = z[key]
        if set(ent) != set(self.lengths):
            return False
        self.entries = ent
        return True

    def place(self, L, Fu, Ou, idx):
        """Batched placement of candidate loops `idx` at frame (Fu, Ou).

        Returns (loopCA world (K,L,3), out frames (K,3,3), out origins (K,3)).
        """
        e = self.entries[L]
        locCA = e["CA"][idx]
        world = np.einsum("klj,ij->kli", locCA, Fu) + Ou
        Fa = np.einsum("ij,kjl->kil", Fu, e["R"][idx])
        Oa = np.einsum("ij,kj->ki", Fu, e["t"][idx]) + Ou
        return world, Fa, Oa

    def materialise(self, L, Fu, Ou, i):
        """Full N/CA/C of one library loop placed at (Fu, Ou)."""
        e = self.entries[L]
        out = []
        for k in ("N", "CA", "C"):
            out.append(e[k][i] @ Fu.T + Ou)
        Fa = Fu @ e["R"][i]
        Oa = Fu @ e["t"][i] + Ou
        return out[0], out[1], out[2], Fa, Oa


_LOOPLIB = None


def loop_library(cache="data/loop_library.npz"):
    global _LOOPLIB
    if _LOOPLIB is None:
        import os
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        _LOOPLIB = LoopLibrary(cache=cache)
    return _LOOPLIB


# ---------------------------------------------------------------------------
# Bundle assembly
# ---------------------------------------------------------------------------

@dataclass
class BackboneSpec:
    n_helices: int
    helix_len: list
    loop_len: list
    inter_dist: float     # wanted centroid-centroid spacing of adjacent helices
    inter_angle: float    # wanted interhelical angle, degrees (180 = antiparallel)
    seed: int

    def total_len(self):
        return sum(self.helix_len) + sum(self.loop_len)


def sample_spec(rng, n_helices=None, size_range=(52, 72)) -> BackboneSpec:
    n = n_helices or int(rng.choice([2, 3, 3, 3, 4], p=[.1, .25, .25, .25, .15]))
    target = int(rng.integers(size_range[0], size_range[1] + 1))
    loops = [int(rng.integers(3, 6)) for _ in range(n - 1)]
    hbudget = target - sum(loops)
    base = max(10, hbudget // n)
    hl = [max(9, base + int(rng.integers(-2, 3))) for _ in range(n)]
    return BackboneSpec(
        n_helices=n, helix_len=hl, loop_len=loops,
        inter_dist=float(rng.uniform(9.0, 11.5)),
        inter_angle=float(rng.uniform(150.0, 200.0)),
        seed=int(rng.integers(0, 2 ** 31)),
    )


def _axis_of(CA):
    """(centroid, unit axis) of a helix CA trace, oriented N->C."""
    c = CA.mean(0)
    X = CA - c
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    ax = Vt[0]
    if np.dot(CA[-1] - CA[0], ax) < 0:
        ax = -ax
    return c, ax


def assemble_bundle(spec: BackboneSpec, rng=None, n_candidates=160):
    """Grow a helical bundle one helix at a time.

    For each junction we try many library loops, place the next helix on the
    frame that loop actually produces, and keep the placement whose resulting
    interhelical geometry best matches the spec while staying clash-free.
    Chain continuity is exact by construction.
    """
    rng = rng or np.random.default_rng(spec.seed)
    lib = loop_library()
    n = spec.n_helices

    h0 = ideal_helix(spec.helix_len[0])
    allN = [h0[0]]; allCA = [h0[1]]; allC = [h0[2]]
    ss = ["H"] * spec.helix_len[0]
    junctions = []

    cos_target = np.cos(np.deg2rad(spec.inter_angle))

    for k in range(1, n):
        L = spec.loop_len[k - 1]
        if L not in lib.entries:
            L = min(lib.entries, key=lambda x: abs(x - L))
            spec.loop_len[k - 1] = L
        upN, upCA, upC = allN[-1][-1], allCA[-1][-1], allC[-1][-1]
        Fu, Ou = _frame_of(upN, upCA, upC)

        prev_c, prev_ax = _axis_of(allCA[-1])
        placed_CA = np.concatenate(allCA)
        hN0, hCA0, hC0 = ideal_helix(spec.helix_len[k])
        Fh, Oh = _frame_of(hN0[0], hCA0[0], hC0[0])
        # ideal_helix returns the axis along +z, so a placed helix's axis is
        # simply the third column of its rotation - no per-candidate SVD.
        axis0 = np.array([0.0, 0.0, 1.0])

        nlib = len(lib.entries[L]["R"])
        pick = rng.choice(nlib, size=min(n_candidates, nlib), replace=False)
        loopCA, Fa, Oa = lib.place(L, Fu, Ou, pick)          # (K,L,3)
        R = np.einsum("kij,mj->kim", Fa, Fh)                 # (K,3,3)
        newCA = (np.einsum("lj,kij->kli", hCA0 - Oh, R)
                 + Oa[:, None, :])                           # (K,Lh,3)

        new_ax = np.einsum("kij,j->ki", R, axis0)
        cos_ang = new_ax @ prev_ax
        new_c = newCA.mean(1)
        d_cen = np.linalg.norm(new_c - prev_c, axis=1)

        # Clash guards, batched. The loop and the first turn of the new helix
        # are covalently close to the upstream chain end, so those pairs are
        # excluded by sequence separation rather than counted as clashes.
        near = placed_CA[:-3] if len(placed_CA) > 3 else placed_CA[:0]
        if len(near):
            dmin = np.sqrt(((newCA[:, :, None, :]
                             - near[None, None, :, :]) ** 2).sum(-1)
                           ).reshape(len(pick), -1).min(1)
            lmin = np.sqrt(((loopCA[:, :, None, :]
                             - near[None, None, :, :]) ** 2).sum(-1)
                           ).reshape(len(pick), -1).min(1) if L else \
                np.full(len(pick), 9.9)
        else:
            dmin = np.full(len(pick), 9.9)
            lmin = np.full(len(pick), 9.9)

        # radius of gyration of the union, from accumulated moments
        n_p = len(placed_CA)
        S1p = placed_CA.sum(0); S2p = (placed_CA ** 2).sum()
        S1 = S1p + loopCA.sum(1) + newCA.sum(1)
        S2 = S2p + (loopCA ** 2).sum((1, 2)) + (newCA ** 2).sum((1, 2))
        ntot = n_p + loopCA.shape[1] + newCA.shape[1]
        rg = np.sqrt(np.maximum(S2 / ntot - ((S1 / ntot) ** 2).sum(1), 0.0))

        feasible = (dmin >= 4.3) & (lmin >= 4.0)
        if not feasible.any():
            return None
        score = (3.0 * np.abs(cos_ang - cos_target)
                 + 0.55 * np.abs(d_cen - spec.inter_dist)
                 + 0.22 * rg
                 + 2.5 * np.maximum(0.0, 5.6 - dmin))
        score = np.where(feasible, score, np.inf)
        b = int(np.argmin(score))

        lN, lCA, lC, Fa_b, Oa_b = lib.materialise(L, Fu, Ou, pick[b])
        Rb = Fa_b @ Fh.T
        move = lambda P: (P - Oh) @ Rb.T + Oa_b
        allN.append(lN); allCA.append(lCA); allC.append(lC)
        ss += ["L"] * L
        allN.append(move(hN0)); allCA.append(move(hCA0)); allC.append(move(hC0))
        ss += ["H"] * spec.helix_len[k]
        junctions.append({
            "angle_deg": float(np.rad2deg(np.arccos(
                np.clip(cos_ang[b], -1, 1)))),
            "dist": float(d_cen[b]), "min_ca": float(dmin[b])})

    N = np.concatenate(allN); CA = np.concatenate(allCA); C = np.concatenate(allC)
    return N, CA, C, "".join(ss), True, junctions


def backbone_to_structure(N, CA, C, chain="B", start=1, seq=None):
    """Wrap raw backbone coordinates in a Structure with O and CB built in."""
    n = len(CA)
    seq = seq or ("G" * n)
    residues = []
    for i in range(n):
        if i + 1 < n:
            O = pdb.place_carbonyl_O(CA[i], C[i], N[i + 1])
        else:
            # terminal O: extend in the peptide plane
            O = pdb.place_carbonyl_O(CA[i], C[i],
                                     C[i] + (C[i] - CA[i]))
        r = pdb.build_residue_from_backbone(chain, start + i, seq[i],
                                            N[i], CA[i], C[i], O)
        residues.append(r)
    return pdb.Structure(residues, name="backbone")


# ---------------------------------------------------------------------------
# Quality gates intrinsic to the backbone (before any docking)
# ---------------------------------------------------------------------------

def backbone_self_clash(CA, min_dist=4.0, sep=3):
    """Count CA-CA pairs closer than min_dist and more than `sep` apart."""
    d = np.linalg.norm(CA[:, None, :] - CA[None, :, :], axis=-1)
    iu = np.triu_indices(len(CA), k=sep + 1)
    return int((d[iu] < min_dist).sum())


def ca_bond_sanity(CA, lo=3.5, hi=4.1):
    """Consecutive CA-CA distances should sit near 3.8 A (trans peptide)."""
    d = np.linalg.norm(np.diff(CA, axis=0), axis=1)
    return int(((d < lo) | (d > hi)).sum()), float(d.min()), float(d.max())


class HelicalBundleGenerator:
    """BackboneGenerator implementation: parametric helical bundles."""

    name = "helical_bundle_v1"

    def __init__(self, size_range=(52, 72), n_helices=None,
                 max_attempts=6):
        self.size_range = size_range
        self.n_helices = n_helices
        self.max_attempts = max_attempts

    def generate(self, rng):
        """Return (Structure, ss, info) or None."""
        for _ in range(self.max_attempts):
            spec = sample_spec(rng, self.n_helices, self.size_range)
            out = assemble_bundle(spec, rng)
            if out is None:
                continue
            N, CA, C, ss, ok, junctions = out
            if not np.isfinite(CA).all():
                continue
            nbad, dmin, dmax = ca_bond_sanity(CA)
            clash = backbone_self_clash(CA)
            if not ok or nbad > 0 or clash > 0:
                continue
            st = backbone_to_structure(N, CA, C)
            return st, ss, {"spec": spec, "junctions": junctions,
                            "n_helices": spec.n_helices,
                            "length": len(CA), "generator": self.name,
                            "rg": geom.radius_of_gyration(CA),
                            "frac_helix": ss.count("H") / max(len(ss), 1)}
        return None
