"""Geometry: rigid transforms, SASA, neighbour search, secondary structure.

Everything here is pure numpy so it runs with or without a GPU.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Rigid-body maths
# ---------------------------------------------------------------------------


def rot_axis_angle(axis, angle):
    """Rodrigues rotation matrix."""
    axis = np.asarray(axis, float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C,     x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C,     y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def random_rotation(rng):
    """Uniform random rotation (Shoemake quaternion method)."""
    u1, u2, u3 = rng.random(3)
    q = np.array([
        np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
        np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
        np.sqrt(u1) * np.sin(2 * np.pi * u3),
        np.sqrt(u1) * np.cos(2 * np.pi * u3),
    ])
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def kabsch(P, Q):
    """Optimal rotation+translation mapping P onto Q. Returns (R, t, rmsd)."""
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = qc - R @ pc
    diff = (P @ R.T + t) - Q
    rmsd = float(np.sqrt((diff ** 2).sum() / len(P)))
    return R, t, rmsd


def rmsd_after_fit(P, Q):
    return kabsch(P, Q)[2]


def orthonormal_frame(a, b, c):
    """Gram-Schmidt frame from three points (AlphaFold convention)."""
    v1 = c - b
    v2 = a - b
    e1 = v1 / (np.linalg.norm(v1) + 1e-9)
    u2 = v2 - e1 * np.dot(e1, v2)
    e2 = u2 / (np.linalg.norm(u2) + 1e-9)
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3], axis=-1)


def dihedral(p0, p1, p2, p3):
    """Signed dihedral in radians."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1n = b1 / (np.linalg.norm(b1) + 1e-9)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    x = np.dot(v, w)
    y = np.dot(np.cross(b1n, v), w)
    return np.arctan2(y, x)


# ---------------------------------------------------------------------------
# Neighbour search
# ---------------------------------------------------------------------------

class CellList:
    """Uniform grid for radius queries. O(N) build, O(1) per query cell."""

    def __init__(self, coords, cutoff):
        self.coords = np.asarray(coords, float)
        self.cutoff = float(cutoff)
        if len(self.coords) == 0:
            self.origin = np.zeros(3)
            self.cells = {}
            return
        self.origin = self.coords.min(0) - 1e-6
        idx = np.floor((self.coords - self.origin) / self.cutoff).astype(int)
        self.cell_idx = idx
        cells = {}
        for i, key in enumerate(map(tuple, idx)):
            cells.setdefault(key, []).append(i)
        self.cells = {k: np.array(v, dtype=int) for k, v in cells.items()}

    def query(self, point, radius=None):
        """Indices of coords within `radius` (default cutoff) of point."""
        if not self.cells:
            return np.empty(0, dtype=int)
        radius = self.cutoff if radius is None else float(radius)
        span = int(np.ceil(radius / self.cutoff))
        base = np.floor((np.asarray(point, float) - self.origin)
                        / self.cutoff).astype(int)
        hits = []
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for dz in range(-span, span + 1):
                    c = self.cells.get((base[0] + dx, base[1] + dy,
                                        base[2] + dz))
                    if c is not None:
                        hits.append(c)
        if not hits:
            return np.empty(0, dtype=int)
        cand = np.concatenate(hits)
        d2 = ((self.coords[cand] - point) ** 2).sum(1)
        return cand[d2 <= radius * radius]


def pairs_within(A, B, cutoff):
    """All (i, j, dist) with |A_i - B_j| <= cutoff. Grid-accelerated."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if len(A) == 0 or len(B) == 0:
        return np.empty((0, 2), int), np.empty(0)
    grid = CellList(B, max(cutoff, 1e-3))
    ii, jj, dd = [], [], []
    for i, p in enumerate(A):
        hits = grid.query(p, cutoff)
        if len(hits):
            d = np.linalg.norm(B[hits] - p, axis=1)
            ii.append(np.full(len(hits), i, dtype=int))
            jj.append(hits)
            dd.append(d)
    if not ii:
        return np.empty((0, 2), int), np.empty(0)
    return (np.stack([np.concatenate(ii), np.concatenate(jj)], axis=1),
            np.concatenate(dd))


# ---------------------------------------------------------------------------
# Solvent accessible surface area - Shrake & Rupley (1973)
# ---------------------------------------------------------------------------

def _fibonacci_sphere(n):
    """Near-uniform points on the unit sphere (golden spiral)."""
    i = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def sasa(coords, radii, probe=1.4, n_points=96, subset=None):
    """Per-atom SASA in A^2.

    coords, radii : (N,3), (N,)
    subset        : indices to compute SASA *for* (all atoms still occlude).
                    Lets us price out a binder's atoms against the full complex
                    without paying for the target's own surface.
    """
    coords = np.asarray(coords, float)
    radii = np.asarray(radii, float)
    n = len(coords)
    out = np.zeros(n)
    if n == 0:
        return out
    sphere = _fibonacci_sphere(n_points)
    ext = radii + probe
    grid = CellList(coords, max(2.0 * ext.max(), 1e-3))
    targets = range(n) if subset is None else np.asarray(subset, int)

    for i in targets:
        ri = ext[i]
        neigh = grid.query(coords[i], ri + ext.max())
        neigh = neigh[neigh != i]
        if len(neigh):
            d = np.linalg.norm(coords[neigh] - coords[i], axis=1)
            keep = d < (ri + ext[neigh])
            neigh = neigh[keep]
        pts = coords[i] + sphere * ri
        if len(neigh) == 0:
            out[i] = 4.0 * np.pi * ri * ri
            continue
        # accessible if outside every neighbour's extended sphere
        d2 = ((pts[:, None, :] - coords[neigh][None, :, :]) ** 2).sum(-1)
        acc = (d2 >= (ext[neigh] ** 2)[None, :]).all(axis=1)
        out[i] = 4.0 * np.pi * ri * ri * acc.mean()
    return out


def residue_sasa(structure, probe=1.4, n_points=96):
    """SASA summed per residue for an isolated Structure."""
    coords, radii, ridx, _ = structure.atom_arrays()
    a = sasa(coords, radii, probe=probe, n_points=n_points)
    out = np.zeros(len(structure))
    np.add.at(out, ridx, a)
    return out


def buried_sasa(struct_a, struct_b, probe=1.4, n_points=96):
    """Buried SASA on *each* side of the A:B interface.

    Returns (per_res_a, per_res_b, total_buried). Total buried is the
    sum over both sides, i.e. the quantity usually quoted as "interface area"
    is half of this (or quote dSASA per side).
    """
    ca, ra, ia, _ = struct_a.atom_arrays()
    cb, rb, ib, _ = struct_b.atom_arrays()
    na = len(ca)

    free_a = sasa(ca, ra, probe, n_points)
    free_b = sasa(cb, rb, probe, n_points)

    allc = np.concatenate([ca, cb]) if na and len(cb) else (ca if na else cb)
    allr = np.concatenate([ra, rb]) if na and len(cb) else (ra if na else rb)
    bound = sasa(allc, allr, probe, n_points)
    bound_a, bound_b = bound[:na], bound[na:]

    da = np.maximum(free_a - bound_a, 0.0)
    db = np.maximum(free_b - bound_b, 0.0)

    pa = np.zeros(len(struct_a)); np.add.at(pa, ia, da)
    pb = np.zeros(len(struct_b)); np.add.at(pb, ib, db)
    return pa, pb, float(da.sum() + db.sum())


# ---------------------------------------------------------------------------
# Secondary structure - simplified DSSP (backbone H-bond energies)
# ---------------------------------------------------------------------------

def dssp_like(structure):
    """Assign H/E/L per residue from backbone H-bond patterns.

    Implements the Kabsch-Sander electrostatic H-bond energy with an inferred
    amide H, then the canonical n->n+4 (helix) and bridge (strand) patterns.
    Not a full DSSP (no bend/turn classes) but agrees closely on H and E.
    """
    res = [r for r in structure.residues]
    n = len(res)
    ss = ["L"] * n
    if n < 4:
        return "".join(ss)

    N = np.full((n, 3), np.nan); CA = np.full((n, 3), np.nan)
    C = np.full((n, 3), np.nan); O = np.full((n, 3), np.nan)
    for i, r in enumerate(res):
        for arr, nm in ((N, "N"), (CA, "CA"), (C, "C"), (O, "O")):
            if nm in r.atoms:
                arr[i] = r.atoms[nm]

    # amide hydrogen: along the bisector opposite to the preceding C=O
    H = np.full((n, 3), np.nan)
    for i in range(1, n):
        if np.isnan(N[i]).any() or np.isnan(C[i - 1]).any() or np.isnan(O[i - 1]).any():
            continue
        d = C[i - 1] - O[i - 1]
        nrm = np.linalg.norm(d)
        if nrm < 1e-6:
            continue
        H[i] = N[i] + d / nrm * 1.01

    def hb_energy(i, j):
        """Energy of H-bond donating N-H of i to C=O of j, kcal/mol."""
        if np.isnan(H[i]).any() or np.isnan(N[i]).any():
            return 0.0
        if np.isnan(C[j]).any() or np.isnan(O[j]).any():
            return 0.0
        if res[i].one == "P":
            return 0.0
        rON = np.linalg.norm(O[j] - N[i]); rCH = np.linalg.norm(C[j] - H[i])
        rOH = np.linalg.norm(O[j] - H[i]); rCN = np.linalg.norm(C[j] - N[i])
        if min(rON, rCH, rOH, rCN) < 0.5:
            return 0.0
        return 0.084 * (1.0 / rON + 1.0 / rCH - 1.0 / rOH - 1.0 / rCN) * 332.0

    CUT = -0.5
    hb = np.zeros((n, n), dtype=bool)
    # only consider plausible partners to keep this O(N * k)
    grid = CellList(np.nan_to_num(CA, nan=1e6), 9.0)
    for i in range(n):
        if np.isnan(CA[i]).any():
            continue
        for j in grid.query(CA[i], 9.0):
            if abs(i - j) < 2:
                continue
            if hb_energy(i, int(j)) < CUT:
                hb[i, int(j)] = True

    # alpha helix: H-bond i+4 -> i, two in a row
    for i in range(n - 4):
        if hb[i + 4, i] and i + 5 < n and hb[i + 5, i + 1]:
            for k in range(i + 1, min(i + 5, n)):
                ss[k] = "H"
    # 3-10 and pi get folded into H if present
    for i in range(n - 3):
        if hb[i + 3, i] and i + 4 < n and hb[i + 4, i + 1]:
            for k in range(i + 1, min(i + 4, n)):
                if ss[k] == "L":
                    ss[k] = "H"

    # beta bridges
    def bridge(i, j):
        if i < 1 or j < 1 or i + 1 >= n or j + 1 >= n:
            return False
        par = (hb[i, j - 1] and hb[j + 1, i]) or (hb[j, i - 1] and hb[i + 1, j])
        anti = (hb[i, j] and hb[j, i]) or (hb[i + 1, j - 1] and hb[j + 1, i - 1])
        return par or anti

    for i in range(1, n - 1):
        for j in range(i + 3, n - 1):
            if bridge(i, j):
                if ss[i] == "L":
                    ss[i] = "E"
                if ss[j] == "L":
                    ss[j] = "E"
    return "".join(ss)


def radius_of_gyration(coords):
    coords = np.asarray(coords, float)
    if len(coords) == 0:
        return 0.0
    c = coords - coords.mean(0)
    return float(np.sqrt((c ** 2).sum(1).mean()))
