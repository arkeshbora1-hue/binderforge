"""Target definition: load a structure, pick the epitope, rank hotspots.

A Target bundles everything downstream stages need:
  - the receptor chain to design against
  - the epitope (surface patch we want covered)
  - hotspot residues (the subset worth burying)
  - an optional native binder chain, used as a positive control
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import chem, geom, pdb


@dataclass
class Target:
    name: str
    structure: pdb.Structure          # receptor only
    epitope_idx: np.ndarray           # indices into structure.residues
    hotspot_idx: np.ndarray           # subset of epitope, most buried
    native_binder: pdb.Structure | None = None
    meta: dict = field(default_factory=dict)

    # -- geometry of the patch ------------------------------------------
    @property
    def epitope_residues(self):
        return [self.structure.residues[i] for i in self.epitope_idx]

    @property
    def hotspot_residues(self):
        return [self.structure.residues[i] for i in self.hotspot_idx]

    def epitope_centroid(self) -> np.ndarray:
        pts = np.array([r.cb for r in self.epitope_residues])
        return pts.mean(0)

    def hotspot_centroid(self) -> np.ndarray:
        pts = np.array([r.cb for r in self.hotspot_residues])
        return pts.mean(0)

    def surface_normal(self) -> np.ndarray:
        """Outward normal of the epitope patch.

        Taken as the direction from the receptor's core centroid to the
        epitope centroid, orthogonalised against the patch's own best-fit
        plane normal for stability on flat epitopes.
        """
        core = self.structure.cb_coords().mean(0)
        v = self.epitope_centroid() - core
        v /= np.linalg.norm(v) + 1e-9

        pts = np.array([r.cb for r in self.epitope_residues])
        pts = pts - pts.mean(0)
        # smallest-variance direction of the patch = plane normal
        _, _, Vt = np.linalg.svd(pts, full_matrices=False)
        nrm = Vt[-1]
        if np.dot(nrm, v) < 0:
            nrm = -nrm
        # blend: mostly the plane normal, kept on the outward side
        out = 0.65 * nrm + 0.35 * v
        return out / (np.linalg.norm(out) + 1e-9)

    def describe(self) -> str:
        eps = ", ".join(f"{r.one}{r.resseq}" for r in self.epitope_residues)
        hot = ", ".join(f"{r.one}{r.resseq}" for r in self.hotspot_residues)
        return (f"Target {self.name}: {len(self.structure)} receptor residues\n"
                f"  epitope  ({len(self.epitope_idx)}): {eps}\n"
                f"  hotspots ({len(self.hotspot_idx)}): {hot}")


# ---------------------------------------------------------------------------
# Epitope discovery
# ---------------------------------------------------------------------------

def epitope_from_partner(receptor: pdb.Structure, partner: pdb.Structure,
                         heavy_cutoff: float = 5.0):
    """Residues of `receptor` in atomic contact with `partner`.

    Returns (indices, per-residue buried SASA). Contact is any heavy-atom pair
    within `heavy_cutoff`; burial is the real dSASA, which is what we rank by.
    """
    rc, _, ridx, _ = receptor.atom_arrays()
    pc, _, _, _ = partner.atom_arrays()
    pairs, _ = geom.pairs_within(rc, pc, heavy_cutoff)
    contact_res = sorted(set(ridx[pairs[:, 0]].tolist())) if len(pairs) else []

    dsasa_r, _, _ = geom.buried_sasa(receptor, partner)
    return np.array(contact_res, dtype=int), dsasa_r


def rank_hotspots(receptor: pdb.Structure, epitope_idx, dsasa,
                  n_hotspots: int = 4, min_dsasa: float = 15.0):
    """Pick hotspots: the most-buried epitope residues, biased to side chains.

    De novo binder campaigns target a small number of deeply buried,
    preferably hydrophobic/aromatic positions. We score burial and add a
    modest bonus for residues whose *side chain* does the burying, since a
    binder can only grip those.
    """
    scores = []
    for i in epitope_idx:
        r = receptor.residues[i]
        b = float(dsasa[i])
        if b < min_dsasa:
            continue
        aa = r.one
        bonus = 1.0
        if aa in chem.AROMATIC:
            bonus = 1.35
        elif aa in chem.HYDROPHOBIC:
            bonus = 1.2
        elif aa in chem.CHARGED:
            bonus = 0.9     # salt bridges are real but less reliable to design
        if aa == "G":
            bonus = 0.5     # nothing to grip
        scores.append((b * bonus, b, i))
    scores.sort(reverse=True)
    picked = np.array([i for _, _, i in scores[:n_hotspots]], dtype=int)
    return np.sort(picked)


def epitope_from_residue_list(receptor: pdb.Structure, resseqs,
                              expand: float = 8.0):
    """Epitope from an explicit residue list, optionally grown by proximity."""
    want = set(int(x) for x in resseqs)
    seed = [i for i, r in enumerate(receptor.residues) if r.resseq in want]
    if expand <= 0:
        return np.array(sorted(seed), dtype=int)
    cb = receptor.cb_coords()
    keep = set(seed)
    for i in seed:
        d = np.linalg.norm(cb - cb[i], axis=1)
        keep.update(np.where(d <= expand)[0].tolist())
    return np.array(sorted(keep), dtype=int)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_target(path, receptor_chain, partner_chain=None, name=None,
                n_hotspots=4, epitope_resseqs=None,
                receptor_range=None) -> Target:
    """Build a Target from a PDB file.

    If `partner_chain` is given the epitope is derived from real contacts with
    that chain, and the partner is kept as a positive control. Otherwise
    `epitope_resseqs` must be supplied.
    """
    chains = [receptor_chain] + ([partner_chain] if partner_chain else [])
    st = pdb.read_pdb(path, chains=chains)
    receptor = st.chain(receptor_chain)
    receptor = receptor.select(lambda r: r.one != "X" and r.has_backbone())
    if receptor_range:
        lo, hi = receptor_range
        receptor = receptor.select(lambda r: lo <= r.resseq <= hi)

    partner = None
    if partner_chain:
        partner = st.chain(partner_chain).select(
            lambda r: r.one != "X" and r.has_backbone())

    if partner is not None and len(partner):
        ep, dsasa = epitope_from_partner(receptor, partner)
    elif epitope_resseqs:
        ep = epitope_from_residue_list(receptor, epitope_resseqs)
        dsasa = np.zeros(len(receptor))
        # rank by relative exposure instead of burial by a partner
        free = geom.residue_sasa(receptor)
        for i in ep:
            dsasa[i] = free[i]
    else:
        raise ValueError("need partner_chain or epitope_resseqs")

    hot = rank_hotspots(receptor, ep, dsasa, n_hotspots=n_hotspots)
    tgt = Target(name=name or f"{st.name}_{receptor_chain}",
                 structure=receptor, epitope_idx=ep, hotspot_idx=hot,
                 native_binder=partner,
                 meta={"source": str(path), "receptor_chain": receptor_chain,
                       "partner_chain": partner_chain,
                       "dsasa": dsasa})
    return tgt
