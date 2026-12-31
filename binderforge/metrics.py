"""Interface quality metrics - the numbers the funnel filters on.

Representation
--------------
Designs leaving ProteinMPNN have a sequence and a backbone but no packed side
chains. Rather than pretend otherwise, interface metrics are computed in
*centroid mode*: each residue keeps its real N/CA/C/O and gains one pseudo-atom
at the side-chain centroid, placed along CA->CB at the residue's mean
side-chain reach with a radius derived from its side-chain volume. This is the
same abstraction Rosetta's centroid score functions use.

What that buys and what it costs:
  - buried area, contact counts, hydrophobic burial, charge pairing and
    packing are all well defined and meaningful at this level;
  - Lawrence-Colman shape complementarity and buried-unsatisfied-polar counts
    are NOT, because they depend on actual side-chain rotamers. Those are
    reported only for backbone polar atoms (where they are exact) and are
    otherwise deferred to a full-atom stage.

Every metric returns a plain float so the funnel can threshold it, and
`METRIC_DIRECTION` records whether higher or lower is better.
"""

from __future__ import annotations

import copy

import numpy as np

from . import chem, geom, pdb

# which direction is "good" - used by the report and by filter construction
METRIC_DIRECTION = {
    "dsasa_total": "high", "dsasa_binder": "high",
    "n_contacts": "high", "n_contact_res": "high",
    "hotspot_coverage": "high", "hotspot_dsasa": "high",
    "iface_hydrophobic_frac": "high", "hydrophobic_burial": "high",
    "charge_complementarity": "high", "packing": "high",
    "bb_hbonds": "high", "ddg_proxy": "low",
    "clashes": "low", "net_charge_abs": "low",
    "surface_hydrophobic_frac": "low", "max_charge_run": "low",
    "mpnn_nll": "low", "radius_of_gyration": "low",
}


# ---------------------------------------------------------------------------
# Centroid representation
# ---------------------------------------------------------------------------

def centroid_atoms(struct):
    """(coords, radii, is_polar, is_hydrophobic, charge, res_index) arrays.

    Backbone atoms are kept explicitly; the side chain becomes one pseudo-atom.
    """
    coords, radii, polar, phobic, charge, ridx = [], [], [], [], [], []
    for i, r in enumerate(struct.residues):
        aa = r.one
        for nm in ("N", "CA", "C", "O"):
            xyz = r.atoms.get(nm)
            if xyz is None:
                continue
            coords.append(xyz)
            radii.append(chem.vdw_radius(nm, r.elements.get(nm, "")))
            polar.append(nm in ("N", "O"))
            phobic.append(nm == "CA")
            charge.append(0.0)
            ridx.append(i)
        reach = chem.SIDECHAIN_REACH.get(aa, 1.5)
        if reach <= 0.01:
            continue
        ca = r.atoms.get("CA")
        cb = r.cb
        if ca is None or cb is None:
            continue
        v = cb - ca
        nv = np.linalg.norm(v)
        if nv < 1e-6:
            continue
        cen = cb + (v / nv) * reach
        vol = chem.SIDECHAIN_VOLUME.get(aa, 150.0)
        # radius of a sphere with the side chain's volume, damped toward the
        # observed packing radius of real side chains
        rad = 0.72 * (3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0)
        coords.append(cen)
        radii.append(rad)
        polar.append(aa in chem.POLAR or aa in chem.CHARGED)
        phobic.append(aa in chem.HYDROPHOBIC)
        charge.append(chem.FORMAL_CHARGE.get(aa, 0.0))
        ridx.append(i)
    return (np.array(coords, float), np.array(radii, float),
            np.array(polar, bool), np.array(phobic, bool),
            np.array(charge, float), np.array(ridx, int))


def _sasa_pair(cA, rA, cB, rB, probe=1.4, n_points=72):
    """dSASA per atom for A and B, from the free and bound states."""
    freeA = geom.sasa(cA, rA, probe, n_points)
    freeB = geom.sasa(cB, rB, probe, n_points)
    allc = np.concatenate([cA, cB]); allr = np.concatenate([rA, rB])
    bound = geom.sasa(allc, allr, probe, n_points)
    nA = len(cA)
    return (np.maximum(freeA - bound[:nA], 0.0),
            np.maximum(freeB - bound[nA:], 0.0))


# ---------------------------------------------------------------------------
# Sequence-level descriptors
# ---------------------------------------------------------------------------

def max_charge_run(seq):
    """Longest run of same-sign charged residues.

    ProteinMPNN on idealised helical backbones tends to produce long
    poly-E / poly-K stretches, which are a hallmark of a design that will be
    soluble but inert. Worth measuring explicitly.
    """
    best = cur = 0
    sign = 0
    for a in seq:
        s = 1 if a in "KR" else (-1 if a in "DE" else 0)
        if s != 0 and s == sign:
            cur += 1
        elif s != 0:
            sign, cur = s, 1
        else:
            sign, cur = 0, 0
        best = max(best, cur)
    return best


def max_aa_run(seq):
    """Longest run of a single residue type.

    Found empirically: the poly-E/poly-K guard above does not catch
    poly-alanine, and ProteinMPNN on idealised helical backbones emits long
    Ala stretches too (a 10,000-design PD-L1 run put `AAAAKAAAAAAVAAAIAAG`
    into the final panel). Any low-complexity run is the same pathology.
    """
    best = cur = 1
    for i in range(1, len(seq)):
        cur = cur + 1 if seq[i] == seq[i - 1] else 1
        best = max(best, cur)
    return best if seq else 0


def shannon_entropy(seq):
    """Per-residue sequence entropy in bits; natural proteins sit near 4.2."""
    if not seq:
        return 0.0
    _, counts = np.unique(list(seq), return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def normalised_entropy(seq):
    """Entropy as a fraction of the maximum achievable at this length.

    Raw Shannon entropy is length-biased: a 13-residue peptide cannot exceed
    log2(13) = 3.70 bits however diverse it is, so a flat bits threshold
    measures length as much as complexity. Caught by the native control -
    a 3.3-bit cutoff rejected the real p53 peptide (3.18 bits) while passing
    designs that were genuinely low-complexity at greater length.
    """
    n = len(seq)
    if n < 2:
        return 1.0
    ceiling = np.log2(min(n, 20))
    return float(shannon_entropy(seq) / ceiling) if ceiling > 0 else 1.0


def sequence_descriptors(seq):
    n = max(len(seq), 1)
    net = sum(chem.FORMAL_CHARGE.get(a, 0.0) for a in seq)
    return {
        "max_aa_run": float(max_aa_run(seq)),
        "seq_entropy": shannon_entropy(seq),
        "seq_entropy_norm": normalised_entropy(seq),
        "length": len(seq),
        "net_charge": float(net),
        "net_charge_abs": float(abs(net)),
        "frac_charged": sum(a in chem.CHARGED for a in seq) / n,
        "frac_hydrophobic": sum(a in chem.HYDROPHOBIC for a in seq) / n,
        "frac_aromatic": sum(a in chem.AROMATIC for a in seq) / n,
        "frac_gly": seq.count("G") / n,
        "max_charge_run": float(max_charge_run(seq)),
        "mean_hydropathy": float(np.mean([chem.KD_HYDROPATHY.get(a, 0.0)
                                          for a in seq])) if seq else 0.0,
    }


# ---------------------------------------------------------------------------
# Interface metrics
# ---------------------------------------------------------------------------

def backbone_interface_hbonds(binder, target, max_dist=3.5):
    """Count N...O backbone pairs across the interface with sane geometry.

    Exact (no side chains involved), so it is a trustworthy if partial measure
    of polar satisfaction at the interface.
    """
    donors, acceptors = [], []
    for r in binder.residues:
        if "N" in r.atoms and r.one != "P":
            donors.append(r.atoms["N"])
        if "O" in r.atoms:
            acceptors.append(r.atoms["O"])
    tdon, tacc = [], []
    for r in target.residues:
        if "N" in r.atoms and r.one != "P":
            tdon.append(r.atoms["N"])
        if "O" in r.atoms:
            tacc.append(r.atoms["O"])
    n = 0
    for A, B in ((donors, tacc), (tdon, acceptors)):
        if not A or not B:
            continue
        A = np.array(A); B = np.array(B)
        d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
        n += int(((d > 2.4) & (d <= max_dist)).sum())
    return n


# Centroid pseudo-atoms are a coarse stand-in for a distribution of real
# atoms, so their spheres legitimately interpenetrate. The clash threshold is
# therefore calibrated empirically: across the 1YCR and 4ZQK crystal
# interfaces the closest approach observed is d/(rA+rB) = 0.40, so anything
# below 0.38 is an overlap no real structure exhibits. Using a physically
# "reasonable looking" 0.70 instead scores both crystal structures as clashing,
# which is how this value was found.
CLASH_FRACTION = 0.38


def interface_metrics(binder, target, hotspot_idx=None, probe=1.4,
                      n_points=72, contact_cut=5.0,
                      clash_fraction=CLASH_FRACTION):
    """Full centroid-mode interface description for one design."""
    cB, rB, pB, hB, qB, iB = centroid_atoms(binder)
    cT, rT, pT, hT, qT, iT = centroid_atoms(target)

    dB, dT = _sasa_pair(cB, rB, cT, rT, probe, n_points)

    nres_b = len(binder)
    per_res_b = np.zeros(nres_b); np.add.at(per_res_b, iB, dB)
    nres_t = len(target)
    per_res_t = np.zeros(nres_t); np.add.at(per_res_t, iT, dT)

    # contacts
    pairs, dists = geom.pairs_within(cB, cT, contact_cut)
    n_contacts = len(pairs)
    contact_res_b = len(set(iB[pairs[:, 0]].tolist())) if n_contacts else 0

    # clashes: heavy overlap of vdW spheres
    clashes = 0
    if n_contacts:
        rsum = rB[pairs[:, 0]] + rT[pairs[:, 1]]
        clashes = int((dists < clash_fraction * rsum).sum())

    # hydrophobic / polar burial
    buried = dB > 1.0
    hydrophobic_burial = float(dB[buried & hB].sum())
    polar_burial = float(dB[buried & pB].sum())
    tot_b = float(dB.sum())
    iface_phobic_frac = hydrophobic_burial / tot_b if tot_b > 1e-6 else 0.0

    # charge complementarity across the interface: +1 for opposite-sign pairs
    cc = 0.0
    if n_contacts:
        qq = qB[pairs[:, 0]] * qT[pairs[:, 1]]
        w = np.clip(1.0 - (dists - 3.0) / 6.0, 0.0, 1.0)
        cc = float(-(qq * w).sum())

    # packing: centroid neighbours within 7 A, averaged over interface residues
    packing = 0.0
    if n_contacts:
        sel = np.unique(pairs[:, 0])
        allc = np.concatenate([cB, cT])
        g = geom.CellList(allc, 7.0)
        packing = float(np.mean([len(g.query(cB[i], 7.0)) - 1 for i in sel]))

    # hotspot coverage: fraction of designated hotspots actually buried
    hot_cov, hot_dsasa = 0.0, 0.0
    if hotspot_idx is not None and len(hotspot_idx):
        hv = per_res_t[np.asarray(hotspot_idx, int)]
        hot_cov = float((hv > 10.0).mean())
        hot_dsasa = float(hv.sum())

    bb_hb = backbone_interface_hbonds(binder, target)

    # surface hydrophobicity of the NON-interface face: a design that is greasy
    # everywhere will aggregate rather than bind
    free_b = geom.sasa(cB, rB, probe, n_points)
    exposed = (free_b > 5.0) & (dB <= 1.0)
    surf_phobic = (float(free_b[exposed & hB].sum())
                   / max(float(free_b[exposed].sum()), 1e-6))

    # a transparent, centroid-level binding-energy proxy. Not a force field:
    # a weighted sum of the terms that de novo campaigns actually select on.
    ddg = -(0.030 * hydrophobic_burial
            + 1.1 * cc
            + 0.55 * bb_hb
            + 0.012 * hot_dsasa) \
        + 0.011 * polar_burial \
        + 2.5 * clashes

    # Per-residue burial is the comparison that survives differences in binder
    # size. A 13-mer peptide sitting in a deep groove buries ~57 A^2/residue;
    # a 60-residue minibinder spread across a broader face buries ~20. Raw
    # dSASA alone would make the larger binder look better by construction.
    dsasa_per_res = tot_b / max(nres_b, 1)

    return {
        "dsasa_binder": tot_b,
        "dsasa_target": float(dT.sum()),
        "dsasa_total": tot_b + float(dT.sum()),
        "dsasa_per_residue": float(dsasa_per_res),
        "n_contacts": float(n_contacts),
        "n_contact_res": float(contact_res_b),
        "clashes": float(clashes),
        "hydrophobic_burial": hydrophobic_burial,
        "polar_burial": polar_burial,
        "iface_hydrophobic_frac": iface_phobic_frac,
        "surface_hydrophobic_frac": surf_phobic,
        "charge_complementarity": cc,
        "packing": packing,
        "hotspot_coverage": hot_cov,
        "hotspot_dsasa": hot_dsasa,
        "bb_hbonds": float(bb_hb),
        "ddg_proxy": float(ddg),
        "_per_res_binder": per_res_b,
        "_per_res_target": per_res_t,
    }


def score_design(binder, target_struct, sequence, hotspot_idx=None,
                 extra=None):
    """Interface + sequence metrics for one designed sequence on one pose."""
    from .mpnn import apply_sequence
    b = apply_sequence(binder, sequence)
    m = interface_metrics(b, target_struct, hotspot_idx=hotspot_idx)
    m.update(sequence_descriptors(sequence))
    m["radius_of_gyration"] = geom.radius_of_gyration(b.cb_coords())
    if extra:
        m.update(extra)
    return m, b
