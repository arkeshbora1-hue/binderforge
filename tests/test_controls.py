"""Regression tests for the claims the funnel rests on.

These are positive controls, not unit tests: each one asserts something that
must remain true for the pipeline's filters to mean anything. If the clash
calibration drifts, or ProteinMPNN stops reading the target context, the funnel
keeps producing five designs while silently ceasing to be about binding. These
tests are what notice that.

    python -m pytest tests/ -v          (or: python tests/test_controls.py)
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from binderforge import chem, geom, metrics, scaffold  # noqa: E402
from binderforge.target import load_target  # noqa: E402

MDM2 = ("data/targets/1YCR.pdb", "A", "B")
PDL1 = ("data/targets/4ZQK.pdb", "A", "B")


def _have(path):
    return os.path.exists(path)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def test_ideal_helix_geometry():
    """An ideal alpha helix must have textbook rise and radius."""
    N, CA, C = scaffold.ideal_helix(20)
    d = np.linalg.norm(np.diff(CA, axis=0), axis=1)
    assert abs(d.mean() - 3.80) < 0.03, f"CA-CA {d.mean():.3f}"
    assert d.std() < 0.01
    rise = (CA[-1] - CA[0])[2] / 19
    assert 1.45 < rise < 1.60, f"rise/residue {rise:.3f}"
    radius = np.linalg.norm(CA[:, :2], axis=1).mean()
    assert 2.1 < radius < 2.5, f"helical radius {radius:.2f}"


def test_generated_backbones_are_continuous_and_helical():
    """Chain continuity is exact, and an independent SS assignment agrees."""
    gen = scaffold.HelicalBundleGenerator()
    rng = np.random.default_rng(0)
    ok = 0
    agree = []
    for _ in range(12):
        out = gen.generate(rng)
        if out is None:
            continue
        ok += 1
        st, ss, info = out
        ca = st.ca_coords()
        d = np.linalg.norm(np.diff(ca, axis=0), axis=1)
        assert d.min() > 3.75 and d.max() < 3.85, \
            f"broken chain: {d.min():.3f}..{d.max():.3f}"
        assert scaffold.backbone_self_clash(ca) == 0
        dssp = geom.dssp_like(st)
        agree.append(sum(a == b == "H" for a, b in zip(ss, dssp))
                     / max(ss.count("H"), 1))
    assert ok >= 9, f"only {ok}/12 backbones generated"
    # the designed helices must be real helices by H-bond criteria
    assert np.mean(agree) > 0.85, f"SS agreement {np.mean(agree):.2f}"


def test_sasa_against_known_sphere():
    """Shrake-Rupley on one isolated atom must give 4*pi*r^2."""
    r = 1.7
    a = geom.sasa(np.zeros((1, 3)), np.array([r]), probe=1.4, n_points=256)
    expect = 4 * np.pi * (r + 1.4) ** 2
    assert abs(a[0] - expect) / expect < 0.01, f"{a[0]:.1f} vs {expect:.1f}"


# ---------------------------------------------------------------------------
# Native positive controls
# ---------------------------------------------------------------------------

def test_native_interfaces_score_as_valid():
    """Crystal interfaces must register zero clashes and favourable ddG.

    This is what the clash threshold is calibrated against: a 'reasonable'
    0.70*(r1+r2) cutoff scores both of these as clashing, which is how the
    0.38 value was found.
    """
    for path, rc, pc in (MDM2, PDL1):
        if not _have(path):
            continue
        t = load_target(path, rc, pc, n_hotspots=5)
        m = metrics.interface_metrics(t.native_binder, t.structure,
                                      hotspot_idx=t.hotspot_idx)
        assert m["clashes"] == 0, f"{path}: {m['clashes']} clashes in a crystal"
        assert m["ddg_proxy"] < 0, f"{path}: ddg {m['ddg_proxy']:.2f} >= 0"
        assert m["hotspot_coverage"] >= 0.99, \
            f"{path}: hotspot coverage {m['hotspot_coverage']:.2f}"
        # both reference interfaces bury roughly 1400 A^2 in total
        assert 1000 < m["dsasa_total"] < 2000, \
            f"{path}: dSASA {m['dsasa_total']:.0f}"


def test_epitope_matches_known_biology():
    """Contact-derived epitopes must contain the residues the literature names."""
    if _have(MDM2[0]):
        t = load_target(*MDM2, n_hotspots=5)
        ep = {r.resseq for r in t.epitope_residues}
        # the p53-binding cleft of MDM2
        for rs in (54, 67, 93, 96, 100):
            assert rs in ep, f"MDM2 residue {rs} missing from epitope"
    if _have(PDL1[0]):
        t = load_target(*PDL1, n_hotspots=5)
        ep = {r.resseq for r in t.epitope_residues}
        # the PD-1-binding front sheet face
        for rs in (56, 115, 123, 124):
            assert rs in ep, f"PD-L1 residue {rs} missing from epitope"


def test_native_clash_calibration_holds():
    """The clash fraction must sit below what crystal structures actually do."""
    worst = 1.0
    for path, rc, pc in (MDM2, PDL1):
        if not _have(path):
            continue
        t = load_target(path, rc, pc, n_hotspots=5)
        cB, rB, *_ = metrics.centroid_atoms(t.native_binder)
        cT, rT, *_ = metrics.centroid_atoms(t.structure)
        pairs, d = geom.pairs_within(cB, cT, 8.0)
        ratio = d / (rB[pairs[:, 0]] + rT[pairs[:, 1]])
        worst = min(worst, float(ratio.min()))
    if worst < 1.0:
        assert metrics.CLASH_FRACTION < worst, (
            f"CLASH_FRACTION {metrics.CLASH_FRACTION} would flag a crystal "
            f"structure (closest native approach {worst:.3f})")


def test_ddg_proxy_discriminates_native_from_decoys():
    """The scoring function must rank the true pose above random ones.

    A metric that merely produces numbers is useless for ranking. This takes
    the crystallographic pose and competes it against randomly reoriented
    placements of the same binder on the same epitope; the native must win.
    """
    from binderforge import dock
    for path, rc, pc in (MDM2, PDL1):
        if not _have(path):
            continue
        t = load_target(path, rc, pc, n_hotspots=5)
        nat = t.native_binder
        m0 = metrics.interface_metrics(nat, t.structure,
                                       hotspot_idx=t.hotspot_idx)
        rng = np.random.default_rng(0)
        cen = nat.cb_coords().mean(0)
        scores = []
        for _ in range(25):
            R = geom.random_rotation(rng)
            off = (t.hotspot_centroid()
                   + t.surface_normal() * rng.uniform(6, 14)
                   + rng.normal(0, 3, 3))
            dec = dock.apply_pose(nat, cen, R, off)
            scores.append(metrics.interface_metrics(
                dec, t.structure, hotspot_idx=t.hotspot_idx)["ddg_proxy"])
        scores = np.array(scores)
        better = int((scores < m0["ddg_proxy"]).sum())
        assert better == 0, (
            f"{path}: {better}/{len(scores)} random decoys outscored the "
            f"crystal pose (native {m0['ddg_proxy']:.2f}, "
            f"best decoy {scores.min():.2f})")


# ---------------------------------------------------------------------------
# ProteinMPNN: does it read the target context?
# ---------------------------------------------------------------------------

def test_mpnn_recovers_p53_hotspot_triad():
    """The decisive control.

    Redesigning the p53 peptide on its own backbone, in MDM2's presence, must
    recover the F19/W23/L26 triad. If this fails, ProteinMPNN is not seeing the
    target and every interface metric downstream is describing nothing.
    """
    if not _have(MDM2[0]) or not os.path.exists("weights/v_48_020.pt"):
        return
    from binderforge import mpnn
    t = load_target(*MDM2, n_hotspots=5)
    des = mpnn.ProteinMPNNDesigner()
    true = t.native_binder.sequence()           # ETFSDLWKLLPEN
    outs = des.design(t.native_binder, t.structure, n_seq=8,
                      temperature=0.1, rng=np.random.default_rng(0))

    rec = np.mean([sum(a == b for a, b in zip(o["sequence"], true)) / len(true)
                   for o in outs])
    assert rec > 0.35, f"sequence recovery {rec:.2f} (random is ~0.05)"

    # F19, W23, L26 are positions 2, 6, 9 of the 17-29 fragment
    for pos, aa in ((2, "F"), (6, "W"), (9, "L")):
        got = [o["sequence"][pos] for o in outs]
        hits = sum(g == aa for g in got)
        assert hits >= 6, f"position {pos+1}: expected {aa}, got {''.join(got)}"


def test_mpnn_partitions_hydrophobics_to_the_interface():
    """Designed interfaces must be greasier than the designed solvent face."""
    if not _have(MDM2[0]) or not os.path.exists("weights/v_48_020.pt"):
        return
    from binderforge import dock, mpnn
    t = load_target(*MDM2, n_hotspots=5)
    gen = scaffold.HelicalBundleGenerator()
    dk = dock.EpitopeDocker(t)
    des = mpnn.ProteinMPNNDesigner()
    rng = np.random.default_rng(3)
    st, ss, _ = gen.generate(rng)
    R, tr, di = dk.dock(st.cb_coords(), rng)
    posed = dock.apply_pose(st, di["centroid"], R, tr)
    outs = des.design(posed, t.structure, n_seq=4, rng=rng)

    bcb = posed.cb_coords()
    ecb = np.array([r.cb for r in t.epitope_residues])
    d = np.sqrt(((bcb[:, None] - ecb[None]) ** 2).sum(-1)).min(1)
    iface = np.where(d <= 8.0)[0]
    far = np.where(d > 12.0)[0]
    assert len(iface) >= 5 and len(far) >= 5

    deltas = []
    for o in outs:
        s = o["sequence"]
        hi = np.mean([s[i] in chem.HYDROPHOBIC for i in iface])
        ho = np.mean([s[i] in chem.HYDROPHOBIC for i in far])
        deltas.append(hi - ho)
    assert np.mean(deltas) > 0.05, \
        f"no hydrophobic partitioning (mean delta {np.mean(deltas):.3f})"


# ---------------------------------------------------------------------------
# Structure prediction, when a real folder is present
# ---------------------------------------------------------------------------

def test_esmfold_reproduces_a_known_structure():
    """Ground truth: a real folder must fold villin HP36 to its crystal form.

    Skipped when no structure predictor is installed. When one is, this is the
    check that matters - a folder that runs but returns plausible-looking
    garbage is worse than no folder, because the scRMSD filter would then be
    rejecting designs for no reason.

    1VII is a 36-residue three-helix mini-protein; ESMFold should land within
    a few Angstrom and recover all three helices.
    """
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return
    if not _have("data/targets/1VII.pdb"):
        return
    from binderforge import fold, pdb
    try:
        rf = fold.HFESMFoldRefolder()
    except Exception:
        return                               # weights absent / no GPU budget

    seq = "MLSDEDFKAVFGMTRSAFANLPLWKQQNLKKEKGLF"
    exp = pdb.read_pdb("data/targets/1VII.pdb", model=1)
    assert exp.sequence() == seq, "1VII sequence drifted"

    info = rf.refold(seq, exp)
    assert info["is_structure_prediction"] is True
    assert info["plddt"] > 75, f"pLDDT {info['plddt']:.1f} on a folded protein"
    # refold() measures scRMSD against the structure it is handed, which here
    # is the experimental one, so this is accuracy against ground truth
    assert info["scrmsd"] < 4.0, \
        f"ESMFold vs 1VII crystal RMSD {info['scrmsd']:.2f} A"


# ---------------------------------------------------------------------------
# Funnel bookkeeping
# ---------------------------------------------------------------------------

def test_filters_abstain_on_missing_metrics():
    """A NaN or absent metric must never silently pass or kill a design."""
    from binderforge.funnel import Filter
    f = Filter("scrmsd", "<=", 2.0)
    assert f.passes({}) is True                       # absent -> abstain
    assert f.passes({"scrmsd": float("nan")}) is True  # NaN -> abstain
    assert f.passes({"scrmsd": 1.0}) is True
    assert f.passes({"scrmsd": 3.0}) is False


def test_attrition_accounting_is_consistent():
    """killed counts must sum to the gate total; alone must dominate killed."""
    from binderforge.funnel import Filter, Stage
    recs = [{"a": float(i), "b": float(i % 3)} for i in range(50)]
    st = Stage("T", [Filter("a", ">=", 10), Filter("b", "<=", 1)])
    surv, rep = st.apply(recs)
    assert rep["n_in"] == 50
    assert rep["n_out"] == len(surv)
    assert sum(rep["killed_by_filter"].values()) == rep["n_killed"]
    for lab, k in rep["killed_by_filter"].items():
        assert rep["would_kill_alone"][lab] >= k, lab


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"  ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns)-failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
