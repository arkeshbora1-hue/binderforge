"""Pipeline orchestration and parallel workers.

Worker functions live at module level because Windows spawns fresh processes
rather than forking, so everything a worker touches has to be importable and
picklable. Heavy objects (the ProteinMPNN weights, the loop library, the
target) are built lazily once per process and cached in module globals.
"""

from __future__ import annotations

import os
import time

import numpy as np

from . import dock, fold, metrics, mpnn, pdb, scaffold
from .target import load_target

# ---------------------------------------------------------------------------
# Per-process lazily-initialised singletons
# ---------------------------------------------------------------------------

_TARGET = None
_TARGET_KEY = None
_DOCKER = None
_GEN = None
_DESIGNER = None
_REFOLDER = None


def get_target(cfg):
    global _TARGET, _TARGET_KEY, _DOCKER
    key = tuple(sorted(cfg.items()))
    if _TARGET_KEY != key:
        _TARGET = load_target(cfg["path"], cfg["receptor_chain"],
                              cfg.get("partner_chain"), name=cfg["name"],
                              n_hotspots=cfg.get("n_hotspots", 5))
        _DOCKER = dock.EpitopeDocker(_TARGET)
        _TARGET_KEY = key
    return _TARGET, _DOCKER


def get_generator(size_range=(52, 72)):
    global _GEN
    if _GEN is None:
        _GEN = scaffold.HelicalBundleGenerator(size_range=size_range)
        scaffold.loop_library()
    return _GEN


def get_designer(weights="weights/v_48_020.pt", threads=1):
    global _DESIGNER
    if _DESIGNER is None:
        import torch
        torch.set_num_threads(threads)
        _DESIGNER = mpnn.ProteinMPNNDesigner(weights=weights)
    return _DESIGNER


def get_refolder(weights="weights/v_48_020.pt"):
    global _REFOLDER
    if _REFOLDER is None:
        _REFOLDER = fold.best_available_refolder(
            designer=get_designer(weights), verbose=False)
    return _REFOLDER


# ---------------------------------------------------------------------------
# Stage A worker: generate a backbone and dock it
# ---------------------------------------------------------------------------

def gen_and_dock(args):
    """args = (seed, target_cfg, size_range). Returns a record or None."""
    seed, cfg, size_range = args
    tgt, dk = get_target(cfg)
    gen = get_generator(tuple(size_range))
    rng = np.random.default_rng(seed)

    out = gen.generate(rng)
    if out is None:
        return {"design_id": f"d{seed:06d}", "_failed": "backbone_generation"}
    st, ss, info = out
    R, t, di = dk.dock(st.cb_coords(), rng)
    posed = dock.apply_pose(st, di["centroid"], R, t)

    N = np.array([r.atoms["N"] for r in posed.residues])
    CA = np.array([r.atoms["CA"] for r in posed.residues])
    C = np.array([r.atoms["C"] for r in posed.residues])

    return {
        "design_id": f"d{seed:06d}",
        "seed": int(seed),
        "length": int(info["length"]),
        "n_helices": int(info["n_helices"]),
        "frac_helix": float(info["frac_helix"]),
        "radius_of_gyration": float(info["rg"]),
        "ss": ss,
        "dock_hot_covered": float(di["hot_covered"]),
        "dock_contacts": float(di["contacts"]),
        "dock_contact_res": float(di["contact_res"]),
        "dock_clashes": float(di["clashes"]),
        "dock_score": float(di["score"]),
        "dock_min_dist": float(di["min_dist"]),
        "_N": N, "_CA": CA, "_C": C,
    }


# ---------------------------------------------------------------------------
# Stage B worker: inverse fold + interface metrics
# ---------------------------------------------------------------------------

def _rebuild(rec):
    return scaffold.backbone_to_structure(rec["_N"], rec["_CA"], rec["_C"],
                                          chain="A")


def design_and_score(args):
    """args = (record, target_cfg, n_seq, temperature, weights, exact_score).

    Returns a list of records, one per designed sequence.
    """
    rec, cfg, n_seq, temperature, weights, exact = args
    tgt, _ = get_target(cfg)
    des = get_designer(weights)
    binder = _rebuild(rec)
    rng = np.random.default_rng(rec["seed"] + 7919)

    try:
        seqs = des.design(binder, tgt.structure, n_seq=n_seq,
                          temperature=temperature, rng=rng,
                          exact_score=exact)
    except Exception as e:                       # keep the funnel running
        bad = dict(rec); bad["_failed"] = f"mpnn:{type(e).__name__}"
        return [bad]

    out = []
    for k, s in enumerate(seqs):
        m, b = metrics.score_design(binder, tgt.structure, s["sequence"],
                                    hotspot_idx=tgt.hotspot_idx)
        r = dict(rec)
        r.pop("_per_res_binder", None)
        r["design_id"] = f"{rec['design_id']}_s{k}"
        r["sequence"] = s["sequence"]
        r["mpnn_nll"] = s["score"]
        r["mpnn_temperature"] = temperature
        for kk, vv in m.items():
            if kk.startswith("_"):
                continue
            r[kk] = vv
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# Stage C worker: refold / self-consistency
# ---------------------------------------------------------------------------

def refold_one(args):
    rec, cfg, weights = args
    rf = get_refolder(weights)
    binder = _rebuild(rec)
    try:
        info = rf.refold(rec["sequence"], binder, designed_ss=rec.get("ss"),
                         rng=np.random.default_rng(rec["seed"] + 104729))
    except Exception as e:
        info = {"fold_backend": "failed", "is_structure_prediction": False,
                "fold_confidence_proxy": float("nan"),
                "scrmsd": float("nan"), "plddt": float("nan"),
                "fold_error": f"{type(e).__name__}: {e}"}
    r = dict(rec)
    r.update(info)
    return r


def refold_all(rf, records, report_every=20, verbose=True):
    """Refold every record with one model instance, in this process.

    A real structure predictor holds several GB of weights, so it is loaded
    once and driven serially; handing it to pmap would multiply the model by
    the worker count and exhaust the device. Surrogate backends are cheap and
    still go through pmap at the call site.
    """
    out = []
    t0 = time.time()
    for i, r in enumerate(records):
        binder = _rebuild(r)
        try:
            info = rf.refold(r["sequence"], binder, designed_ss=r.get("ss"),
                             rng=np.random.default_rng(r["seed"] + 104729))
        except Exception as e:
            info = {"fold_backend": "failed",
                    "is_structure_prediction": False,
                    "fold_confidence_proxy": float("nan"),
                    "scrmsd": float("nan"), "plddt": float("nan"),
                    "fold_error": f"{type(e).__name__}: {e}"}
        rr = dict(r)
        rr.update(info)
        out.append(rr)
        if verbose and ((i + 1) % report_every == 0 or i + 1 == len(records)):
            el, done = time.time() - t0, i + 1
            ok = [x["plddt"] for x in out if x.get("plddt") == x.get("plddt")]
            mp = np.mean(ok) if ok else float("nan")
            print(f"    refold {done}/{len(records)}  {el:.0f}s elapsed, "
                  f"~{el/done*(len(records)-done):.0f}s left, "
                  f"mean pLDDT {mp:.1f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Parallel map helper
# ---------------------------------------------------------------------------

def pmap(fn, items, workers, chunksize=None, desc="", verbose=True):
    """Map over items, in processes when workers > 1."""
    n = len(items)
    if n == 0:
        return []
    t0 = time.time()
    if workers <= 1:
        out = []
        for i, it in enumerate(items):
            out.append(fn(it))
            if verbose and desc and (i + 1) % max(1, n // 10) == 0:
                print(f"    {desc}: {i+1}/{n} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        return out

    from concurrent.futures import ProcessPoolExecutor
    cs = chunksize or max(1, n // (workers * 8))
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(fn, items, chunksize=cs)):
            out.append(r)
            if verbose and desc and (i + 1) % max(1, n // 10) == 0:
                print(f"    {desc}: {i+1}/{n} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def record_to_jsonable(rec):
    """Make a design record JSON-safe, keeping the backbone coordinates."""
    out = {}
    for k, v in rec.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def record_from_jsonable(rec):
    """Inverse of record_to_jsonable: restore coordinate arrays."""
    out = dict(rec)
    for k in ("_N", "_CA", "_C"):
        if k in out and out[k] is not None:
            out[k] = np.asarray(out[k], dtype=float)
    return out


def write_design(rec, target, outdir):
    """Write the binder:target complex for one design."""
    os.makedirs(outdir, exist_ok=True)
    binder = _rebuild(rec)
    b = mpnn.apply_sequence(binder, rec["sequence"])
    path = os.path.join(outdir, f"{rec['design_id']}.pdb")
    remarks = [
        f"design_id {rec['design_id']}",
        f"target {target.name}",
        f"sequence {rec['sequence']}",
        f"length {rec.get('length')}  helices {rec.get('n_helices')}",
        f"dsasa_total {rec.get('dsasa_total', float('nan')):.1f}",
        f"ddg_proxy {rec.get('ddg_proxy', float('nan')):.2f}",
        f"hotspot_coverage {rec.get('hotspot_coverage', float('nan')):.2f}",
        f"mpnn_nll {rec.get('mpnn_nll', float('nan')):.3f}",
        f"fold_backend {rec.get('fold_backend', 'n/a')}",
        f"scrmsd {rec.get('scrmsd', float('nan'))}",
        "chain A = designed binder, chain B = target",
    ]
    pdb.write_pdb(path, [("A", b), ("B", target.structure)], remarks=remarks)
    return path
