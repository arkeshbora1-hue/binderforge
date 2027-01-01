#!/usr/bin/env python
"""Pool sharded design records and apply the remaining gates globally.

Each shard runs backbone generation, docking and ProteinMPNN over its own slice
of seed space and emits its design records with --emit-records. This script
pools them and applies gates G2-G5 once, over the whole population, so the
attrition table describes the campaign rather than one shard of it. It also
means the final panel is selected across all shards instead of taking a few
from each.

  python merge_shards.py --target pdl1 --n-final 5 --out results shard_*.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

from binderforge import fold, funnel, metrics, pipeline, report
from binderforge.target import load_target
from run_pipeline import TARGETS


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+", help="shard JSON files (globs ok)")
    ap.add_argument("--target", default="pdl1", choices=sorted(TARGETS))
    ap.add_argument("--n-final", type=int, default=5)
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args(argv)

    paths = []
    for s in args.shards:
        paths.extend(sorted(glob.glob(s)) or [s])
    if not paths:
        print("no shard files found", file=sys.stderr)
        return 2

    cfg = TARGETS[args.target]
    os.makedirs(args.out, exist_ok=True)
    target = load_target(cfg["path"], cfg["receptor_chain"],
                         cfg.get("partner_chain"), name=cfg["name"],
                         n_hotspots=cfg.get("n_hotspots", 5))

    designs, built, genfail, g1_reports, notes = [], 0, 0, [], []
    timings = {"generate_dock": 0.0, "design": 0.0}
    for p in paths:
        with open(p) as fh:
            d = json.load(fh)
        designs += [pipeline.record_from_jsonable(r) for r in d["records"]]
        built += d.get("n_backbones_built", 0)
        genfail += d.get("n_generation_failures", 0)
        if d.get("g1_report"):
            g1_reports.append(d["g1_report"])
        if d.get("cost_cap_note"):
            notes.append(d["cost_cap_note"])
        for k in timings:
            timings[k] += d.get("timings", {}).get(k, 0.0)

    print(f"pooled {len(designs)} design records from {len(paths)} shards "
          f"({built} backbones built, {genfail} generation failures)")

    # merge the per-shard G1 reports into one
    g1 = _merge_reports(g1_reports) if g1_reports else None

    native = None
    if target.native_binder is not None and len(target.native_binder):
        nm = metrics.interface_metrics(target.native_binder, target.structure,
                                       hotspot_idx=target.hotspot_idx)
        native = {k: v for k, v in nm.items() if not k.startswith("_")}

    stages = funnel.default_stages(native_ref=native, n_final=args.n_final)
    _, g2, g3, g4, g5 = stages

    t_all = time.time()
    reports = ([g1] if g1 else [])

    _t = time.time(); surv, r2 = g2.apply(designs); r2["seconds"] = time.time()-_t
    reports.append(r2)
    _t = time.time(); surv, r3 = g3.apply(surv); r3["seconds"] = time.time()-_t
    reports.append(r3)

    rf = fold.best_available_refolder(verbose=True)
    print(f"refolding {len(surv)} survivors with {rf.name} ...")
    _t = time.time()
    if getattr(rf, "is_structure_prediction", False):
        # A real folder holds several GB of weights, so it is loaded once and
        # run in this process; fanning it across workers would multiply the
        # model by the worker count and exhaust the GPU.
        surv = _refold_inprocess(rf, surv)
    else:
        jobs = [(r, cfg, "weights/v_48_020.pt") for r in surv]
        surv = pipeline.pmap(pipeline.refold_one, jobs, args.workers,
                             desc="refold")
    timings["refold"] = time.time() - _t

    _t = time.time(); surv, r4 = g4.apply(surv); r4["seconds"] = time.time()-_t
    reports.append(r4)
    _t = time.time(); surv, r5 = g5.apply(surv); r5["seconds"] = time.time()-_t
    reports.append(r5)
    timings["total"] = time.time() - t_all

    res = funnel.FunnelResult(
        target=cfg["name"], stage_reports=reports, survivors=surv,
        all_records=[{}] * max(built, len(designs)), timings=timings,
        provenance={
            "target_pdb": cfg["path"],
            "receptor_chain": cfg["receptor_chain"],
            "epitope": [f"{r.one}{r.resseq}" for r in target.epitope_residues],
            "hotspots": [f"{r.one}{r.resseq}"
                         for r in target.hotspot_residues],
            "backbone_generator": "parametric helical bundle "
                                  "(RFdiffusion substitute)",
            "inverse_folding": "ProteinMPNN v_48_020 (real published weights)",
            "refold_backend": rf.name,
            "refold_is_structure_prediction": getattr(
                rf, "is_structure_prediction", False),
            "n_backbones_requested": built,
            "n_generation_failures": genfail,
            "cost_cap_note": "; ".join(notes) if notes else None,
            "native_control": native,
            "n_shards": len(paths),
        })

    res.to_json(os.path.join(args.out, "funnel.json"))
    for r in surv:
        pipeline.write_design(r, target, os.path.join(args.out, "designs"))
    with open(os.path.join(args.out, "designs.fasta"), "w") as fh:
        for r in surv:
            fh.write(f">{r['design_id']}\n{r['sequence']}\n")
    report.write_text_report(res, target, os.path.join(args.out, "report.txt"))
    report.write_html_report(res, target, os.path.join(args.out, "report.html"))
    report.print_funnel(res, target)
    return 0


def _refold_inprocess(rf, records, report_every=20):
    """Refold in this process, with the model loaded once."""
    out = []
    t0 = time.time()
    for i, r in enumerate(records):
        binder = pipeline._rebuild(r)
        try:
            info = rf.refold(r["sequence"], binder, designed_ss=r.get("ss"))
        except Exception as e:
            info = {"fold_backend": "failed",
                    "is_structure_prediction": False,
                    "fold_confidence_proxy": float("nan"),
                    "scrmsd": float("nan"), "plddt": float("nan"),
                    "fold_error": f"{type(e).__name__}: {e}"}
        rr = dict(r)
        rr.update(info)
        out.append(rr)
        if (i + 1) % report_every == 0 or i + 1 == len(records):
            el = time.time() - t0
            done = i + 1
            eta = el / done * (len(records) - done)
            ok = [x for x in out if x.get("plddt") == x.get("plddt")]
            mp = np.mean([x["plddt"] for x in ok]) if ok else float("nan")
            print(f"    refold {done}/{len(records)}  "
                  f"{el:.0f}s elapsed, ~{eta:.0f}s left, "
                  f"mean pLDDT {mp:.1f}", flush=True)
    return out


def _merge_reports(reps):
    """Sum per-shard gate reports into one whole-population report."""
    out = dict(reps[0])
    out["n_in"] = sum(r["n_in"] for r in reps)
    out["n_out"] = sum(r["n_out"] for r in reps)
    out["n_killed"] = sum(r["n_killed"] for r in reps)
    out["n_capped"] = sum(r.get("n_capped", 0) for r in reps)
    out["seconds"] = sum(r.get("seconds", 0.0) for r in reps)
    for key in ("killed_by_filter", "would_kill_alone"):
        agg = {}
        for r in reps:
            for k, v in r.get(key, {}).items():
                agg[k] = agg.get(k, 0) + v
        out[key] = agg
    return out


if __name__ == "__main__":
    sys.exit(main())
