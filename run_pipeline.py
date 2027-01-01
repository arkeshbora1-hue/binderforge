#!/usr/bin/env python
"""Protein binder design funnel - end to end.

  python run_pipeline.py --toy                 # hour-six smoke test (MDM2)
  python run_pipeline.py --target pdl1 -n 10000

Stages
  1  backbone generation      parametric helical bundles  (RFdiffusion slot)
  1b rigid-body docking       onto the epitope's hotspots
  2  inverse folding          ProteinMPNN, real weights, in complex context
  3  interface metrics        centroid mode
  4  refold / self-consistency  real ESMFold2 if available, else triage
  5  selection                rank and take the final panel
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from binderforge import fold, funnel, metrics, pipeline, report
from binderforge.target import load_target

TARGETS = {
    "mdm2": {"path": "data/targets/1YCR.pdb", "receptor_chain": "A",
             "partner_chain": "B", "name": "MDM2",
             "n_hotspots": 5,
             "note": "p53-binding cleft; native binder is the p53 "
                     "transactivation helix (res 17-29)"},
    "pdl1": {"path": "data/targets/4ZQK.pdb", "receptor_chain": "A",
             "partner_chain": "B", "name": "PD-L1",
             "n_hotspots": 5,
             "note": "PD-1-binding front sheet face of the IgV domain"},
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="pdl1", choices=sorted(TARGETS))
    ap.add_argument("-n", "--n-backbones", type=int, default=10000)
    ap.add_argument("--n-seq", type=int, default=4,
                    help="ProteinMPNN sequences per surviving backbone")
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--n-final", type=int, default=5)
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--size-min", type=int, default=52)
    ap.add_argument("--size-max", type=int, default=72)
    ap.add_argument("--max-to-design", type=int, default=2000,
                    help="cap on backbones entering ProteinMPNN")
    ap.add_argument("--toy", action="store_true",
                    help="small run on MDM2 for a smoke test")
    ap.add_argument("--emit-records", default=None, metavar="PATH",
                    help="shard mode: after inverse folding, dump the design "
                         "records to PATH and stop. merge_shards.py pools "
                         "shards and applies the remaining gates globally, so "
                         "attrition statistics stay whole-population.")
    args = ap.parse_args(argv)

    if args.toy:
        args.target = "mdm2"
        args.n_backbones = min(args.n_backbones, 400)
        args.max_to_design = 60
        args.n_seq = 3

    cfg = TARGETS[args.target]
    outdir = args.outdir or f"runs/{args.target}_{time.strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(outdir, exist_ok=True)

    print("=" * 74)
    print(f"BINDER DESIGN FUNNEL  ->  {cfg['name']}")
    print(f"  {cfg['note']}")
    print(f"  {args.n_backbones} backbones | {args.workers} workers | "
          f"out: {outdir}")
    print("=" * 74)

    target = load_target(cfg["path"], cfg["receptor_chain"],
                         cfg.get("partner_chain"), name=cfg["name"],
                         n_hotspots=cfg.get("n_hotspots", 5))
    print(target.describe())

    # --- native positive control -------------------------------------
    native = None
    if target.native_binder is not None and len(target.native_binder):
        nm = metrics.interface_metrics(target.native_binder, target.structure,
                                       hotspot_idx=target.hotspot_idx)
        native = {k: v for k, v in nm.items() if not k.startswith("_")}
        native.update(metrics.sequence_descriptors(
            target.native_binder.sequence()))
        print(f"\nnative control ({target.native_binder.sequence()}):")
        print(f"  dSASA {native['dsasa_total']:.0f} A^2 | "
              f"ddg_proxy {native['ddg_proxy']:.2f} | "
              f"hotspot_cov {native['hotspot_coverage']:.2f} | "
              f"clashes {native['clashes']:.0f}")

    timings = {}
    t_all = time.time()

    # --- stage 1: generate + dock -------------------------------------
    print(f"\n[1] generating and docking {args.n_backbones} backbones ...")
    t0 = time.time()
    seeds = [(args.seed + i, cfg, (args.size_min, args.size_max))
             for i in range(args.n_backbones)]
    recs = pipeline.pmap(pipeline.gen_and_dock, seeds, args.workers,
                         desc="gen+dock")
    gen_failed = [r for r in recs if r.get("_failed")]
    recs = [r for r in recs if not r.get("_failed")]
    timings["generate_dock"] = time.time() - t0
    print(f"    {len(recs)} backbones built "
          f"({len(gen_failed)} generation failures) in "
          f"{timings['generate_dock']:.1f}s")

    stages = funnel.default_stages(native_ref=native, n_final=args.n_final)
    g1, g2, g3, g4, g5 = stages

    # --- gate 1 --------------------------------------------------------
    print("\n[gate] geometry")
    _t = time.time(); surv1, rep1 = g1.apply(recs); rep1["seconds"] = time.time() - _t
    print(f"  G1 geometry          {rep1['n_in']:>6d} -> {rep1['n_out']:>5d}")

    # cap what goes into the expensive stage, best-docked first
    capped_note = None
    if len(surv1) > args.max_to_design:
        surv1.sort(key=lambda r: r["dock_score"])
        capped_note = (f"{len(surv1)} passed G1; only the best "
                       f"{args.max_to_design} by dock score enter ProteinMPNN "
                       f"(cost control, not a quality judgement)")
        print(f"  {capped_note}")
        for r in surv1[args.max_to_design:]:
            r["_died_at"] = "G1 cost cap"
            r["_died_by"] = "dock_score rank cap"
        surv1 = surv1[:args.max_to_design]

    # --- stage 2: inverse folding + metrics ----------------------------
    print(f"\n[2] ProteinMPNN on {len(surv1)} backbones "
          f"x {args.n_seq} sequences ...")
    t0 = time.time()
    jobs = [(r, cfg, args.n_seq, args.temperature, "weights/v_48_020.pt", True)
            for r in surv1]
    nested = pipeline.pmap(pipeline.design_and_score, jobs, args.workers,
                           desc="design")
    designs = [d for sub in nested for d in sub if not d.get("_failed")]
    mpnn_failed = [d for sub in nested for d in sub if d.get("_failed")]
    timings["design"] = time.time() - t0
    print(f"    {len(designs)} designed sequences in {timings['design']:.1f}s "
          f"({len(mpnn_failed)} failures)")

    # --- shard mode: hand the population to merge_shards.py --------------
    if args.emit_records:
        payload = {
            "target": args.target,
            "n_backbones_built": len(recs),
            "n_generation_failures": len(gen_failed),
            "g1_report": rep1,
            "cost_cap_note": capped_note,
            "timings": timings,
            "records": [pipeline.record_to_jsonable(d) for d in designs],
        }
        with open(args.emit_records, "w") as fh:
            json.dump(payload, fh, default=float)
        print(f"\n[shard] wrote {len(designs)} design records -> "
              f"{args.emit_records}")
        return 0

    # --- gates 2 and 3 --------------------------------------------------
    print("\n[gate] interface and developability")
    _t = time.time(); surv2, rep2 = g2.apply(designs); rep2["seconds"] = time.time() - _t
    print(f"  G2 interface         {rep2['n_in']:>6d} -> {rep2['n_out']:>5d}")
    _t = time.time(); surv3, rep3 = g3.apply(surv2); rep3["seconds"] = time.time() - _t
    print(f"  G3 developability    {rep3['n_in']:>6d} -> {rep3['n_out']:>5d}")

    # --- stage 4: refold ------------------------------------------------
    rf = fold.best_available_refolder(verbose=True)
    print(f"\n[4] refolding {len(surv3)} survivors with {rf.name} ...")
    t0 = time.time()
    jobs = [(r, cfg, "weights/v_48_020.pt") for r in surv3]
    if getattr(rf, "is_structure_prediction", False):
        folded = pipeline.refold_all(rf, surv3)
    else:
        folded = pipeline.pmap(pipeline.refold_one, jobs, args.workers,
                               desc="refold")
    timings["refold"] = time.time() - t0
    print(f"    done in {timings['refold']:.1f}s")

    _t = time.time(); surv4, rep4 = g4.apply(folded); rep4["seconds"] = time.time() - _t
    print(f"  G4 refold            {rep4['n_in']:>6d} -> {rep4['n_out']:>5d}")
    _t = time.time(); surv5, rep5 = g5.apply(surv4); rep5["seconds"] = time.time() - _t
    print(f"  G5 selection         {rep5['n_in']:>6d} -> {rep5['n_out']:>5d}")

    timings["total"] = time.time() - t_all

    # --- assemble result -------------------------------------------------
    res = funnel.FunnelResult(
        target=cfg["name"],
        stage_reports=[rep1, rep2, rep3, rep4, rep5],
        survivors=surv5,
        all_records=recs,
        timings=timings,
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
            "n_backbones_requested": args.n_backbones,
            "n_generation_failures": len(gen_failed),
            "cost_cap_note": capped_note,
            "mpnn_temperature": args.temperature,
            "n_seq_per_backbone": args.n_seq,
            "seed": args.seed,
            "native_control": native,
        })

    # --- outputs -----------------------------------------------------------
    res.to_json(os.path.join(outdir, "funnel.json"))
    pdir = os.path.join(outdir, "designs")
    for r in surv5:
        pipeline.write_design(r, target, pdir)
    with open(os.path.join(outdir, "designs.fasta"), "w") as fh:
        for r in surv5:
            fh.write(f">{r['design_id']} ddg_proxy={r.get('ddg_proxy',0):.2f} "
                     f"dsasa={r.get('dsasa_total',0):.0f}\n"
                     f"{r['sequence']}\n")

    report.write_text_report(res, target, os.path.join(outdir, "report.txt"))
    report.write_html_report(res, target, os.path.join(outdir, "report.html"))
    report.print_funnel(res, target)

    print(f"\nwrote: {outdir}")
    print(f"  funnel.json, report.txt, report.html, designs.fasta, "
          f"designs/*.pdb ({len(surv5)} complexes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
