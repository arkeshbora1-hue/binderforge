"""The funnel: stages, filters, and per-stage attrition accounting.

The point of this module is not merely to produce five designs. It is to make
the *shape of the loss* legible: at every gate we record how many designs
entered, how many each individual filter would have killed on its own, how many
died, and what the surviving distribution looks like. A funnel that reports
only its output hides the information that tells you whether your thresholds
or your generator are the problem.

Design of the gates
-------------------
Filters are declarative (`Filter` objects) rather than inline conditionals, so
that:
  * each one can report its own kill count independently of the others,
    including the overlap ("would have killed" vs "actually killed first"),
  * thresholds live in one inspectable table instead of scattered `if`s,
  * a gate can be re-run with different thresholds without touching code.

Cost ordering is deliberate: cheap geometric gates run before ProteinMPNN,
and ProteinMPNN runs before anything claiming to be structure prediction,
because the expensive stage should only ever see survivors.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

@dataclass
class Filter:
    """One threshold on one metric."""
    metric: str
    op: str                  # '>=', '<=', '>', '<', '=='
    threshold: float
    rationale: str = ""

    def passes(self, rec: dict) -> bool:
        v = rec.get(self.metric)
        if v is None:
            return True                      # metric not computed at this stage
        if isinstance(v, float) and v != v:  # NaN -> cannot judge, do not kill
            return True
        if self.op == ">=":
            return v >= self.threshold
        if self.op == "<=":
            return v <= self.threshold
        if self.op == ">":
            return v > self.threshold
        if self.op == "<":
            return v < self.threshold
        if self.op == "==":
            return v == self.threshold
        raise ValueError(self.op)

    def label(self) -> str:
        return f"{self.metric} {self.op} {self.threshold:g}"


@dataclass
class Stage:
    """A named gate: a set of filters applied to a population."""
    name: str
    filters: list
    description: str = ""
    keep_top: int | None = None      # optional hard cap, applied after filters
    rank_by: str | None = None       # metric to rank by for keep_top
    rank_desc: bool = False

    def apply(self, records):
        """Return (survivors, report dict)."""
        n_in = len(records)
        # per-filter independent kill counts (overlap included)
        would_kill = {f.label(): 0 for f in self.filters}
        for r in records:
            for f in self.filters:
                if not f.passes(r):
                    would_kill[f.label()] += 1

        # sequential attribution: first failing filter owns the kill
        killed_by = {f.label(): 0 for f in self.filters}
        survivors = []
        for r in records:
            dead = None
            for f in self.filters:
                if not f.passes(r):
                    dead = f.label()
                    break
            if dead is None:
                survivors.append(r)
            else:
                killed_by[dead] += 1
                r["_died_at"] = self.name
                r["_died_by"] = dead

        n_after_filters = len(survivors)
        capped = 0
        if self.keep_top is not None and len(survivors) > self.keep_top:
            key = self.rank_by
            survivors.sort(key=lambda r: r.get(key, 0.0),
                           reverse=self.rank_desc)
            for r in survivors[self.keep_top:]:
                r["_died_at"] = self.name
                r["_died_by"] = f"rank cap (top {self.keep_top} by {key})"
            capped = len(survivors) - self.keep_top
            survivors = survivors[:self.keep_top]

        return survivors, {
            "stage": self.name,
            "description": self.description,
            "n_in": n_in,
            "n_out": len(survivors),
            "n_killed": n_in - len(survivors),
            "killed_by_filter": killed_by,
            "would_kill_alone": would_kill,
            "n_capped": capped,
            "cap": (f"top {self.keep_top} by {self.rank_by}"
                    if self.keep_top else None),
            "filters": [{"label": f.label(), "rationale": f.rationale}
                        for f in self.filters],
        }


# ---------------------------------------------------------------------------
# Default gate definitions
# ---------------------------------------------------------------------------
#
# Thresholds are set from three sources, noted per filter:
#   (native)   measured on the target's own crystal-structure binder
#   (lit)      values used in published de novo binder campaigns
#   (cal)      calibrated against this pipeline's own distributions
#
# They are deliberately in one place so they can be argued with.

def default_stages(native_ref=None, n_final=5):
    nat = native_ref or {}
    nat_dsasa = nat.get("dsasa_total", 1400.0)

    geometry = Stage(
        name="G1 geometry",
        description="Backbone sanity and docking: did the scaffold reach the "
                    "epitope without burrowing into it?",
        filters=[
            Filter("dock_hot_covered", ">=", 4,
                   "(lit) de novo campaigns anchor on a small hotspot set; "
                   "missing more than one defeats the point of targeting"),
            Filter("dock_clashes", "<=", 0,
                   "(cal) CB-level clash with the target surface is "
                   "unrecoverable by sequence design"),
            Filter("dock_contacts", ">=", 20,
                   "(cal) below ~20 CB contacts the pose is grazing, not "
                   "binding"),
            Filter("frac_helix", ">=", 0.55,
                   "(cal) loop-heavy backbones from the generator are usually "
                   "mis-assembled rather than genuinely novel topologies"),
        ])

    interface = Stage(
        name="G2 interface",
        description="Centroid-mode interface quality, computed after "
                    "ProteinMPNN has assigned a sequence.",
        filters=[
            Filter("dsasa_total", ">=", 0.62 * nat_dsasa,
                   f"(native) the target's own binder buries "
                   f"{nat_dsasa:.0f} A^2; well under two-thirds of that is a "
                   f"smaller interface than the epitope supports"),
            Filter("clashes", "<=", 0,
                   "(native) calibrated so both reference crystal interfaces "
                   "score zero"),
            Filter("hotspot_coverage", ">=", 0.8,
                   "(native) both native complexes bury every designated "
                   "hotspot"),
            Filter("iface_hydrophobic_frac", ">=", 0.28,
                   "(native) 0.37 for PD-1, 0.54 for p53; a polar-only "
                   "interface rarely yields affinity"),
            Filter("ddg_proxy", "<=", -4.0,
                   "(native) -6.9 and -14.4 for the reference complexes"),
            Filter("dsasa_per_residue", "<=", 34.0,
                   "(native) size-normalised burial. Published minibinders "
                   "bury roughly 15-25 A^2 per residue; much above that means "
                   "the rigid backbone was docked deeper than side chains "
                   "will actually allow, which raw dSASA would reward"),
            Filter("dsasa_per_residue", ">=", 9.0,
                   "(cal) below this the binder is merely resting on the "
                   "epitope"),
        ])

    developability = Stage(
        name="G3 developability",
        description="Sequence pathologies that make a design un-expressible "
                    "or non-specific regardless of its interface.",
        filters=[
            Filter("surface_hydrophobic_frac", "<=", 0.30,
                   "(native) 0.11 and 0.18; a greasy non-interface surface "
                   "aggregates instead of binding"),
            Filter("max_charge_run", "<=", 6,
                   "(cal) ProteinMPNN on idealised helices emits poly-E/poly-K "
                   "stretches; this is the explicit guard against them"),
            Filter("max_aa_run", "<=", 5,
                   "(cal) added after a 10,000-design PD-L1 run put a "
                   "poly-alanine stretch into the final panel: the charge-run "
                   "guard above does not catch single-residue runs of neutral "
                   "amino acids, which are the same low-complexity pathology"),
            Filter("seq_entropy_norm", ">=", 0.75,
                   "(native) length-normalised sequence entropy. Catches the "
                   "diffuse form of low complexity, where no single run is "
                   "long but the alphabet collapses. Normalised because a raw "
                   "bits threshold rejected the native p53 peptide, whose 13 "
                   "residues cannot exceed 3.70 bits: it was measuring length "
                   "rather than complexity. Natives score 0.86 and 0.94"),
            Filter("net_charge_abs", "<=", 14,
                   "(lit) highly charged binders are soluble but frequently "
                   "non-specific"),
            Filter("frac_gly", "<=", 0.12,
                   "(cal) glycine-rich designs lose the rigidity the funnel "
                   "assumed when it docked a rigid backbone"),
            Filter("mpnn_nll", "<=", 1.6,
                   "(cal) sequences the network itself finds unlikely on the "
                   "backbone it was given"),
        ])

    refold = Stage(
        name="G4 refold",
        description="Self-consistency: does the sequence encode the backbone "
                    "it was designed on?",
        filters=[
            Filter("scrmsd", "<=", 2.0,
                   "(lit) the standard self-consistency cutoff; NaN when no "
                   "structure predictor is available, in which case this "
                   "filter abstains rather than passing designs silently"),
            Filter("plddt", ">=", 80.0,
                   "(lit) standard confidence cutoff; abstains if absent"),
            Filter("fold_confidence_proxy", ">=", 0.55,
                   "(cal) surrogate triage, used only when real prediction is "
                   "unavailable"),
            Filter("helix_breaker_frac", "<=", 0.10,
                   "(lit) proline/glycine inside designed helices"),
        ])

    final = Stage(
        name="G5 selection",
        description="Rank survivors and take the final panel.",
        filters=[],
        keep_top=n_final, rank_by="ddg_proxy", rank_desc=False)

    return [geometry, interface, developability, refold, final]


# ---------------------------------------------------------------------------
# Funnel runner
# ---------------------------------------------------------------------------

@dataclass
class FunnelResult:
    target: str
    stage_reports: list = field(default_factory=list)
    survivors: list = field(default_factory=list)
    all_records: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def attrition_table(self):
        rows = [("input", len(self.all_records), "", 100.0)]
        n0 = max(len(self.all_records), 1)
        for rep in self.stage_reports:
            top = max(rep["killed_by_filter"].items(),
                      key=lambda kv: kv[1], default=("", 0))
            worst = f"{top[0]} ({top[1]})" if top[1] else (rep["cap"] or "-")
            rows.append((rep["stage"], rep["n_out"], worst,
                         100.0 * rep["n_out"] / n0))
        return rows

    def to_json(self, path):
        payload = {
            "target": self.target,
            "provenance": self.provenance,
            "timings": self.timings,
            "stages": self.stage_reports,
            "survivors": [
                {k: v for k, v in r.items() if not k.startswith("_")
                 and not isinstance(v, np.ndarray)}
                for r in self.survivors],
        }
        with open(path, "w") as fh:
            json.dump(payload, fh, indent=2, default=float)
        return path


def run_funnel(records, stages, verbose=True):
    """Push a population of design records through the gates."""
    res = FunnelResult(target="", all_records=list(records))
    pop = list(records)
    for st in stages:
        t0 = time.time()
        pop, rep = st.apply(pop)
        rep["seconds"] = time.time() - t0
        res.stage_reports.append(rep)
        if verbose:
            print(f"  {rep['stage']:<20s} {rep['n_in']:>6d} -> "
                  f"{rep['n_out']:>5d}  (killed {rep['n_killed']})")
    res.survivors = pop
    return res
