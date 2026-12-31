# binderforge — a de novo protein binder design funnel

Ten thousand designs down to five, against a named target, with the filter that
killed each stage recorded.

```bash
bash fetch_targets.sh                       # pull 1YCR + 4ZQK from the RCSB
python run_pipeline.py --toy                # smoke test on MDM2 (~90 s)
python run_pipeline.py --target pdl1 -n 10000
```

## Targets

| | target | structure | epitope from | native binder (positive control) |
|---|---|---|---|---|
| named | **PD-L1** IgV domain | 4ZQK chain A | real PD-1 contacts | PD-1 (chain B) |
| toy | **MDM2** | 1YCR chain A | real p53 contacts | p53 helix `ETFSDLWKLLPEN` |

Both are co-crystal complexes, chosen so the epitope is defined by actual atomic
contact rather than recollection, and so the native partner doubles as a
positive control. A metric that scores p53 badly against MDM2 is a broken
metric, and you find that out in minutes instead of after burning GPU hours.

## The funnel

| stage | what it does | implementation |
|---|---|---|
| 1 | backbone generation | parametric α-helical bundles (**stands in for RFdiffusion**) |
| 1b | rigid-body docking onto the epitope | hierarchical search + Metropolis refinement |
| 2 | inverse folding | **real ProteinMPNN** `v_48_020`, in complex context |
| 3 | interface metrics | centroid mode |
| 4 | refold / self-consistency | real ESMFold2 if reachable, else **a labelled proxy** |
| 5 | selection | rank, take the panel |

Cost ordering is deliberate: cheap geometric gates run before ProteinMPNN, and
ProteinMPNN runs before anything claiming to be structure prediction, so the
expensive stage only ever sees survivors.

## What is real and what is a substitute

Stated plainly, because a funnel that hides this is worse than useless.

**Real.** ProteinMPNN is the published network and the published weights,
1.66 M parameters, run in complex mode with the target chain held fixed. It is
load-bearing and it is verified: redesigning the native p53 peptide on its own
backbone recovers **53 % of the sequence** (random ≈ 5 %) and recovers the
**F19/W23/L26 hotspot triad in 8 of 8 samples** — the exact pharmacophore that
drives p53–MDM2 binding. Burial, contacts and SASA are computed with
Shrake–Rupley; secondary structure with a Kabsch–Sander H-bond assignment.

The scoring function is checked for *discrimination*, not just plausibility:
competed against 40 randomly reoriented placements of the same binder on the
same epitope, the crystallographic pose ranks **1st of 41** on both targets
(z = −2.89 for MDM2, −1.20 for PD-L1). A metric that cannot beat a decoy
cannot rank a design.

**Substituted.** Backbones come from a parametric helical-bundle generator, not
RFdiffusion. This is the pre-diffusion approach to the same problem and it runs
in 66 ms on a CPU, which is what makes a ten-thousand-design funnel
demonstrable without a cluster. The cost is a narrower topology space: 2–4
helix bundles only, no β or mixed folds.

**Proxy, and labelled as such everywhere.** No structure predictor was
available in the development environment — ESMFold pulls in openfold's
structure module and triangular attention, which need a source build. Stage 4
therefore ran a local triage score from Chou–Fasman propensity agreement and
ProteinMPNN monomer likelihood. It can reject sequences that plainly fail to
encode their designed fold; it **cannot** confirm that one does, and it yields
no scRMSD and no pLDDT. The report prints `[PROXY]` on every such number and
the `scrmsd ≤ 2 Å` / `pLDDT ≥ 80` filters **abstain** rather than silently
passing designs. This is the single largest gap between this run and a real
campaign.

To close it, set a key and rerun — nothing else changes:

```bash
export BIOHUB_API_KEY=...      # real ESMFold2, incl. complex prediction
```

## Why the thresholds are what they are

Every filter carries a rationale tagged by provenance: `(native)` measured on
the target's own crystal binder, `(lit)` from published campaigns, `(cal)`
calibrated against this pipeline's own distributions. They live in one table in
`binderforge/funnel.py` so they can be argued with.

Two worked examples of calibration actually changing a number:

- **Clash threshold.** A physically reasonable-looking `d < 0.70·(r₁+r₂)` scores
  *both* reference crystal interfaces as clashing. Native interfaces reach
  `d/(r₁+r₂) = 0.40`, so the threshold is 0.38 — centroid pseudo-atoms stand in
  for a distribution of real atoms and legitimately interpenetrate.
- **Burial.** Raw dSASA rewards bigger binders by construction: a design buried
  2206 Å² against the native's 1403 looks better until you normalise, at which
  point it is 19 Å²/residue against the p53 peptide's 57. The peptide sits in a
  deep groove; the bundle spreads shallower across a broader face. The funnel
  filters on `dsasa_per_residue`, not raw area.

## Reading the attrition report

Each gate reports two numbers per filter, and they mean different things:

- **killed** — designs for which this was the *first* failing filter. These sum
  to the gate's total.
- **alone** — designs this filter would reject on its own, ignoring the others.
  Always ≥ killed.

A filter with a large *alone* and a tiny *killed* is redundant: something
cheaper already caught those designs. That comparison is the point of the
report — it tells you whether a gate is doing independent work, and whether
your thresholds or your generator are the thing to fix.

## Outputs

```
runs/<target>_<stamp>/
  report.txt     the funnel, the attrition attribution, the caveats
  report.html    same, rendered
  funnel.json    every stage report and every surviving record
  designs.fasta  the final panel
  designs/*.pdb  binder (chain A) + target (chain B) complexes
```

## Running at scale

`main.nf` shards the embarrassingly-parallel wide end (generation + docking +
ProteinMPNN) and merges before the gates, so attrition statistics stay
whole-population rather than per-shard:

```bash
nextflow run main.nf -profile slurm --target pdl1 --n_backbones 10000 --shards 20
```

The shard and merge steps it calls are tested (`--emit-records` →
`merge_shards.py`); **Nextflow itself was not run here**, so try a small shard
count before trusting it. A CPU `Dockerfile` is included — no GPU is needed for
what runs today.

## Layout

```
binderforge/
  chem.py      radii, propensities, H-bond chemistry
  pdb.py       fixed-column PDB I/O, ideal CB, carbonyl placement
  geom.py      transforms, Shrake-Rupley SASA, cell lists, DSSP-like SS
  target.py    epitope discovery and hotspot ranking
  scaffold.py  NeRF chain building, loop library, bundle assembly
  dock.py      hierarchical epitope docking
  mpnn.py      ProteinMPNN in complex mode
  metrics.py   centroid-mode interface metrics
  fold.py      refolding backends (real / remote / proxy)
  funnel.py    filters, gates, attrition accounting
  report.py    text + HTML reporting
  pipeline.py  parallel workers and orchestration
```

Dependencies are numpy, scipy and torch. PDB parsing, SASA, secondary structure
and geometry are implemented locally rather than pulled from Biopython, so the
funnel runs anywhere numpy runs.

## Honest limits

- No experimental validation. Published campaigns see single-digit-percent hit
  rates for designs passing filters of this kind, so a five-design panel is a
  starting point for ordering genes, not a result.
- `ddg_proxy` is a transparent weighted sum of interface terms. It is not a
  force field and not a Rosetta ddG. Rank within a run; never read it as an
  affinity.
- Lawrence–Colman shape complementarity and buried-unsatisfied-polar counts are
  *not* computed — they need packed rotamers, which centroid mode does not have.
- ProteinMPNN on idealised helical backbones emits poly-E/poly-K stretches.
  `max_charge_run` is the explicit guard; it is a mitigation, not a cure.
