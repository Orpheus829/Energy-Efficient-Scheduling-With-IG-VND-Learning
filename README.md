# CMS Scheduling -- Neural IG+VND via Ranking-Loss Repair Imitation

Energy-efficient scheduling for cellular manufacturing systems with
missing operations (PMO). A small self-attention network learns to
imitate local-search repair decisions, trained via a ranking loss on
brute-force destroy/repair evaluations -- deployed inside an Iterated
Greedy loop (destroy -> neural construct -> VND polish -> accept),
with no classical solver calls at decision time.

**This supersedes two earlier, abandoned directions** in this
project's history: a Deep-RL (SB3 MaskablePPO) approach, and a
label-free self-supervised differentiable-GNN approach. Both are
fully removed from this codebase, not just superseded in spirit.

**Architecture history**: the first working version of this had no correction step after construction -- a locally decent
repair scorer (55-64% hit-rate) still lost to GA in the full loop,
because one bad early placement in a greedy, no-lookahead repair had
no way to get fixed before the whole candidate got judged and
possibly discarded. The current architecture (IG+VND) adds a bounded
Variable Neighborhood Descent polish step between construction and
acceptance to address exactly that. The old destroy-repair-only
files are gone, not kept alongside the new ones -- see Structure
below for where their still-needed logic (label generation) now
lives.

## The approach, one paragraph

Start from a random permutation. Destroy: randomly remove `k=4` jobs.
Construct: a trained model scores every candidate reinsertion position
in one batched forward pass and picks the best-predicted one -- no
search, no classical solver, no GA/SA/NSGA-II calls at this point.
Polish: a bounded VND local search (adjacent swap -> relocation ->
block swap, restarting on any improvement) corrects mistakes the
greedy construction made, scored via the same exact-recursion
objective as everything else. Accept if not worse than the current
solution; repeat for a fixed number of iterations. The model is
trained entirely offline: brute-force greedy destroy/repair
evaluations are logged as `(partial_sequence, candidate_job,
candidate_position -> true_cost)` triples, and a **ranking loss** (not
regression) is used to train the model to predict the best position --
this was the single biggest lever found during development (MSE gave
a 6.7% argmax hit-rate; ranking loss gave 38.9% on one instance).

## Why self-attention, not a graph neural network

Earlier versions of this project used a bipartite job-machine GNN.
That encoder's value proposition -- propagating PMO/missing-operations
structure via message passing -- doesn't apply to the *repair* task:
which machines a job needs is already a deterministic fact available
directly as a raw feature (the job's own processing-time row), and the
exact recursion (not a learned approximation) computes the real cost
from it. The repair decision is fundamentally about **local sequence
context** (which jobs sit near the candidate insertion slot), which
self-attention over the current partial sequence is naturally suited
for, without the graph formalism's added complexity.

## Structure

```
data/
  data_generation.py     -- synthetic PMO-parameterized instance generator
  energy_profiles.py     -- FEC (Fixed Energy Consumption) model
  datasets/               -- 20 pre-generated instances (4 PMO levels x 5 seeds, 43x16)
graph/
  recursion.py            -- exact completion-time recursion (Sridhar & Rajendran 1996, eq. 5)
  cp_sat_checker.py       -- independent OR-Tools CP-SAT verification of recursion.py's
                             completion-time logic (ground-truth checker, offline only)
ig/
  generate_labels.py        -- destroy/repair_greedy (brute-force position search, the label
                               generator) + the pipeline that runs them across training
                               instances and logs repair triples. Never called by the
                               deployed system after label generation.
  vnd_polish.py              -- Variable Neighborhood Descent: the polish step between
                                 neural construction and accept/reject (adjacent swap ->
                                 relocation -> block swap neighborhoods)
  ranking_dataset.py         -- groups triples into ranking-loss training samples, builds features
  evaluate_generalization.py -- full pipeline: labels -> train -> evaluate on train AND
                                 held-out instances, reports Neural IG+VND vs GA on held-out
model/
  repair_scorer.py          -- self-attention repair-position scorer (the deployed model)
baseline/
  fitness.py                -- shared scoring function (same recursion + energy model everywhere)
  classical.py              -- GA, SA, NSGA-II baselines in one file (comparison only,
                               never called by the deployed ig_vnd.py)
train_repair_scorer.py       -- trains the repair scorer via ranking (cross-entropy) loss
ig_vnd.py                    -- the DEPLOYED destroy -> neural construct -> VND polish ->
                                accept loop (no brute force, no classical solver at
                                decision time)
compare.py                   -- runs GA/SA/NSGA-II/Neural IG+VND live, reports
                                summary table + Wilcoxon/Mann-Whitney significance tests
config_repair_scorer.yaml        -- training hyperparameters
```

## Running it

```bash
pip install -r requirements.txt

# 1. Generate training labels (brute-force greedy destroy/repair, logged)
python ig/generate_labels.py --dataset-pattern "data/datasets/pmo81.69_instance*.json" \
    --n-destroy-rounds 200 --out data/generated/labels.json

# 2. Train the repair scorer (ranking loss)
python train_repair_scorer.py --config config_repair_scorer.yaml

# 3. Run the deployed Neural IG+VND on one instance
python ig_vnd.py --dataset data/datasets/pmo81.69_instance0.json \
    --checkpoint results/repair_scorer.pt

# 4. Compare against GA/SA/NSGA-II
python compare.py --pmo 81.69 --instance 0 --n-seeds 5

# 5. Or run the full train -> evaluate -> held-out-generalization pipeline in one go
python ig/evaluate_generalization.py \
    --train-pattern "data/datasets/pmo81.69_instance*.json" \
    --held-out-pattern "data/datasets/pmo75.00_instance*.json"
```

## What's been verified, and how

Everything below was ACTUALLY EXECUTED (not just syntax-checked) in a
sandbox with a working torch install. Three real bugs were found and
fixed in the process -- listed here because they're the kind of thing
that's easy to silently regress again:

1. **The scalarized objective had regressed to raw/unnormalized**
   (`baseline/fitness.py` was missing `scoring.py`'s normalization
   entirely -- `scalarized = 0.5*makespan + 0.5*fec` in RAW units,
   where FEC is naturally ~10x makespan's scale, silently dominating
   the nominal 0.5/0.5 weighting). This matters more here than in a
   typical scalarization bug, because `generate_labels.py`'s logged repair
   decisions become the repair scorer's TRAINING LABELS -- an unnormalized
   objective doesn't just misreport a metric, it silently trains the
   model on the wrong priorities. Fixed by restoring `scoring.py` and
   wiring it into `evaluate_sequence`. Re-verified: this fix did NOT
   close the gap to GA (see Honest Results) -- ruled out as
   the cause of that, but was a real, necessary correctness fix
   regardless.
2. **`ig/evaluate_generalization.py` crashed on its final save step**
   (`TypeError: Object of type int64 is not JSON serializable` --
   `evaluate_sequence`'s `"sequence": list(sequence)` didn't cast
   numpy int64 elements to plain Python int). Fixed at the source in
   `baseline/fitness.py` so every caller benefits, not just this one
   script.
3. `requirements.txt` was missing `ortools`, needed by
   `graph/cp_sat_checker.py`.

**Executed and passing:**
- `graph/recursion.py` -- validated against Sridhar & Rajendran
  (1996)'s own worked example, matching the full cell-by-cell
  completion matrix.
- `graph/cp_sat_checker.py` -- an independent constraint-programming
  model, built from scratch with OR-Tools, agrees EXACTLY (cell-by-
  cell) with `recursion.py` on both the paper's worked example and a
  real 43x16 instance.
- `ig/generate_labels.py`'s destroy/repair_greedy, `baseline/classical.py`
  (GA/SA/NSGA-II) -- all re-verified against the
  corrected normalized objective.
- `model/repair_scorer.py` -- shapes, masking, gradient flow, and
  order-sensitivity all confirmed correct.
- `train_repair_scorer.py` -- executed end-to-end on real, regenerated
  labels (166,000 triples across 5 instances); proper group-level
  train/val split, no data leakage found. Cross-entropy over the
  scored positions is a legitimately strong choice for the hit-rate
  metric -- confirmed by inspecting the loss/split logic directly,
  not just trusting the printed numbers.
- `ig_vnd.py` -- executed end-to-end (smoke test: 30 iterations,
  `pmo81.69_instance0`, produces a valid result); confirmed independent
  of GA/SA/NSGA-II at decision time (random start, scorer-only
  construction, VND polish scored only via `evaluate_sequence`,
  `evaluate_sequence` used again only for the cheap accept/reject
  check). Full multi-seed `compare.py`/`evaluate_generalization.py`
  runs against GA/SA/NSGA-II under this architecture have not been run
  yet -- see Honest Results below, which predate IG+VND.
- `compare.py`, `eval/visualize.py` -- both executed end-to-end under
  the prior (pre-VND) architecture, produced correct
  output; not yet re-run under IG+VND.
- `ig/evaluate_generalization.py` -- executed end-to-end (after the
  JSON fix above) under the prior architecture, full train/held-out
  split, produced `results/generalization_evaluation.json`; not yet
  re-run under IG+VND.

## Honest results (verified against THIS codebase, not carried over from elsewhere)

**These results are from the prior architecture (pre-VND) and have not yet been re-measured under IG+VND.** They're
kept here because the open question they raised is exactly what IG+VND
was added to address (see the last bullet, and the Architecture
history note above) -- treat everything below as the baseline this
change is trying to improve on, not as the current state.

Full pipeline actually executed end-to-end: labels regenerated, model
retrained, `compare.py` and `ig/evaluate_generalization.py` both run
for real (not just syntax-checked).

- **The pre-VND system does not currently beat GA**, on training instances OR
  held-out instances -- and importantly, by roughly the SAME margin in
  both cases (train: +5.5% to +19.0% worse than GA, mean ~+11.4%;
  held-out: +7.6% to +17.2% worse, mean ~+11.9%). This means the gap
  is **not specifically a generalization failure** -- the model
  doesn't transfer worse to unseen instances than it performs on ones
  it trained on. It simply isn't beating GA yet, full stop, on
  anything tested so far.
- **Training shows a real overfitting signal, not undertraining**:
  val_hit_rate peaks around epoch 20 (~0.57) and drifts down through
  epoch 49 (~0.54-0.57, noisy) while train_hit_rate keeps climbing
  (0.61->0.64). Training longer is not expected to help based on this
  curve; the fix, if there is one, is more likely in training-data
  diversity or repair strategy, not epoch count.
- **What was ruled out**: an earlier version of this codebase had an
  unnormalized scalarized objective (missing `scoring.py`), which was
  found and fixed. Re-running the full pipeline after the fix produced
  the SAME qualitative result (the system still loses to GA by a
  similar margin) -- so the objective normalization was a real,
  necessary correctness fix, but it is NOT what's holding back
  the system's competitiveness against GA. That cause remains open.
- **Speed**: the pre-VND system is consistently ~2s vs the brute-force
  destroy/repair baseline's ~9-10s and
  GA's ~2s -- comparable speed to GA, much faster than the brute-force
  baseline.
  Given it doesn't yet beat GA on quality, GA remains the stronger
  choice on every axis tested so far except training-time amortization
  (the system's training cost is paid once; GA is refit from scratch
  every run, though GA's own per-run cost is already only ~2s, so
  that amortization argument is weak at this instance size).
- **What's honestly not resolved**: why the self-attention + cross-
  entropy model (55-64% single-instance hit-rate, higher than earlier
  flat-feature attempts) performs WORSE in the full deployed destroy-repair loop
  than a simpler flat-feature model tested earlier in this project's
  history (which did beat GA on its one training instance). A higher
  per-step hit-rate metric evidently doesn't guarantee better
  cumulative loop performance -- this discrepancy is a genuine open
  question, not yet explained.

## Design notes worth knowing before extending this

- **GA/SA/NSGA-II are comparison baselines only.** `ig_vnd.py`
  never imports or calls them. Confirmed by testing (under the prior,
  pre-VND architecture): starting the destroy-repair loop from a
  random permutation instead of GA's output reaches equivalent quality
  (~2% gap), i.e. the system doesn't actually need a classical head
  start.
- **Brute-force destroy/repair is used for label generation only,
  once, offline**, living in `ig/generate_labels.py`. `ig_vnd.py`
  never imports or calls it.
- **CP-SAT never appears in the deployed pipeline** -- it's an offline
  ground-truth checker only (`graph/cp_sat_checker.py`), run manually,
  not part of `ig_vnd.py` or `train_repair_scorer.py`.
- **Construction is greedy, one job at a time** (score every position
  for the first removed job, take the best, move to the next removed
  job against the now-updated partial sequence). Joint construction
  (scoring all removed jobs' placements together) is a possible future
  refinement, not the current design -- VND polish is the current
  answer to construction's greedy mistakes instead.
- **VND polish is deterministic, no random shake.** Three neighborhoods
  (adjacent swap, single-job relocation, block swap), tried in order,
  restarting at the first on any improvement, bounded by
  `vnd_max_rounds`. A shake-based full VNS variant is a possible
  extension if VND alone doesn't close the gap to GA -- not needed to
  test the core hypothesis.
