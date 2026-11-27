# Phase 1 run log

Running journal: what ran, when, how long, what broke. Newest last.

## 2026-11-27

- Orientation: read reports/phase0/REPORT.md, docs/PLAN.md,
  docs/decisions.md, docs/environment.md, reports/phase0/LOG.md.
  Checked the trace-bank manifest against disk: only the 15-trace
  Qwen3-1.7B pilot exists -- no Qwen3-8B/secondary-model data at all.
  Verified all four target models' live architecture against
  config.json (matches the brief's expected values exactly). See
  docs/PLAN_phase1.md §0 for the full writeup.
- Created branch `phase1` from tag `phase0-complete`. Discovered the
  tag predated a Phase 0 bugfix commit (687a244, the .gitignore fix);
  merged it in and moved the tag to the correct commit (one-time git
  bookkeeping correction, not a Phase 1 finding).
- Wrote docs/PLAN_phase1.md with all 9 predictions (P1.1-P1.9) copied
  verbatim from the brief, committed before any experiment ran.
- Built and tested the three required shared-infra pieces (§4):
  - Oracle masking engine (`analysis/phase1/oracle_mask.py`). Caught two
    real bugs via testing against a real model rather than only
    synthetic tensors: an output-axis convention mismatch vs.
    `sdpa_attention_forward`'s actual contract (would have silently
    broken every real forward pass), and wrong head-grouping arithmetic
    for per-KV-head ranking. All required §4.1 tests pass, including a
    measured noise floor (0% divergence across 2 identical greedy runs
    on real Qwen3-1.7B, i.e. generation is deterministic on this setup).
  - Online analysis pass (`analysis/phase1/online_pass.py`) + a new
    `tokens_to_mass_extra` (k+_p) primitive in `capture/oracle_stats.py`.
    Verified its output matches Phase 0's capture-then-compute path
    exactly on the same real-model input.
  - Paired seeded Gumbel-max sampler (`analysis/phase1/paired_sampling.py`).
    Caught two real bugs: a Python operator-precedence trap that
    silently produced NaN noise for every draw, and a standard
    nucleus-sampling algorithm step done in the wrong order (disabling
    the top-p filter). Fixed both; added a statistical check (4000
    draws) confirming the sampler reproduces the true softmax
    distribution within tolerance.
- Built test 1.1 (concentration): `analysis/phase1/concentration.py`
  (generate -> online pass -> aggregate) + a resumable CLI job
  (`uv run sparsesel p1 concentration`), with run.json provenance
  (`analysis/phase1/run_meta.py`). Piloted end to end on two short real
  Qwen3-1.7B generations before pointing it at Qwen3-8B.
- Smoke-tested the full job on Qwen3-8B with 1 AIME item,
  `max_new_tokens=128`: ran in 20s end to end (4.4s model load, 11.3s
  generate+analyze), confirming the per-item cost scales to roughly
  4.5 min/item at the real config's `max_new_tokens=3072` -- projecting
  ~90 min for the full 20-item run (5 AIME, 5 GPQA, 6 RULER, 4
  phase-switch), well inside the ~2.5h budgeted for this step in
  docs/PLAN_phase1.md §2.
- Launched the real job in the background
  (`data/phase1_runs/concentration/`, log at
  `data/phase1_runs/concentration_job.log`) and armed a monitor on its
  log for progress/error signals. Continuing with the next tests while
  it runs.

**Scope note** (see docs/PLAN_phase1.md §0.3 and the comment at the top
of `configs/phase1/concentration.yaml`): `max_new_tokens=3072` for this
run is well below the brief's full 32K-context vision, a deliberate cut
given the ~80 GiB disk / single-GPU / session-time constraints. This is
a first pass at test 1.1, not the final word on it.

- **Test 1.1 job finished**: 20 traces (5 AIME, 5 GPQA, 6 RULER, 4
  phase-switch), 9,213,696 rows, real wall time 4480.7s (~75 min) --
  close to the ~90 min projected from the smoke test, within the
  ~2.5h budgeted for 1.1+1.3+1.6 combined in docs/PLAN_phase1.md §2.
  Results against P1.1 (docs/PLAN_phase1.md §1):
  - "within-head variation (p90/p10 of k+_0.99) > 4 for >= half the
    heads": **85.4%** of heads clear this (`frac_heads_with_ratio_gt_4`
    in `reports/phase1/tables/concentration.json`) -- clears the bar
    comfortably.
  - "median k+_0.99 <= 2048 for >= 80% of heads, at 32K tokens
    context": **99.7%** of heads clear <= 2048 in this data, but this
    is not a real test of the prediction -- the longest trace here is
    ~6300 tokens (RULER/phase-switch target), so k+_0.99 is bounded
    well under 2048 almost by construction regardless of how attention
    actually behaves at 32K. Flagged as untested at the intended scale,
    not confirmed.
  - By-dataset medians of k+_0.99: AIME 208, GPQA 228, phase-switch
    422, RULER 504 (`by_dataset` in the same table) -- RULER's longer,
    needle-in-haystack-style contexts need more tokens to reach 99%
    mass than the two reasoning datasets, a sensible fingerprint.
  - 120/1152 (layer,head) pairs are "dense" (median k+_0.99 > 20% of
    sequence length) by the by-now-familiar §5.1.1 definition, mostly
    layer 0-1 heads -- consistent with earlier-layer heads needing
    broader context, as in the Phase 0 pilot's smaller-scale finding.

- **Test 1.3 (local vs. retrieval) run on this data**: built
  `aggregate_local_vs_retrieval` + `run_local_vs_retrieval_job` +
  `uv run sparsesel p1 local-vs-retrieval`, deriving everything from
  test 1.1's already-stored raw parquet -- no new generation, no new
  forward pass (`reports/phase1/tables/local_vs_retrieval.json`).
  Against P1.3:
  - "local-only fraction >= 40% at W=512/0.99": **18.1%** -- a clear
    miss, well under half the predicted floor.
  - "retrieval heads a small minority (<15%), concentrated outside the
    first few layers": the brief gives no cutoff for what counts as a
    "retrieval head," so this module picked its own (mean non-local
    mass at W=512 > 0.1), flagged in the output as such. At that
    cutoff, 74% of heads qualify -- but the real finding is that the
    cutoff choice barely matters: retrieval-score deciles are smooth
    and continuous (10th pct 0.042, median 0.178, 90th pct 0.331, no
    gap anywhere), so there is no natural retrieval-vs-local split in
    this data at all, which the brief's binary "small minority" framing
    assumes exists. Of the heads that do clear the 0.1 cutoff, 87.7%
    are outside the first 4 layers -- that part of the qualitative
    claim holds even though the "minority" framing doesn't.
  - "more than half of non-local mass goes to generated tokens after
    ~8K decode steps": decode position in this corpus never reaches
    8K (max 3064, since `max_new_tokens=3072`), so the literal claim is
    untestable here. The *direction* shows up much earlier than
    predicted, though: gen_frac is already 56.6% by the [512,1024)
    decode bin and keeps climbing (58.2% at [1024,2048), 59.8% at
    [2048,4096)) -- consistent with the shape of the prediction, not
    with its specific decode-position claim.

- **Test 1.6 (drift anatomy) job built and launched**: real drift
  stats need raw per-step query vectors, which the online pass (test
  1.1/1.3's data source) never stores -- it only keeps scalar
  reductions, by design, to avoid the storage cost of full tensors
  across all layers at 8B scale. Built `drift_pass.py` (`DriftPass`, an
  `AttentionInterface` hook structured like `OnlinePass`) that instead
  runs `drift.py`'s primitives (normalized/Mahalanobis shift,
  `principal_angles`, `drift_rank`, `score_variance_share`,
  `topk_overlap_with_mean_substitution`) directly on the real per-layer
  query tensor already in memory during a teacher-forced forward, for
  3 selected layers (0, 18, 35 of 36 -- first/mid/last, matching Phase
  0's convention), and persists only the resulting scalars. Uses
  fine-grained 64-token non-overlapping decode windows rather than the
  shared 4-bin position buckets used elsewhere: with only ~4 coarse
  bins the PCA trajectory would be rank <= 4 and its top-4 components
  would trivially explain 100% of their own variance, making P1.6's
  "top-4 explain >= 70%" claim untestable by construction.
  `drift_job.py` is a resumable job driver mirroring `concentration.py`.
  Smoke-tested end to end on real Qwen3-1.7B (passed; the smoke run's
  own top4=100% result is the same short-trajectory artifact just
  described, expected at that tiny scale, not a bug). Launched the
  real job on Qwen3-8B against the same 20-item config as test 1.1, in
  the background (`data/phase1_runs/drift/`, log at
  `data/phase1_runs/drift_job.log`) -- its own forward pass is
  required regardless, since the already-finished concentration job
  never persisted token ids, so there is no way to recover real query
  trajectories for 1.1's exact traces without regenerating.
