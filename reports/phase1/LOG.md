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
