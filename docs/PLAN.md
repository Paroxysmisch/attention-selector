# Phase 0 plan

Living document; updated as work proceeds. See `docs/decisions.md` for
why any step deviates from the original brief, and
`reports/phase0/LOG.md` for the run-by-run journal.

## Constraints discovered before writing any model code

- Disk: ~125 GB free on `/local/scratch` (not ~250 GB assumed by the
  brief) → trace bank capped at ~60 GB. See decisions.md.
- Home directory full → all caches redirected to scratch.
- GPU: 1x GH200 (H100-class, 95 GiB HBM reported by torch), aarch64 Grace
  CPU, 573 GiB CPU RAM. Confirmed via `sparsesel env` + GPU smoke test
  (bf16 matmul + SDPA), both passing.
- torch 2.10.0+cu128 is the oldest aarch64+CUDA wheel on the official
  index; pinned.

## Ordered work items

1. **Scaffold** (done) — uv project, CLI, env report, GPU smoke test,
   lint/type/test passing, committed.
2. **vLLM time-box (≤1h)** — attempt pip install / NGC container; fall
   back to HF `transformers` batched generation on failure, record
   decision.
3. **Models + attention-capture backend** — load Qwen3-1.7B/8B,
   R1-Distill-Llama-8B, Llama-3.1-8B-Instruct (gated, pending token);
   custom `AttentionInterface` capturing post-RoPE q/k, v, residual
   stream, positions, GQA mapping, for selected layers. Correctness
   tests: recomputed attention vs model's own output; teacher-forced
   logprob match; oracle-statistics unit tests vs brute force.
4. **Datasets** — AIME 24/25, MATH-500 (lvl5, n=50), GPQA-Diamond
   (gated), RULER hard subsets @32K/64K, LongBench zh/code subsets,
   phase-switch synthetic (new, ~20), multi-turn synthetic (~20). Record
   exact dataset revisions.
5. **Trace generation** — pilot first (Qwen3-1.7B: 5 AIME + 5 RULER + 2
   phase-switch) end-to-end through capture + harness; commit before
   scaling. Then the scoped full run (see storage cap).
6. **Teacher-forced capture → trace bank** — oracle statistics at sampled
   query positions; full tensors for ~6-8 sampled layers; zarr +
   Parquet manifest. Run `sparsesel store estimate` before any full job.
7. **Baseline harness** — `Selector` interface; offline replay engine;
   metrics (mass recall, top-k recall, denominator/output relative
   error, metadata bytes/token, compute time). Native selectors: oracle
   top-k/top-p, sink+local, random, Quest. `sparse-attention-hub`
   integration for HashAttention/vAttention/MagicPIG/Double Sparsity.
   Survey table for ParisKV/LessIsMore/DELTA/SeerAttention-R/
   TokenButler/BinaryPC. One online sanity check (oracle top-k @2%,
   simulated sparsity, 5 AIME problems, Qwen3-1.7B).
8. **Profiling (GH200)** — bandwidth microbenchmarks; decode-step
   breakdown for Qwen3-8B; dense vs sparse decode attention; selector
   primitives (Hamming scan, exact q·K, topk). CUDA events, warm-up,
   ≥20 reps, median+IQR.
9. **First-look analyses** — trace-bank summary, capture-consistency
   distribution, concentration, locality, selectors-vs-position,
   phase-switch window, drift teaser. One command regenerates all
   figures/tables (`sparsesel report build`).
10. **REPORT.md** — written from the generated tables/figures only.

## Explicit non-goals for Phase 0

No training of models or selectors. No testing of H1-H5 (infrastructure
only; the first-look analyses are validation, not hypothesis tests).
