# Phase 1 plan — oracle-only attention characterisation

Created 2026-11-27, branched from tag `phase0-complete`. Living document;
see `docs/decisions.md` for deviations and `reports/phase1/LOG.md` for the
run-by-run journal.

## 0. Orientation findings (before any new code)

- **Hardware/disk** (re-checked 2026-11-27, see `docs/environment.md` for
  the Phase 0 snapshot): single GH200, 95 GiB HBM, GPU currently idle
  (0 MiB used). `/local/scratch` has **~80 GiB free** now (down from the
  131 GiB at the start of Phase 0 — Phase 0 traces, model caches, and the
  Llama-3.1-8B-Instruct weight download consumed the rest). This is
  *less* than the 48 GiB the Phase 0 `configs/capture.yaml` plan assumed
  was available for a full Qwen3-8B trace bank — that plan is **not**
  safe to run as-is alongside everything else Phase 1 needs. See §0.3.
- **Phase 0 deviations carried forward** (full detail in
  `reports/phase0/REPORT.md` §9 and `docs/decisions.md`):
  - The full Qwen3-8B trace bank was **never generated** — Phase 0 only
    produced a 15-trace Qwen3-1.7B pilot (5 AIME, 3 GPQA, 5 RULER, 2
    phase-switch). This is confirmed below (§0.1), not assumed.
  - `HF_TOKEN` gated access to GPQA-Diamond and Llama-3.1-8B-Instruct was
    granted only partway through Phase 0; both are now usable.
  - `AttentionCapture` correctness was validated on Qwen3-1.7B and
    (separately, one-off) Llama-3.1-8B-Instruct, but never on Qwen3-8B or
    R1-Distill-Llama-8B. Re-verify before trusting its output on those.
  - vLLM works but lives in an isolated venv (incompatible torch pin).
  - External-method adapters (HashAttention etc.) were surveyed but not
    integrated — irrelevant to Phase 1 (oracle-only, no learned
    selectors), but Phase 2 will need them.
  - RULER is a native reimplementation (tokenizer-parameterized filler),
    not NVIDIA's official scripts — differences documented in
    `docs/decisions.md`.
  - `.gitignore` had a bug (unanchored `data/` rule shadowing
    `src/sparsesel/data/`) that silently dropped 6 source files from git
    and from ruff's lint scope all session; fixed, see `docs/decisions.md`.

### 0.1 Trace-bank manifest vs. disk (verified, not assumed)

```
$ uv run python -c "import pandas as pd; print(pd.read_parquet('data/traces/manifest.parquet')[['model','dataset','trace_id']])"
```

15 rows, **all `model == "Qwen/Qwen3-1.7B"`**: 5 `aime_pilot`, 3
`gpqa_pilot`, 5 `ruler_pilot`, 2 `phase_switch_pilot`. Disk layout
(`data/traces/<model>/<dataset>/<trace_id>/{tensors.safetensors,meta.json}`)
matches the manifest exactly — only one model directory
(`data/traces/Qwen/Qwen3-1.7B`) exists on disk. **There is no Qwen3-8B,
R1-Distill-Llama-8B, or Llama-3.1-8B-Instruct trace data of any kind.**

Per-trace tensor contents (from `generate/pilot.py`, layers
`{0, num_layers//2, num_layers-1}` = `{0, 13, 27}` for Qwen3-1.7B):
`k_layer{i}`, `v_layer{i}` for all KV positions; `q_layer{i}`,
`residual_layer{i}` only at sampled query positions (every 8th decode
position + every 64th prompt position). Oracle summary stats
(`entropy`, `log_sum_exp`, `sink_mass`, `prompt_mass`, `gen_mass`,
`tokens_to_{0.5,0.9,0.95,0.99}`, `local_mass_w{128,512,1024}`) are
precomputed per (layer, head, position) in
`data/traces/pilot_oracle_stats.parquet` — this is reusable directly for
pilot runs of 1.1 and parts of 1.3.

**Implication for Phase 1 design.** Every primary-model (Qwen3-8B) and
secondary-model result in this phase comes from **freshly generated and
freshly analyzed** data, not from a pre-existing trace bank. Given the
~80 GiB disk budget, Phase 1 does **not** attempt the Phase 0 full-tensor
storage format at model scale (storing k/v/q for even 4 layers across
30+ long RULER/AIME traces at 8B-model width was already costed at
~48 GiB by Phase 0's own estimator, which leaves no slack for anything
else this phase needs). Instead:

- The **online analysis pass** (§3.3 below) is the default path for
  every offline-labelled test (1.1, 1.3, 1.4, 1.5, 1.6, 1.8) on Qwen3-8B
  and the secondary models: generate once (text + a small metadata
  JSON, O(10s of KB)/trace), then re-run a teacher-forced forward pass
  per trace computing the needed statistics on the fly and writing only
  aggregated rows (O(1-10 MB)/trace) to Parquet. No raw q/k/v tensors are
  kept at this scale.
- The existing Qwen3-1.7B pilot trace bank (with its stored tensors) is
  used to **pilot and unit-test** every new analysis module cheaply
  before it touches an 8B model, per the brief's "pilot every test"
  instruction.
- A **small** number of raw-tensor traces (single digits) may still be
  captured at full width for engine-correctness spot checks (e.g.
  confirming the online pass's numbers match Phase 0's stored-tensor
  numbers on the same trace) — budgeted explicitly where used, not as a
  default.

### 0.2 Model architectures (verified against live `config.json`, not assumed)

| model | layers | q heads | kv heads | head_dim | hidden_size |
|---|---|---|---|---|---|
| Qwen3-8B | **36** | 32 | 8 | 128 | 4096 |
| Qwen3-1.7B | 28 | 16 | 8 | 128 | 2048 |
| DeepSeek-R1-Distill-Llama-8B | 32 | 32 | 8 | 128 (`None` in config; `hidden_size/num_heads`) | 4096 |
| Llama-3.1-8B-Instruct | 32 | 32 | 8 | 128 (`None` in config; `hidden_size/num_heads`) | 4096 |

Matches the brief's expected values exactly (Qwen3-8B: 36/32/8/128;
both Llama-architecture 8B models: 32/32/8/128). GQA group size is 4 for
every model (32/8 or equivalently the Qwen3-1.7B 16/8 = 2).

### 0.3 Storage/compute re-budget given the ~80 GiB constraint

Phase 0's `configs/capture.yaml` (48 GiB estimate) is **not reused**.
Phase 1's own storage footprint, tracked live via `sparsesel store
estimate` equivalents per experiment (see §2 per-test estimates), targets
staying under **20 GiB** total new disk usage, leaving headroom for model
weight caches (Qwen3-8B ~16 GiB bf16, R1-Distill-Llama-8B ~16 GiB,
already-cached Llama-3.1-8B-Instruct ~16 GiB — all three together would
not fit alongside the trace estimate below; see §2 for which model
loads when). Generated **text** (prompts + completions + per-step
metadata) is cheap — tens of MB per dataset — and is what most new
generation produces; aggregated statistics Parquet files are the next
cheapest; raw tensors are avoided except where explicitly budgeted.

## 1. Pre-registered predictions (copied verbatim from the brief)

These are committed in this file **before** the corresponding experiment
runs, per the brief's git-history requirement. Any prediction I add of my
own beyond the brief's is marked "(own)".

**P1.1** (concentration): at 32K tokens of context, median k⁺₀.₉₉ ≤ 2,048
for at least 80% of heads; within-head variation (90th/10th percentile)
> 4 for at least half the heads.

**P1.2** (oracle sufficiency):
- 1.2a: per-step KL falls steeply between B = 512 and B = 2048, and
  top-p at 0.99 matches top-k at a lower average budget.
- 1.2b: B = 2048 is non-inferior on AIME and B = 1024 is borderline.
  Below B*, outputs get longer.

**P1.3** (local vs. retrieval): at least 40% of (step, head) pairs are
local-only at 0.99. Retrieval heads are a small minority (<15%),
concentrated outside the first few layers. In reasoning traces, more
than half of non-local mass goes to generated tokens after the first
~8K decode steps.

**P1.4** (temporal stability): R(Δ) ≥ 0.9 for Δ ≤ 16 in most layers,
decaying beyond that. Change points concentrate near phase boundaries
and reflection tokens.

**P1.5** (cross-layer/head overlap): contiguous blocks of middle layers
have mutual recall ≥ 0.9; the first 2 layers and the last few layers are
poorly covered by other layers' selections.

**P1.6** (drift anatomy): d_t grows with decode position. The top 4
components explain ≥ 70% of the drift trajectory in most heads. The
mean term carries a non-trivial share (≥ 10%) of across-key score
variance late in decoding. Prompt-fitted code bits lose entropy with
position; re-fitted bits don't.

**P1.7** (phase-switch dynamics): non-local and prompt mass spike at
answer start and at turn boundaries. Needle mass concentrates in a few
heads in the middle layers. Events are predictable at least 1 step
ahead (AUROC ≥ 0.8) from cheap signals.

**P1.8** (layer sensitivity, PI's hypothesis): sensitivity peaks in the
middle layers; layers 0-1 are sensitive but already dense in practice;
the last layers are insensitive.

**P1.9** (error compounding): first divergences are over-represented at
high-entropy steps; boosting the budget there recovers part of the gap
at equal average budget.

### Own additions (own)

- **(own, re: §0.1)** Given that every Qwen3-8B/secondary-model result
  this phase comes from freshly generated data rather than Phase 0's
  stored pilot, I predict the Qwen3-1.7B pilot numbers (e.g. the §6.3
  Phase 0 drift teaser: ~10.9x drift, participation ratio ~17) will
  **not** transfer quantitatively to Qwen3-8B (more layers, more heads,
  different training) — Phase 0's numbers are not a substitute for
  re-running on the primary model, only a sanity check that the
  machinery produces sane-looking numbers.
- **(own)** Given the single-GPU constraint, I predict 1.2b's 12-hour
  hard cap will force skipping stage 5 (GPQA-Diamond) in the bisection —
  budgeted explicitly in §2 rather than discovered mid-run.

## 2. Execution order, with compute/storage estimate per test

Per the brief's priority order (§6) and cheapest-first (§5 "Execution
order"), adapted to the verified ~80 GiB disk / single-GPU constraint.
Every "GPU-h" figure is an estimate logged before the run per the
brief's requirement (§6); actual figures go in `reports/phase1/LOG.md`
and are compared against these in the final report.

| step | test(s) | model(s) | mode | est. GPU-h | est. new disk |
|---|---|---|---|---|---|
| 0 | shared infra (§3): oracle masking engine, paired sampler, online pass — built + unit-tested | n/a (unit tests use Qwen3-1.7B) | n/a | 0.3 | <0.1 GiB |
| 1 | 1.1, 1.3, 1.6 pilot | Qwen3-1.7B (existing pilot trace bank) | offline, stored tensors | 0 (reuses existing data) | <0.1 GiB (new stat tables only) |
| 2 | generate Qwen3-8B text corpus for offline tests | Qwen3-8B | free-running (HF, since vLLM lacks capture) | ~1.5 | ~0.2 GiB (text + logprobs only) |
| 3 | 1.1, 1.3, 1.6 full | Qwen3-8B | online analysis pass (teacher-forced, all layers) | ~2.5 | ~2 GiB (stat Parquet) |
| 4 | 1.2a budget sweep | Qwen3-8B | online, single-step sparse (oracle engine) | ~1.8 (within the 12h 1.2 cap) | ~0.5 GiB |
| 5 | 1.4, 1.5 | Qwen3-8B (subset: 10 AIME, 5 phase-switch, 5 multi-turn) | online analysis pass, consecutive positions | ~2 | ~1 GiB |
| 6 | 1.7 | Qwen3-8B + phase-switch/multi-turn | online analysis pass + sklearn probes (CPU) | ~1.5 | ~0.5 GiB |
| 7 | 1.8 | Qwen3-8B (10 reasoning + 5 retrieval traces) | online, per-layer sparsify + 1 backward pass/trace | ~2 | ~0.2 GiB |
| 8 | 1.2b free-running confirmation | Qwen3-8B | vLLM (dense) + HF oracle engine (sparse) | 12 (hard cap, brief's own) | ~1 GiB (text + per-step metadata, no tensors) |
| 9 | 1.9 (incl. intervention) | Qwen3-8B | reuses 1.2a/1.2b artefacts + 1.5h intervention run | ~2.5 | ~0.3 GiB |
| 10 | secondary models: 1.1, 1.3, 1.6, 1.8 subset | R1-Distill-Llama-8B | online analysis pass, reduced trace count | ~1.5 | ~0.5 GiB |
| 11 | secondary models: 1.1, 1.3, 1.6, 1.7 subset | Llama-3.1-8B-Instruct | online analysis pass, reduced trace count | ~1.5 | ~0.5 GiB |
| 12 | report build + handoff artefacts | n/a | n/a | 0 | <0.1 GiB |

Total estimate: **~28.6 GPU-h** ≈ 1.2 GPU-days, under the brief's 1.5
GPU-day target, dominated by the 1.2b 12-hour cap. If step 8's actual
throughput pilot (required before the staged bisection, per the brief)
projects a total over 12h at the planned sample counts, the brief's own
throughput-gating fallback (3 samples/problem below 250 tok/s, 2 samples
+ drop stage 5 below 150 tok/s) applies automatically and is logged, not
silently absorbed.

**Priority order if cuts are needed** (brief's §6, applied verbatim):
1.1, 1.3, 1.6, 1.2a, 1.8, 1.2b, 1.4, 1.7, 1.5, 1.9.

## 3. Shared infrastructure (built before any experiment, per §4 of the brief)

All in `src/sparsesel/analysis/phase1/`, with tests in `tests/`,
reusing Phase 0's `Selector` interface (`src/sparsesel/selectors/`),
`oracle_stats.py` primitives, and trace-bank code rather than
duplicating them.

1. **Oracle masking engine** (`oracle_mask.py`) — `AttentionInterface`-
   registered backend computing exact fp32 scores (chunked over query
   blocks), selecting sink(128)+local(128)+{top-k, top-p, none, dense},
   per-query-head or per-KV-head granularity, per-layer sparse/dense
   configuration with per-step budget callback, three modes (teacher-
   forced all-sparse, teacher-forced single-step, decode/KV-cache).
   Required tests (§4.1 of the brief): B=∞ matches dense within bf16
   tolerance; top-k/top-p match brute force incl. causal+GQA; per-KV-head
   ranking correct; dense-config determinism measured (or quantified as a
   noise floor if GPU nondeterminism prevents exact repro).
2. **Paired seeded sampling** (`paired_sampling.py`) — per-sequence
   `torch.Generator` seeded from `(problem_id, sample_index)`, Gumbel
   noise drawn per step from that generator, batched for throughput.
   Verify Qwen3 thinking-mode sampling settings (temperature 0.6, top-p
   0.95, top-k 20) against the model card before using them.
3. **Online analysis pass** (`online_pass.py`) — teacher-forced forward
   computing per-(layer, head, position) statistics for all layers at
   chosen positions without storing q/k/v tensors; used wherever Phase 0
   only stored a subset of layers/positions (i.e. almost everywhere at
   8B-model scale, per §0.1 above).

CLI: `uv run sparsesel p1 <subcommand> --config configs/phase1/<name>.yaml`,
pydantic-validated configs, every run directory gets a `run.json` (git
SHA, config, versions, hardware, timings). `uv run sparsesel p1 report
build` regenerates every figure/table.

## 4. Statistical practice (per the brief, applied uniformly)

- Cluster bootstrap over traces (resample whole traces), 1000 resamples,
  for every confidence interval.
- Log-scale decode-position bins: `[0,512), [512,1K), [1K,2K), ..., [16K,32K)`.
  Every table/figure reports n_traces and n_positions per bin; bins with
  <5 traces are flagged, not silently dropped, unless stated otherwise.
- Medians + IQR for distributions; effect sizes + CIs for comparisons.
- Every analysis labelled confirmatory (pre-registered, listed in §1) or
  exploratory.
- Noise floor measured wherever free-running generation is compared
  (1.2b engine-equivalence check; 1.9's divergence analysis).

## 5. Definition of done (copied from the brief, tracked here)

- [ ] This plan committed before the matching experiments run.
- [ ] Oracle masking engine, paired sampler, online pass built + tested.
- [ ] Tests 1.1-1.9 completed on Qwen3-8B, or partially with documented
      reasons; secondary models per §2 where available.
- [ ] `uv run sparsesel p1 report build` regenerates every figure/table;
      `reports/phase1/REPORT.md` complete with design decision table and
      handoff artefacts.
- [ ] Lint, type-check, tests pass; regular commits on `phase1`; tag
      `phase1-complete`.
