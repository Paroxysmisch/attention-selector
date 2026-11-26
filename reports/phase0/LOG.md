# Phase 0 run log

Running journal: what ran, when, how long, what broke. Newest last.

## 2026-11-26

- 14:12 — Checked hardware: aarch64 Grace+GH200, 95 GiB HBM (torch-reported),
  573 GiB CPU RAM, driver CUDA UMD 13.3, system nvcc 12.6. `/local/scratch`
  had 131 GiB free; `/auto/homes/ys562` (home) was at 100% (0 free).
- 14:14 — `git init`, created `phase0` branch off an empty `main`.
- 14:15 — `uv init --package`; redirected uv/HF/pyright caches to scratch
  (home was full — see decisions.md). Installed Python 3.12.12 via uv.
- 14:18 — `uv add` resolved full dependency set incl. `torch==2.10.0+cu128`
  (only aarch64+CUDA wheel available on the index — see decisions.md).
  Disk after sync: 126 GiB free (venv + downloads cost ~5-6 GiB — lighter
  than feared, likely due to wheel cache dedup; will re-check after model
  weight downloads).
- 14:19 — `uv run sparsesel env` → `docs/environment.md` generated
  successfully. `uv run sparsesel smoke-test`: bf16 4096x4096 matmul
  45.46 ms, SDPA call shape (1,8,128,64) bf16 — **PASSED**.
- 14:21 — `ruff check`, `ruff format --check`, `pytest -q` (2 tests, storage
  estimator unit tests), `pyright` (0 errors) all pass after fixing one
  line-length and one duplicate-CLI-command issue.
- 14:22 — Committed scaffold (`feat: scaffold uv project...`) on `phase0`.
- Next: vLLM 1-hour time-box, then models/capture backend.
- 14:21-14:26 — vLLM time-box: `pip install vllm` in an isolated venv
  succeeded quickly (cached wheels); first generation attempt failed
  (flashinfer JIT couldn't find `libcudart` because `PATH` picked up a
  stale conda `nvcc`). Fixed by exporting `CUDA_HOME=/usr/local/cuda-12.8`
  + matching `LIBRARY_PATH`/`LD_LIBRARY_PATH`/`PATH`. Re-ran: Qwen3-1.7B
  loaded, compiled, captured CUDA graphs, and generated correct text in
  ~85s end-to-end (one-time warmup). **Decision: vLLM works**, kept in its
  own venv (`scripts/setup_vllm_venv.sh`, `scripts/run_with_vllm_env.sh`)
  since it requires a torch version incompatible with the main project's.
  Total time spent: ~20 min, within the 1h budget. See decisions.md.
- 14:30-14:45 — Implemented attention-capture backend
  (`src/sparsesel/capture/attention_capture.py`): custom attention fn
  registered via `transformers.AttentionInterface`, capturing post-q/k-norm
  post-RoPE q/k, raw v, and the model's own attn_output for selected
  layers; forward pre-hooks on decoder layers capture the residual-stream
  input + position_ids/cache_position (visible to hooks since RoPE happens
  inside the attention submodule, not at the decoder-layer boundary).
  Verified against real Qwen3-1.7B (GPU): recomputed fp32-softmax attention
  matches the model's own SDPA output for >99% of entries within
  atol=1e-2+rtol=0.05 (bf16-level agreement) at layers {0, 13, 27}; and
  teacher-forced logprobs of generated tokens match greedy-generation
  logprobs within 0.05 nats for all 10 tested tokens. Both required
  correctness tests (§4.2) pass. Fixed pyright/ruff issues (transformers
  stub typing quirks around `from_pretrained`/`.to`; `dtype=` kwarg does
  not exist in transformers 4.55.4, must be `torch_dtype=`).

## 2026-11-26 (continued)

- 14:28 — Oracle attention statistics (`capture/oracle_stats.py`)
  implemented and unit-tested against an explicit-loop brute-force
  reference (8 tests, causal masking + GQA covered). Committed.
- 14:32 — Selector interface + native selectors (oracle top-k/top-p,
  sink+local, random, Quest) implemented and unit-tested (8 tests,
  including Quest's page min/max bounds vs. brute force). Committed.
- 14:36 — Offline replay engine + metrics implemented and tested
  (3 tests: oracle top-k exact at full budget, beats random at a tight
  budget, top-k recall = 1 when reference k = budget). Committed.
- 14:38 — GH200 profiling suite written (bandwidth, decode attention,
  selector primitives, decode-step breakdown). Ran the fast suites
  (bandwidth/decode-attention/selector-primitives) immediately: HBM read
  peaked at 3.27 TB/s; pinned vs. pageable H2D copy were statistically
  identical (~346 GB/s both, unlike typical PCIe systems -- GH200's
  NVLink-C2C hardware address translation). Committed results.
- 14:40-14:42 — Ran the Qwen3-8B decode-step breakdown (downloads the
  model, ~16 GB): 9/20 context x batch configs fit in GPU memory, 11
  OOM'd; step time was ~37ms almost flat from 8K-128K context at
  batch=1 (launch-overhead bound, not memory-bound, at this scale).
  Committed.
- 14:45 — Native RULER task generators implemented and tested against
  the real Qwen3-1.7B tokenizer (token-length targeting within 5%,
  answer retrievability, all 6 registered generators). Committed.
- 14:50 — Phase-switch and multi-turn synthetic datasets implemented
  and tested. Committed.
- 14:52 — Dataset registry (`configs/datasets.yaml`) + loaders for
  AIME/MATH-500/GPQA/LongBench; verified AIME24 (30 items) and MATH-500
  (500 items, 134 at level 5) actually load with the expected fields.
  Committed.
- 14:53 — Trace-bank storage format (safetensors + Parquet manifest)
  implemented and tested (write/reload roundtrip, manifest dedup,
  resumability). Committed.
- 14:55-15:00 — Pilot script written and run: Qwen3-1.7B, 5 AIME + 5
  RULER + 2 phase-switch items, end to end through generation, capture,
  and the trace bank (12 traces). AIME 0/5 correct (expected --
  `max_new_tokens=512` is far short of what AIME needs), RULER 3/5,
  phase-switch 1/2. Committed trace bank + first-look analyses
  (concentration by layer, locality vs. position, selectors vs.
  position with bootstrap CIs, drift teaser) -- all figures/tables
  regenerate via `sparsesel report build`.
- 15:01 — Surveyed external sparse-attention methods for §4.6: located
  `sparse-attention-hub` after an org move + rename (confirmed via
  GitHub API redirect chain), plus ParisKV, LessIsMore, DELTA,
  SeerAttention-R, TokenButler, BinaryPC repos/commits/licenses. Cloned
  the hub repo to check HashAttention adapter feasibility (needs `ray`
  + gated Llama-3.1-8B weights, neither available this session) --
  no adapter written, recorded as a Phase 1 task.
- 15:02 — Storage estimate run for the full (scoped) Qwen3-8B trace
  bank: the brief's own first fallback (6 sampled layers, full item
  counts) estimated 157.5 GiB, 3.3x over the ~60 GB cap. Cut to 4
  layers + reduced RULER (10@32K/8@64K) + reduced phase-switch (8) ->
  48.0 GiB. Committed.
- 15:03-15:08 — Online sanity check (oracle top-k @2% via simulated
  sparsity vs. dense, 5 AIME, Qwen3-1.7B): first attempt failed
  (`RuntimeError: invalid dtype for bias` -- the float32 mask needed
  casting to the query's bf16 dtype before combining with SDPA's
  attn_mask). Fixed and reran successfully: both paths completed, same
  output length (hit the 512-token cap), 0% accuracy both (uninformative
  at this budget), sparse path slower than dense as expected (simulated
  sparsity still computes dense scores to build the mask). Committed.
- 15:10 — Installed pre-commit git hook (redirected `PRE_COMMIT_HOME` to
  scratch -- home was at 0 bytes free again from an HF download that
  forgot to set `HF_HOME`, cleaned up twice this session, see
  decisions.md). Wrote README.md and this final report. 36/36 tests,
  lint/format/typecheck all clean at every commit point.

**Not run this session** (see REPORT.md §9/§10 for the full list):
full Qwen3-8B trace bank; Llama-3.1-8B-Instruct and GPQA-Diamond
(gated, no `HF_TOKEN`); any external-method adapter (HashAttention,
vAttention, MagicPIG, Double Sparsity, or the other six surveyed
methods); bandwidth-benchmark method (b) (GPU kernel reading host
memory directly); phase-switch token-position boundary analysis.
