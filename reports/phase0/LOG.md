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
