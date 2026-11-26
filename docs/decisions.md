# Decisions and deviations log

Short, dated entries for every non-obvious choice and fallback. Newest last.

## 2026-11-26 — Disk budget cut from ~250 GB to ~60 GB

`/local/scratch` (the only writable volume with space) has **131 GB free** at
the start of Phase 0, not the ~250 GB the brief assumes. Model weights for
all four target models in bf16 (Qwen3-1.7B ≈3.5GB, Qwen3-8B ≈16GB,
DeepSeek-R1-Distill-Llama-8B ≈16GB, Llama-3.1-8B-Instruct ≈16GB ⇒ ~52GB) plus
the uv/CUDA toolchain (~10-15GB venv) leave roughly 60-70GB for the trace
bank. User confirmed (2026-11-26): keep all four models, scale the trace
bank down to fit a **~60 GB cap**, documented here rather than silently
changed. Concretely this means (final numbers recorded in
`reports/phase0/tables/storage_estimate.json` once generated):
- fewer sampled layers where needed (start at 8, fall back to 6 per the
  brief's own fallback order before cutting item counts);
- RULER item counts and/or context lengths trimmed first, since RULER at
  64K tokens dominates the storage estimate;
- `sparsesel store estimate` is run and checked against the cap *before*
  any full capture job, per the brief's requirement.

## 2026-11-26 — Home directory full; caches redirected to scratch

`/auto/homes/ys562` (networked home, default location for `~/.cache`,
`~/.local/share`, uv's default dirs) is at 100% capacity (0 bytes free).
This broke `uv python install`, `pyright`'s node.js bootstrap, and would
break HF Hub downloads and the default uv cache. Fix: exported
`UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, `UV_TOOL_DIR`, `HF_HOME`,
`PIP_CACHE_DIR`, `XDG_CACHE_HOME` to paths under `/local/scratch/ys562/`,
both in the working shell and appended to `~/.bashrc` so they persist
across sessions/tmux. Anyone reproducing this on a fresh clone must set the
same variables if their home directory is similarly constrained — this is
environment-specific, not project configuration, so it is not encoded in
the repo itself (see `docs/environment.md` for the live values).

## 2026-11-26 — PyTorch version pinned to 2.10.0 (not 2.5.1) for aarch64+CUDA

The brief's example `pyproject.toml` snippet doesn't pin a version. Checked
`download.pytorch.org/whl/cu128/torch/`: aarch64 wheels bundling CUDA
(`+cu128`) only exist starting at **torch 2.10.0**; earlier 2.x releases
only ship aarch64 **CPU-only** `manylinux2014` wheels on that index. Pinned
`torch==2.10.0` accordingly. Verified against the driver: `nvidia-smi`
reports CUDA UMD 13.3 (backward compatible with CUDA 12.8 wheels); the
system `nvcc` toolkit (12.6) is irrelevant here since PyTorch's `+cu128`
wheel bundles its own CUDA runtime.

## 2026-11-26 — HF_TOKEN

Not set at session start, no cached `huggingface-cli` login. User chose to
provide a token mid-session rather than skip gated assets. Status: pending
(see `reports/phase0/LOG.md` for when/whether it was supplied and gated
assets — Llama-3.1-8B-Instruct, GPQA-Diamond — were reached).

## 2026-11-26 — vLLM decision: deferred, time-boxed per brief

Not yet attempted. Per the brief, spend at most ~1 hour; if it fails, fall
back to HF `transformers` batched generation. Will record the actual
attempt and outcome here when §4.4 is reached.
