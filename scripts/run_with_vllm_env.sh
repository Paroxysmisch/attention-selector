#!/usr/bin/env bash
# Wrapper that sets the env vars needed for vLLM's flashinfer JIT to find
# the real CUDA toolkit (not a stale conda nvcc on PATH), then execs the
# vLLM venv's python with the given args. See docs/decisions.md.
#
# Usage: scripts/run_with_vllm_env.sh <script.py> [args...]
set -euo pipefail

VLLM_VENV_DIR="${VLLM_VENV_DIR:-/local/scratch/ys562/vllm_venv}"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="/usr/local/cuda-12.8/bin:$PATH"
export LIBRARY_PATH="/usr/local/cuda-12.8/targets/sbsa-linux/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="/usr/local/cuda-12.8/targets/sbsa-linux/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="${HF_HOME:-/local/scratch/ys562/.cache/huggingface}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/local/scratch/ys562/.cache/vllm}"
# Triton's JIT cache defaults to ~/.triton/cache; home is a 100GB quota
# that's already at 100% (see docs/decisions.md), so redirect it too --
# otherwise vLLM's engine startup fails with ENOSPC on first compile.
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/local/scratch/ys562/.cache/triton}"

exec "$VLLM_VENV_DIR/.venv/bin/python" "$@"
