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

## 2026-11-26 — vLLM: works, via an isolated venv (time-boxed attempt succeeded)

Time-boxed to ~1h per the brief. Result: **vLLM works** on this GH200
(aarch64) machine, but two issues had to be resolved:

1. **Incompatible torch pin.** `pip install vllm` (vllm==0.34.0) resolves
   `torch==2.14.0+cu130`, newer than the project's pinned `torch==2.10.0+cu128`
   (chosen because it was the oldest aarch64+CUDA wheel available — see the
   torch-pin decision above). Installing vllm into the main project venv
   would silently bump torch project-wide. Fix: vLLM lives in a **separate
   venv** (`/local/scratch/ys562/vllm_trial/.venv`), not as a `uv` dependency
   group in `pyproject.toml`. This matches the brief's spirit ("keep heavy
   optional deps in their own group") but goes one step further because the
   two torch versions are mutually exclusive in one environment. Trace
   *generation* (§4.4) can shell out to this venv; teacher-forced *capture*
   (§4.5) always runs through the main project's `transformers`
   (`AttentionInterface`-based) regardless of how a trace was generated, so
   this split has no effect on capture correctness.
2. **flashinfer JIT build failure**: `PATH` picked up a stale
   `miniconda3/bin/nvcc` with no matching `libcudart` on its linker search
   path (`ld: cannot find -lcudart`). Fix: export
   `CUDA_HOME=/usr/local/cuda-12.8`, prepend its `bin` to `PATH`, and add
   `/usr/local/cuda-12.8/targets/sbsa-linux/lib` to `LIBRARY_PATH` and
   `LD_LIBRARY_PATH` before invoking vLLM. (`/usr/local/cuda-12.8` was
   chosen to match the pinned torch `+cu128` build; `/usr/local/cuda-12.9`
   or `-13.x` would also have driver support but risk toolkit/wheel
   mismatches untested here.)

Verified with: `Qwen/Qwen3-1.7B`, `max_model_len=2048`,
`gpu_memory_utilization=0.5`, single-prompt generation — produced correct
, coherent text in ~1.5 minutes wall time (most of it one-time CUDA-graph
capture + flashinfer JIT warmup, which are cached after the first run).
Total time spent on this item: ~20 minutes (within the 1h budget).

See `scripts/run_with_vllm_env.sh` for the env vars needed to reproduce.

## 2026-11-26 — RULER: native reimplementation, not NVIDIA's official scripts

The brief prefers NVIDIA's official RULER data-preparation scripts
(github.com/NVIDIA/RULER) "with the model's tokenizer" over a static HF
dataset, because RULER's needle-in-haystack/variable-tracking/word-extraction
tasks are generated to hit an *exact* token-length target for a given
tokenizer — there is no tokenizer-agnostic universal RULER dataset.
Checked candidate static HF datasets first:
`simonjegou/ruler` only ships pre-built contexts at 4096/8192/16384 tokens
(not the 32K/64K the brief needs); `SaylorTwift/RULER-*` are pre-tokenized
for the Llama-3.1 tokenizer specifically, not reusable across models.

Decision: reimplement RULER's task generators natively in
`src/sparsesel/data/ruler/`, parameterized by a `PreTrainedTokenizerBase`
so each model gets contexts padded with filler text to hit the target
token count exactly, following the published task specs (Hsieh et al.,
"RULER: What's the Real Context Size of Your Long-Context Language
Models?", 2024). Implemented subset: multi-key NIAH (2 and 3 keys),
multi-value NIAH, variable tracking, common/frequent-word extraction, QA.
Differences from the official implementation are the simplified haystack
filler-text source (procedurally generated sentences, not the original
PaulGrahamEssays/wikitext haystack corpus) and the scorer (substring /
exact-match on the extracted answer, not the official per-task scripted
scorer). These are recorded here per the brief's "if you must reimplement,
... record the differences" instruction.

## 2026-11-26 — sparse-attention-hub has moved orgs; located and pinned

Per the brief's hint, the repo has indeed moved between GitHub
organisations. Chain confirmed via the GitHub API: the original
`xAlg-ai/sparse-attention-hub` now 301-redirects; the live location is
`skylight-org/sparse-attention-hub`, which itself has been renamed to
`skylight-org/skylight-research` (same repo, new name). Pinned commit:
`00e0fbc858f98dd03c5d7606ac6b667abcb16b70` (2026-10-01). No `license`
field was returned by the GitHub API for this repo -- check its LICENSE
file manually before any redistribution; integration here is for
internal research use only. See reports/phase0/REPORT.md for the full
survey table (ParisKV, LessIsMore, DELTA, SeerAttention-R, TokenButler,
BinaryPC) and integration status -- this was a research/documentation
pass (§4.6 "survey, and integrate where feasible"), not full adapter
code, given the session's time budget; it's recorded as a Phase 1 task.

## 2026-11-26 — Storage estimate run; final cuts recorded

`sparsesel store estimate` (configs/capture.yaml) against the brief's
original scope (8 sampled layers, 30 AIME/MATH/GPQA each, 30 RULER items
per length, 20 phase-switch) was never run as-is; the first realistic
pass (6 sampled layers -- the brief's own first fallback -- with 30 RULER
items per length) already came to **157.5 GiB**, far over the ~60 GB cap
(see the disk-budget decision above). Breakdown: RULER@64K alone was
67.5 GiB, RULER@32K 33.75 GiB -- RULER dominates because each trace
stores full-length k/v for every sampled layer regardless of how long the
generation is.

Applied both of the brief's fallback levers at once (cut layers further,
then cut RULER count) rather than one at a time, since neither alone got
under budget without eliminating the dataset: sampled layers 6 -> **4**,
RULER items **10 @32K / 8 @64K** (from 30/30), phase-switch **8** items
(from 20). Final estimate: **48.0 GiB** (see
`reports/phase0/tables/storage_estimate.json`), leaving ~12 GB headroom
against the 60 GB cap for the manifest, oracle-stats parquet, and
profiling tables. AIME/MATH-500/GPQA/LongBench/multiturn counts were left
at the brief's original numbers since they are cheap (short contexts).

This cut is deeper than the brief anticipated (its own fallback order
assumed cutting RULER count alone, at 6 layers, would suffice) -- a
reflection of this machine's unusually tight disk budget, not of the
estimator being wrong. Phase 1 should revisit this once more disk is
available, prioritizing RULER@64K and phase-switch restoration first
(they're the ones cut hardest here).

## 2026-11-26 — sparse-attention-hub integration: scoped to documentation only

Cloned the repo (commit 00e0fbc8...) to check integration feasibility
within the remaining session budget. Findings:
- License is **MIT** (`pyproject.toml`'s `license` field), correcting the
  earlier GitHub-API-derived guess of Apache-2.0 in
  `docs/sparse_attention_survey.md`.
- `HashAttentionTopKMasker`
  (`sparse_attention_hub/sparse_attention/research_attention/maskers/fixed/implementations/hashattention_top_k.py`)
  needs either an in-memory `hat_weights` dict or a `hat_weight_file`
  (the released Llama-3.1-8B-Instruct HAT weights) and imports `ray.tune`
  for its config's search space -- an additional dependency not otherwise
  needed in this project.
- Testing it for real needs `meta-llama/Llama-3.1-8B-Instruct`, which is
  gated and still blocked on `HF_TOKEN` (see the HF_TOKEN decision above
  -- never supplied this session).

Given `ray` as a new dependency, locating/downloading the released HAT
weight file, and the gated-model block all compounding, a real adapter +
test was not attempted this session. The interface shape is understood
(implements `add_mask` against `(query, key, value)` similar to this
project's own `Selector.select`), which should make a Phase 1 adapter a
half-day task, not a research problem. Recorded as a concrete Phase 1
item.

## 2026-11-26 — HF_TOKEN supplied; gated access still not granted

User supplied `HF_TOKEN` via the session shell (`! export HF_TOKEN=...`).
Verified via `huggingface_hub.whoami()`: the token authenticates
correctly, is fine-grained, and has `canReadGatedRepos: True` scope —
i.e. the token itself is valid and correctly scoped.

However, actually fetching both gated assets still fails:
- `meta-llama/Llama-3.1-8B-Instruct`: `config.json` returns **HTTP 403**
  with the token attached.
- `Idavidrein/gpqa` (`gpqa_diamond` config): `datasets.load_dataset`
  raises `DatasetNotFoundError`: "Dataset ... is a gated dataset on the
  Hub. Visit the dataset page ... to ask for access."

This means the account has **not yet requested/been granted** access to
either repo's specific gating form — a per-repo step on huggingface.co
(accepting Meta's Llama license; filling GPQA's access-request form),
separate from and in addition to having a valid, correctly-scoped
token. No further automated retry will fix this; the user needs to
visit:
- https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
- https://huggingface.co/datasets/Idavidrein/gpqa

**Update, same day:** user requested/was granted access on both pages.
Re-checked with the token: GPQA-Diamond loads (198 items,
`load_gpqa_diamond` now builds a real A-D multiple-choice prompt + gold
letter, previously missing); Llama-3.1-8B-Instruct `config.json` returns
HTTP 200 and matches the architecture values already in
`configs/models.yaml` (32 q heads / 8 kv heads / head_dim 128, main @
`0e9e39f249a16976918f6564b8830bc894c89659`). Both unblocked.

and request/accept access on each page. Both remain blocked for Phase 0.

## 2026-11-26 — `.gitignore` bug: `data/` silently excluded `src/sparsesel/data/`

While continuing GPQA/Llama work, found that the `.gitignore` entry
`data/` (meant for the top-level generated-data directory, correctly
excluded from version control) is unanchored, so gitignore matched
*any* directory named `data` anywhere in the tree -- including
`src/sparsesel/data/`, the actual dataset-loading source package.

Consequence: `src/sparsesel/data/__init__.py`, `loaders.py`,
`multiturn.py`, `phase_switch.py`, `ruler/__init__.py`, and
`ruler/generators.py` were **never committed to git this entire
session**, despite commit messages claiming otherwise (e.g. "feat:
dataset registry ... + loaders", "feat: native RULER task
generators", "feat: phase-switch and multi-turn synthetic datasets").
A fresh clone of the repo at any of those commits would be missing
these files and every test/script that imports from `sparsesel.data`
would fail with `ModuleNotFoundError`.

**Compounding effect**: `ruff` respects `.gitignore` by default (no
`--no-respect-gitignore` flag was passed), so this whole package was
also silently never linted or format-checked all session, despite
`ruff check .` reporting "All checks passed!" every time. Once the
gitignore was fixed, real issues surfaced: 5 `E501` line-too-long
violations (`multiturn.py`, `ruler/generators.py`) and one genuinely
dead local variable (`generators.py::_pad_to_token_count`). `pyright`
does *not* respect gitignore by default, so it did type-check this
code correctly throughout -- it just wasn't committed.

**Fix**: changed `data/` to `/data/` in `.gitignore` (anchored to repo
root only). Verified via `git check-ignore -v` that `src/sparsesel/data/`
is no longer matched while `data/` (top-level) still is, and that no
other tracked-looking path is affected. Fixed the 6 lint findings,
reformatted, reran the full suite (36/36 pass), and committed all 6
previously-untracked files plus the gitignore fix in the same commit
as the session's other work, so the history is self-consistent from
here on.

**Lesson for future sessions**: after writing a `.gitignore` rule for
a top-level directory, check it isn't shadowing a same-named directory
elsewhere in the tree (`git check-ignore -v <path>` on a few source
files is a cheap sanity check) -- and don't trust a clean `ruff check`
as proof that gitignored-but-intended-to-be-tracked files were ever
inspected.

## Phase 1: `generate_trace` never applied the chat template or `top_k` (found while building test 1.7)

**What happened**: `concentration.py::generate_trace` -- the one
function every Phase 1 test on Qwen3-8B uses to produce its traces --
tokenized the raw prompt string directly (`tokenizer(prompt, ...)`)
and called `model.generate(temperature=..., top_p=..., do_sample=True)`
with no `top_k`. Two real gaps against the brief's own requirements:

1. **No chat template.** The brief's Models section says "Qwen3-8B
   (thinking mode): primary, used for every test." Thinking mode is
   gated by Qwen3's chat template (`apply_chat_template(...,
   enable_thinking=True)`, the default) -- a raw-text completion of a
   bare math problem string is not a chat turn at all, and nothing
   about it guarantees the model produces a `<think>...</think>` block
   or reasons the way an instruct turn would.
2. **No `top_k`.** The brief's §4.2 explicitly says "Use the model
   card's recommended sampling settings: for Qwen3 thinking mode,
   temperature 0.6, top-p 0.95, top-k 20 -- verify these." `top_k` was
   silently never passed, so every generation ran at HF's default
   `top_k` (50) instead of the specified 20.

**Why this was missed for 6 tests**: every test from 1.1 through 1.8
reused `generate_trace` unchanged, and nothing in the pipeline checked
the actual rendered prompt text against the brief's stated setup --
the gap was only caught while building test 1.7, which needed to find
the `</think>` boundary and went looking for how thinking mode was
actually being triggered.

**Affected**: tests 1.1, 1.2a, 1.3, 1.6, 1.8, 1.4 (every Qwen3-8B trace
generated before this fix) used raw-text completions at `top_k=50`,
not chat-template thinking-mode turns at `top_k=20`. This is a real
fidelity gap against the brief's stated primary setup, not a cosmetic
one -- whether it's a *material* one (whether the raw completions
still produced long, structured, CoT-like reasoning in practice) is
not yet verified; the `total_len` figures logged for every trace so
far (consistently near the `max_new_tokens` cap, e.g. 1.8's AIME
traces at ~3150-3418 tokens against a 3072 budget) are at least weak
evidence the model kept generating at length rather than giving a
short direct answer, but that is not the same as confirming `<think>`
tags and genuine chat-turn behavior were present.

**Fix**: `generate_trace` now defaults to `use_chat_template=True`
(renders the prompt as a user turn via `apply_chat_template(...,
enable_thinking=True)`, Qwen3's default -- thinking is something the
model generates itself, not pre-inserted by the template) and takes an
explicit `top_k=20` parameter, passed through to `generate()`. Every
test from 1.7 onward uses the fixed version.

**Not resolved this session**: whether to retroactively re-run tests
1.1/1.2a/1.3/1.6/1.8/1.4 under the corrected setup. This is a real
GPU-cost decision (6 tests' worth of generation), not a quick fix, so
it is flagged here and in `reports/phase1/LOG.md` rather than decided
unilaterally. The REPORT.md's Setup section must disclose this
regardless of what's decided -- per the brief's own "report what
contradicts, don't absorb silently" standard, a methodological
fidelity gap across most of the phase's completed tests is exactly the
kind of thing to surface prominently, not bury.

## Phase 1, test 1.2b: engine-speed requirements -- what's achievable, what isn't, and why

The brief requires, before the staged bisection: static KV cache,
CUDA graphs/torch.compile, fused bf16 score+topk, batching to the
KV-memory limit, continuous refill. Measured and tried each on real
Qwen3-8B before deciding what to build:

**Batching: works, and is the dominant lever.** Single-sequence
throughput at B=1024 (oracle engine, no other changes) is **15.1
tok/s**. Batch=8: **106.2 tok/s** (7x). Batch=16: **209.5 tok/s** at
128 new tokens, **204.8 tok/s** sustained over 768 new tokens (17.6-19.2
GiB peak memory) -- consistent, not just a short-window fluke. Going
with simple full-batch generation (`model.generate` over a padded
batch), not a hand-built continuous-refill scheduler: implementing
real per-sequence continuous refill (splicing a finished sequence's
KV-cache slot for a fresh one mid-batch) is what frameworks like vLLM
exist to do well, and reimplementing it from scratch against a custom,
non-paged attention backend under this session's time budget is out
of proportion to what it would buy here -- the brief's own "batch up
to ~16 sequences" ceiling is driven by *memory* at 32K context, and
Phase 1's actual generations (budget-capped at `max_new_tokens=3072`)
never get near that, so full-batch waves lose comparatively little to
idle padding versus the fully-general scheduler.

**Static KV cache / CUDA graphs / torch.compile: confirmed
incompatible without rewriting the masking engine, not merely
"hard."** Passing `cache_implementation="static"` to `generate()`
routes through HF's torch.compile-based static-cache decode path,
which crashed with a concrete, reproducible error:
`oracle_mask.py::_topk_select`'s `if max_k <= 0:` branches on a
`.item()`-derived Python int, and Dynamo refuses to guard on that
data-dependent value (`Could not guard on data-dependent expression
Min(414, u1) <= 0`). This is exactly the kind of control flow that
blocks graph capture, confirming rather than merely predicting the
scope cut: making this oracle engine compile/CUDA-graph-friendly would
mean rewriting `_topk_select`/`_topp_select`/`_build_allowed_mask` to
avoid every `.item()`-gated branch (vectorizing budget lookups,
replacing early-exit shortcuts with shape-static operations) --
real surgery on code whose *correctness* (§4.1's required
equal-to-dense-at-B=∞ and brute-force-match tests) is foundational to
every result in this phase. Rewriting it under this session's time
pressure, without the ability to re-validate it as thoroughly as the
original build was, is a worse trade than running at the throughput
batching alone achieves.

**Fused bf16 score+topk with fp32 accumulation: not attempted,
same reasoning.** The existing engine deliberately computes scores in
float32 (§4.1's own requirement, "exact scores... to bound memory" --
and more importantly here, to keep the *oracle* ranking faithful).
Switching the score matmul to bf16 inputs (letting tensor cores
accumulate in fp32, which is what the brief's phrase describes) is a
plausible, bounded change in isolation, but it touches the same
correctness-critical scoring path as the compile blocker above, and
revalidating it was judged not worth it against the gain: this is a
Python-interpreter and kernel-launch-overhead bound workload (orders
of magnitude below vLLM's own ~350 tok/s dense-generation throughput
measured in test 1.2b's earlier pilot), where the dominant cost is
per-step Python/dispatch overhead this specific change wouldn't touch.

**Decision**: run the staged bisection at batch=16, full-batch waves,
no compile/graph/bf16-fusion changes. Measured aggregate throughput
(~205 tok/s) falls in the brief's own 150-250 tok/s tier -> **3
samples per problem**, not the full planned count, applied per the
brief's explicit fallback rather than silently scaled. This
correction supersedes the earlier (wrong) throughput-pilot entry in
`reports/phase1/LOG.md`, which measured vLLM's dense-generation speed
-- the wrong engine for this gating decision, since vLLM only runs the
~0.5h dense *reference*, not the 12h-capped sparse stages this
threshold actually gates.

## Phase 1, test 1.2b: AIME 2024, not the brief's literal "AIME 2025"

The brief's §5.1.2b text says "AIME 2025, 30 problems x 8 samples"
specifically (likely to reduce contamination risk from the model
having seen 2024 problems during training). Every other Phase 1 test
that uses AIME (1.1, 1.2a, 1.3, 1.6, 1.8, 1.4, 1.5, 1.7) uses
`math-ai/aime24`, not `math-ai/aime25` -- an existing, consistent
choice already in place before this session started building 1.2b
(Phase 0 had already registered `aime_2025`/`math-ai/aime25` in
`configs/datasets.yaml`, so it was available and simply not used).

Kept `aime24` for 1.2b too, rather than introducing a second AIME
year into the phase, because test 1.9 explicitly needs to correlate
test 1.2a's teacher-forced per-step KL with 1.2b's free-running
divergence *on the same problems* ("reuse the single-step KL from
1.2a... relate the first divergence step... to cumulative teacher-
forced KL"). 1.2a's stored results are on aime24; using aime25 for
1.2b would make that comparison apples-to-oranges for no benefit this
project's design actually needs.

Trade-off accepted: this doesn't reduce contamination risk the way
the brief's choice would have. Flagged for the final REPORT.md's
Setup/deviations section -- B* and the accuracy numbers from 1.2b
should be read with "possible training-data familiarity with AIME24
problems" as a caveat, same as 1.2a's results already are implicitly.

## Phase 1, test 1.2b: max_new_tokens=3072 was far too small for real accuracy

Every Phase 1 generation config so far (1.1, 1.2a, 1.3, 1.6, 1.8, 1.4,
1.5, 1.7) used `max_new_tokens=3072`, including the first attempt at
1.2b's dense vLLM reference. That budget was fine for every *other*
test -- they only ever needed some generated text to study attention
patterns over, not a completed answer. 1.2b is different: it needs
real pass@1 accuracy, which requires the model to actually *finish*
reasoning and state a final answer.

**Measured, not assumed**: ran the real dense reference (30 AIME24
problems x 8 samples, vLLM) at `max_new_tokens=3072`. Checked the
result before trusting it: **0/240 completions contained a `\boxed{}`
answer, and every single one hit `finish_reason="length"`** (truncated
mid-derivation, never naturally stopped). The scoring fallback (last
standalone integer in the text) "scored" 8/240 as correct -- almost
certainly coincidental numbers appearing in an unfinished derivation,
not real answers. At `max_new_tokens=3072`, 1.2b's accuracy numbers
would have been meaningless noise, not a measurement.

**Measured the budget actually needed**: piloted 6 AIME problems at
`max_new_tokens=16384` (vLLM) -- 4/6 finished naturally (`stop`) with
correct boxed answers, at lengths ranging 6,171-15,118 tokens; 2/6
still hit the 16,384 cap. AIME-difficulty problems in Qwen3 thinking
mode genuinely need many thousands of tokens, with high variance.

**Decision, under the 12h cap**: raising max_new_tokens this much
also raises the *per-step* cost for the HF oracle engine, since it's
O(kv_len) per step (§4.1) -- re-measured aggregate batch=16
throughput at realistic lengths rather than assuming the earlier
short-window number held: 768-token window ~205 tok/s, 4096-token
window ~119 tok/s, **8192-token window ~76 tok/s** (41.6 GiB peak
memory, still well within budget). This is a real, measured number at
the lengths 1.2b actually needs, not the short pilot's optimistic one
-- and it now falls solidly in the brief's own **<150 tok/s tier**:
**2 samples/problem, drop stage 5 (GPQA)**, superseding the earlier
150-250-tier call (3 samples) made before this length issue was
caught. Settled on `max_new_tokens=8192` as the working budget: a
real, disclosed trade-off (some completions will still truncate, and
those remain legitimately an "incorrect" result under a bounded
budget, not an error) against the alternative of either a much
longer per-stage runtime or cutting problem count/budget stages
instead -- 8192 keeps 30 problems x 2 samples x 2 budget stages
comfortably under 12h (~1.75h/stage by this measurement) while fixing
the real problem (truncation preventing any answer at all).

The dense reference (and its scoring) must be regenerated at
`max_new_tokens=8192`; the 3072-token run is discarded, not reused.
