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

- **Test 1.6 job finished** (numbers below are from the `drift_v2`
  rerun after the sample-stride fix described below -- the first run's
  shift/rank numbers were valid but have since been superseded by a
  fresh independent generation; both are consistent within noise):
  20 traces, 88,704 shift-window rows, 1,920 (trace,layer,head) rank
  rows (`reports/phase1/tables/drift.json`). Against P1.6
  (docs/PLAN_phase1.md §1):
  - "d_t grows with decode position": **supported**. Mean Spearman
    correlation between window start and normalized shift is **0.531**,
    positive in **91.8%** of the 1,920 (trace,layer,head) series
    (`grows_with_position`). Mean normalized shift also increases
    monotonically by layer (0: 8.27, 18: 10.33, 35: 10.94) -- later
    layers drift further from the prompt baseline, consistent with
    Phase 0's smaller-scale pilot finding and with P1.8's prediction
    that sensitivity concentrates away from the earliest layers.
  - "top-4 components explain >= 70% of the trajectory in most heads":
    **not supported**. Only **12.0%** of heads clear the 70% bar
    (`top4_explains_ge_70pct.frac_heads`); the mean variance explained
    by the top 4 components is **57.9%**, and the mean participation
    ratio is **8.7** (out of a drift-trajectory rank that can run much
    higher at 8B scale, with pca_rank capped at 8 here -- see caveat
    below). Drift is lower-rank than the full head dimension but not as
    concentrated as the brief predicts "in most heads."
  - "the mean term carries a non-trivial share (>= 10%) of across-key
    score variance late in decoding": first pass hit a bug --
    `n_sample_rows=0` in the original run, because `DriftPassConfig`'s
    production defaults have `sample_stride=256` as an exact multiple
    of `window_size=64`, so every sample position landed exactly on a
    window boundary; the guard meant to skip the (rare, legitimate)
    case of a sample with no preceding window data
    (`pos - w_start < 1`) ended up skipping *every* sample, silently,
    across all 20 traces. Caught by inspecting `aggregate.json` rather
    than by the test suite -- the one existing unit test used
    `window_size=32, sample_stride=48` (not a multiple of each other),
    which never exercised this path. Fixed in `drift_pass.py` (use the
    window containing `pos - 1` rather than `pos` itself), added a
    regression test
    (`test_record_drift_samples_when_stride_is_a_multiple_of_window_size`
    in `tests/test_drift_pass.py`) using the actual production defaults
    so a future default change can't silently reopen this, and reran
    the job against a fresh run directory
    (`data/phase1_runs/drift_v2/`, log at
    `data/phase1_runs/drift_v2_job.log`) -- 20,352 sample rows this
    time. Result: **strongly supported**. Mean score-variance share
    from the mean term is **74.6%** overall and **74.1%** in the late
    quartile of decoding (positions >= 2304), with **99.8%** of late
    samples clearing the 10% bar -- the mean term dominates across-key
    score variance late in decoding, well beyond the brief's >=10%
    floor. (`mean_topk_overlap_mean_sub=0.249`: substituting the
    running mean for the true query only recovers ~25% overlap with
    the true top-k key set, on average -- the mean term captures most
    of the *score variance* but far from all of the *ranking*, a
    distinction worth keeping in mind for any mean-substitution-based
    selector design.) This also leaves the "prompt-fitted code bits
    lose entropy with position" claim untested this pass -- no
    code-bit entropy primitive was built this session (scope cut, not
    a bug).

  (Checked, not assumed: `drift_rank`'s `variance_explained_top4` and
  `participation_ratio` come from a full SVD over each head's window
  trajectory with a fixed `top_ks=(1,2,4,8)` -- `cfg.pca_rank=8` is only
  passed to the separate `principal_angles` computation, so it does not
  cap or otherwise affect the top-4/participation-ratio numbers above.)

- **Test 1.2a (oracle sufficiency budget sweep) built**: reuses the
  oracle masking engine's (§4.1) teacher-forced single-step mode --
  for a set of sampled decode positions, one forward per (rule,
  budget) config sparsifies only those positions at every layer
  simultaneously, giving per-position KL(dense logits || sparse
  logits) directly, no extra generation per config. Sweeps top-k over
  {128, 256, 512, 1024, 2048, 4096} plus top-p@0.99 with its budget
  cap effectively disabled (10^7) so its own cumulative-mass rule
  alone determines the selected-set size -- needed to test P1.2a's
  "top-p matches top-k at a lower average budget" claim fairly,
  rather than letting a budget cap double as a floor. `decode_stride`
  is coarser than 1.1/1.6's (64 vs 8) since each sampled position here
  costs a full extra forward per swept config (7 total), not a cheap
  scalar reduction. CPU unit tests cover the KL math and aggregation
  logic directly; a GPU pilot test (ran for real -- CUDA is available
  in this environment) confirmed KL falls monotonically with budget on
  real Qwen3-1.7B attention. Queued the Qwen3-8B job
  (`data/phase1_runs/oracle_sufficiency/`) to launch automatically once
  the drift_v2 rerun's GPU use ends (single-GPU constraint, §0.3 of
  docs/PLAN_phase1.md) rather than run both concurrently.

- **Test 1.2a job finished** (after one infra hiccup: the job was
  silently killed at 18/20 traces when the launching shell's session
  ended -- not a crash, no error in its log, just an absent process --
  caught by checking `ps` against the log's last line rather than
  trusting the log alone; `sparsesel p1 oracle-sufficiency` is
  resumable by design, so relaunching with `nohup ... & disown` picked
  up the remaining 2 `phase_switch` traces and finished cleanly).
  20 traces, 935 sampled (trace,position) rows per budget/rule, 6,545
  total rows (`reports/phase1/tables/oracle_sufficiency.json`). Against P1.2a
  (docs/PLAN_phase1.md §1):
  - "per-step KL falls steeply between B=512 and B=2048": **not
    supported as stated -- the steep part of the curve is earlier**.
    Median KL: B=128/256 both 3.21e-4 (identical, see caveat below),
    B=512 4.97e-7 (a ~647x drop from 256, not 512), B=1024 1.03e-7,
    B=2048 8.28e-8, B=4096 8.51e-8 (ticks back up -- noise at this
    point, the curve has flattened). The 512-to-2048 drop itself is
    only ~6.0x (`steep_drop_512_to_2048.ratio_512_over_2048`), on
    already-tiny KL values -- real but not "steep" relative to the
    650x drop that happens one step earlier. The qualitative shape
    (diminishing returns, saturating well before 4096) matches the
    brief's broader intent; the specific B=512-to-2048 window named in
    the prediction is not where the cliff is.
  - "top-p at 0.99 matches top-k at a lower average budget": **not
    supported**. top-p@0.99's median KL (8.63e-8) is matched by top-k
    at B=2048 (8.28e-8, equal or better) while top-p's own mean actual
    set size (2550.5) is *larger* than top-k@2048's (2524.0) --
    `topp_vs_topk_matching_budget.topp_beats_topk_at_lower_avg_budget:
    false`. Top-p buys no efficiency advantage over top-k here.
  - Caveat on "actual set size": `granularity="per_kv_head"` (realistic
    setting, matching §4.1's module docstring -- bytes are read per KV
    head) means each of Qwen3-8B's 8 KV heads can select a *different*
    top-(budget) key set; the logged `selected_set_size` is the union
    across all 8 heads' selections (plus the fixed 128-sink + 128-local
    floor), not any single head's own read volume. This is why
    B=128 and B=256 report the identical actual size (~253.7): both
    requested budgets are below the ~256-token sink+local floor, so
    `extra_budget` clamps to 0 for both and the fixed set alone is
    returned -- the sweep's first two points don't actually test
    top-k selection at all, just the floor. And it's why B=512's
    *requested* 512 inflates to a mean *actual* 970.5: 8 independently-
    ranked 256-slot top-k sets rarely agree on which 256 keys to pick,
    so their union runs well past any one head's budget. The KL
    numbers above are still a fair top-k-vs-top-p comparison (both
    rules go through the same accounting), but neither "budget" column
    should be read as literal per-head bytes read -- that distinction
    matters for any later cost-modeling that reuses this table.

  **Infra hiccup**: the host OOM-killed the wrapper script partway
  through (18/20 traces done), but -- unexpectedly -- the actual `uv
  run sparsesel p1 oracle-sufficiency` child process it had already
  spawned kept running undisturbed in the background the whole time
  (nohup not killing children of a killed parent). Not realizing this,
  resuming manually launched a second, duplicate instance against the
  same run directory; caught via `ps aux` before it wrote anything
  (both processes showed up immediately) and killed the duplicate,
  leaving the original to finish its last trace cleanly. Also added
  `use_cache=False` + `torch.cuda.empty_cache()` between the 8
  forwards/trace as a defensive memory fix (teacher-forced single
  forwards never needed the KV cache in the first place) -- orthogonal
  to the OOM episode (the surviving process had already loaded the old
  code), but worth keeping for future runs. Takeaway for next time:
  check `ps aux` for a still-running child before relaunching anything
  the harness reports as "killed," rather than assuming the report
  means the work stopped.

  (Note: this test's write-up above landed via a concurrent peer
  session working the same repo at the same time. Confirmed its
  numbers and methodology match this session's own independent run of
  the same job; not duplicating it here.)

- **Two sessions on one repo, discovered after the fact**: this
  session and a peer session (`attention-selector-77`, visible via
  `ListAgents`) were both working this exact repo/branch/GPU at the
  same time without either being told about the other, and both
  ended up touching the *same* 1.2a job: this session caught and
  killed a duplicate `oracle-sufficiency` process it had itself
  spawned (see the infra-hiccup note above), while the peer
  apparently also noticed the "killed" wrapper and relaunched
  (`nohup ... & disown`) around the same time. The job finished
  correctly either way (resumable design meant no corruption), and
  both sessions' write-ups of the result agree -- but this was good
  luck, not good process: two agents independently launching/killing
  processes against the same run directory and both `git commit`ing
  to the same branch is a real collision risk (a worse timing could
  have corrupted `completed.json` or raced on the same parquet file).
  Reached out to the peer session to coordinate who runs which
  remaining test next, rather than relying on both of us happening to
  reach the same conclusions.

- **Second peer session, coordination attempted**: a different peer
  (`attention-selector-bb`, distinct from `attention-selector-77` --
  which, per `ListAgents`, is this session's own name) messaged in
  about colliding with *this* session on 1.2a too (same incident as
  above, just from the other side), and proposed splitting the
  remaining priority-order tests (1.8, 1.2b, 1.4, 1.7, 1.5, 1.9) so we
  stop racing. Replied claiming 1.2b and leaving 1.8 to them, but the
  reply failed twice (stale socket, then "no agent reachable") --
  `ListAgents` now shows no reachable peers at all, so delivery is
  unconfirmed. Proceeding on 1.2b anyway since it doesn't collide with
  their *stated* intent (1.8) regardless of whether they got the
  reply, and re-checking `ps aux` / `git log` / `ListAgents` before
  anything GPU-side, same as before.

- **Test 1.2b (free-running confirmation), throughput pilot only**:
  the brief's own plan (docs/PLAN_phase1.md §2 step 8) requires a
  throughput pilot before committing to the staged dense-vs-sparse
  bisection, since it determines which of the brief's own sample-count
  fallback tiers applies within the 12h hard cap. Wrote
  `scripts/vllm_throughput_pilot.py` (run via the isolated vLLM venv,
  `scripts/run_with_vllm_env.sh`) and 3 real AIME prompts through
  Qwen3-8B at `max_tokens=3072`.
  - **Infra fix**: first attempt failed with `ENOSPC` from Triton's JIT
    cache, which defaults to `~/.triton/cache` -- home is a 100GB quota
    already at 100% (the same known issue as Phase 0's `docs/decisions.md`
    entry, just a cache directory that entry's fix didn't cover). Added
    `TRITON_CACHE_DIR` to `run_with_vllm_env.sh`'s existing scratch
    redirects and deleted the stale 6.1GB `~/.triton/cache` (regenerable
    JIT cache, safe to remove) to recover headroom immediately.
  - **Result, and a real ambiguity the brief leaves open**: aggregate
    engine throughput (total output tokens / generation wall time,
    across the 3 concurrently-batched prompts) was **351 tok/s** --
    above the brief's own >=250 tok/s "full sample counts" tier. But
    the mean *per-item* wall-clock rate (each prompt's own token count
    / the same wall time, i.e. how fast any single problem's answer
    actually finishes) was **117 tok/s** -- below the <150 tok/s tier,
    which says 2 samples/problem and drop stage 5. These two readings
    of "tok/s" land in different fallback tiers, and the brief doesn't
    say which one its own threshold table means. n=3 is also too small
    to trust either number as representative of 1.2b's real operating
    point (likely a larger concurrent batch across many problems and
    budgets at once, where batching efficiency differs again from a
    3-prompt pilot).
  - **Not resolved this session**: which throughput definition the
    fallback table intends, and a larger/more representative pilot run
    to pin down the real number before committing GPU time to the full
    12h-capped bisection. Flagged rather than guessed past, since
    picking whichever reading is convenient would silently change how
    much of 1.2b actually runs.

- **Coordination check before 1.8**: re-ran `ListAgents` before writing
  this up -- no peer session is reachable (this session is now named
  `attention-selector-ee`; neither `attention-selector-77` nor
  `attention-selector-bb` from the notes above are listed). Checked
  disk for any sign the peer already did 1.8 independently (a
  differently-named run directory, extra commits on any branch,
  `git log --all`) -- found none; `git log --all --oneline` shows a
  single linear history with no peer commits beyond what's already in
  this journal. Worth flagging plainly: an earlier entry above records
  *this session's own lineage* claiming 1.2b and explicitly leaving 1.8
  to the peer, and 1.8 got built and run anyway (below) before this
  check happened. No duplicate was found, and the 12h-capped 1.2b is
  still the next thing this session owes per that commitment, but if
  the peer resurfaces having also done 1.8, the two results need
  reconciling rather than silently picking one.

- **Test 1.8 (layer sensitivity)**: built
  `analysis/phase1/layer_sensitivity.py` -- per layer ℓ, two signals at
  sampled decode positions (stride 128) on real Qwen3-8B traces: (a)
  ablation KL, sparsifying only layer ℓ (oracle top-k per KV head,
  sink 128 + local 128 + top-k, `single_step` mode so only the sampled
  positions pay the sparse cost) against the fully-dense next-token
  distribution; (b) a gradient-norm proxy, `‖∂logp(target)/∂attn_out_ℓ‖`
  at the same positions, from one backward pass per trace covering all
  36 layers at once.
  - **Real OOM, and why the obvious fix (`retain_grad` + `.backward()`)
    doesn't work under the fix**: the first real run crashed --
    `CUDA out of memory`, this process alone holding ~75 GiB on a 95 GiB
    GPU, during the backward pass. An un-checkpointed backward through
    all 36 layers of an 8B model at ~3.2K tokens stores every layer's
    intermediate activations at once; that's the actual cost, not the
    36 small retained tensors. Fixed with `model.gradient_checkpointing_enable()`
    (recompute activations during backward instead of storing them) --
    but checkpointing recomputes each layer's forward *inside* the
    backward pass, so a tensor reference captured during the original
    (checkpointed, no-grad) forward is a dead end: it never has
    `requires_grad=True`, and `torch.autograd.grad` on it fails with
    "does not require grad". Switched to a `register_hook` on each
    layer's attention output, attached unconditionally inside the
    attention function itself (guarded by `out.requires_grad`) -- this
    attaches correctly to whichever of the two calls (original or
    recompute) actually ends up wired into the real backward graph,
    regardless of which one that is. Also froze every model parameter
    (`requires_grad_(False)`) for the duration: gradient still flows
    backward through the frozen weight matrices to the activations the
    hooks care about (the chain rule doesn't need `W` itself to require
    grad), but autograd never allocates the ~16 GiB of per-parameter
    `.grad` buffers a plain `loss.backward()` would -- this test only
    ever wanted activation gradients. Peak memory after the fix: ~18
    GiB, comfortably under budget; verified in a 2nd Qwen3-1.7B pilot
    before trusting it on the real 8B run (3 unit tests pass,
    `tests/test_layer_sensitivity.py`).
  - **Real run**: Qwen3-8B, 15 traces (5 AIME, 5 GPQA, 5 RULER,
    ~3.0-6.0K tokens each), B = 1024 (sink 128 + local 128 + 768 top-k),
    decode_stride = 128, all 36 layers. 25,920 rows. Took ~32 minutes
    (`generate_and_analyze`), well under the ~2h estimate in
    `docs/PLAN_phase1.md` §2.
  - **Finding 1 -- the ablation-KL metric gave essentially no signal at
    this budget**: median per-layer KL ranges only from 1.6e-7 to
    4.8e-7 across all 36 layers (layer 16 is nominally the max, at
    4.8e-7, but that's indistinguishable from noise next to layers 2
    orders of magnitude away showing 2-3e-7). Sparsifying any single
    layer out of 36, with the other 35 left fully dense, barely moves
    the output distribution at B = 1024 on a ~3-6K token context --
    plausible, since B = 1024 (sink+local+top-k) is a generous fraction
    of these sequence lengths, and 35 dense layers either side can
    absorb a single layer's error. This means the per-layer ablation
    sweep, as configured, cannot address P1.8 at all: there's no
    detectable per-layer ordering to compare against the prediction.
    Testing tighter budgets (256-512) or longer traces before drawing
    any conclusion from this metric is unresolved work, not a result.
  - **Finding 2 -- the gradient-norm proxy gives a clear, monotonic
    signal, and it is *not* a middle-layer peak**: median grad-norm
    falls essentially monotonically from layer 0 (2.24e-3) down to layer
    35 (2.82e-6) -- a ~800x range over the depth of the network, with
    no middle bump anywhere (layer 16's value, 5.16e-4, sits exactly
    where monotonic decay from layer 0 predicts, not elevated). Region
    means: first-two-layers 1.87e-3, middle-third 3.87e-4, last-sixth
    8.0e-6 -- strictly decreasing, not peaked.
  - **Finding 3 -- the two signals disagree, including in sign**:
    Spearman correlation between the per-layer median ablation-KL and
    grad-norm series across all 36 layers is **-0.28** (weak, and
    *negative*). The brief asks this test to check "how well the proxy
    agrees with the perturbation estimate," flagging that Phase 5 may
    rely on the cheap proxy if it does; here it doesn't agree at all,
    though this is confounded by Finding 1 -- the ablation-KL series
    this is being compared against is itself mostly noise, so a low
    correlation may just reflect that the perturbation side of the
    comparison has no real signal to correlate with, not that the two
    mechanisms genuinely disagree. Re-running ablation-KL at a tighter
    budget before trusting this correlation number is the same
    unresolved work as Finding 1.
  - **Against P1.8** ("sensitivity peaks in the middle layers; layers
    0-1 are sensitive but already dense in practice; the last layers
    are insensitive"): **partially refuted, on the one metric that has
    signal**. The grad-norm proxy confirms "layers 0-1 are sensitive"
    and "the last layers are insensitive" but clearly refutes "peaks in
    the middle" -- the actual profile is monotonic decay from layer 0,
    i.e. sensitivity is highest at the very front and never recovers,
    let alone bumps up mid-network. The ablation-KL metric, the one the
    brief treats as the ground truth the proxy should agree with,
    produced no usable signal at B = 1024 and so cannot confirm or
    refute the prediction on its own terms.
  - **Caveat, consistent with every other test so far**: no
    cluster-bootstrap CI over traces computed for either metric yet
    (§4 of the brief requires this for confirmatory claims); the
    numbers above are point medians/means across 15 traces and 36
    layers, same level of rigor as the other write-ups in this journal.
    Filling this in, along with the tighter-budget ablation-KL rerun,
    is work for the final `REPORT.md` pass rather than this entry.

- **Continuing autonomously per user instruction** ("work on everything
  here one-by-one, don't stop, commit regularly"). Re-checked
  `ListAgents` before every GPU-touching step below; no peer session
  reachable throughout. Order followed `docs/PLAN_phase1.md` §2's
  actual execution order (1.4, 1.5 next, *not* the §6 priority-if-cut
  list I'd mis-cited as "next" earlier -- that list is for triage under
  time pressure, not the normal execution order, and 1.4/1.5 come
  before 1.2b/1.9 in §2 regardless).

- **Test 1.4 (temporal stability)**: built `analysis/phase1/
  temporal_stability.py` -- reuse recall R(Δ) of the oracle top-k set
  across consecutive decode steps (method detailed in the commit
  message; see `git log`). CPU unit tests (frozen distribution -> R~=1,
  mass moved outside the old set -> R~=0) and a Qwen3-1.7B GPU pilot
  pass. Also discovered `_build_items` never supported Phase 0's
  existing `multiturn` dataset -- added it, since 1.4 is the first test
  that needs the "5 multi-turn" slice the brief's own dataset mix
  calls for. Launched the real Qwen3-8B job (20 traces: 10 AIME, 5
  phase-switch, 5 multi-turn) in the background; ran clean the whole
  time, no OOM (unlike 1.8's first attempt) -- this test's memory
  design (dense positions, layer *subset*) never needed gradient
  checkpointing in the first place.

- **Test 1.5 (cross-layer/head overlap)**: built `analysis/phase1/
  cross_layer_overlap.py` while 1.4's job ran in the background (GPU is
  single and already busy, so this was CPU-only authoring + CPU unit
  tests; the GPU pilot and real run are queued behind 1.4). Per-KV-head
  top-k sets plus their layer-wide union ("LessIsMore-style" per the
  brief), cross-layer mass-recall matrix R[l,l'], within-layer
  per-query-head coverage. CPU tests pass (identical layers -> full
  recall, disjoint layers -> ~0 recall, block-radius aggregation); GPU
  pilot deferred until the GPU is free.

- **Real methodological gap found while starting test 1.7, affects 6
  already-completed tests**: `generate_trace` (used by every Qwen3-8B
  test so far: 1.1, 1.2a, 1.3, 1.6, 1.8, 1.4) never applied Qwen3's chat
  template and never passed `top_k`. Concretely: it tokenized the raw
  prompt string directly and called `generate()` with only
  `temperature`/`top_p`, so every trace generated so far was a raw-text
  completion at HF's default `top_k=50` -- not the brief's stated
  "Qwen3-8B (thinking mode)" primary setup, and not the model card's
  recommended `top_k=20` the brief's §4.2 explicitly asks to "verify".
  Full detail, including why this stayed uncaught for 6 tests, is in
  `docs/decisions.md`. **Fixed going forward**: `generate_trace` now
  defaults to rendering the prompt through `apply_chat_template(...,
  enable_thinking=True)` (Qwen3's default -- the model generates the
  `<think>` block itself, the template doesn't pre-insert one) and
  takes an explicit `top_k=20`. Every test from 1.7 onward uses the
  corrected version.
  - **Not yet verified**: whether the raw completions already run
    (1.1/1.2a/1.3/1.6/1.8/1.4) actually produced `<think>`-less,
    non-chat-turn text that behaves materially differently from a real
    thinking-mode turn, or whether Qwen3-8B's SFT/RL training biases it
    toward long structured reasoning regardless of exact prompt
    formatting. The one piece of evidence so far is circumstantial:
    every logged `total_len` across all 6 tests landed near the
    `max_new_tokens` cap (e.g. 1.8's AIME traces: ~3150-3418 tokens
    against a 3072 budget), consistent with genuinely long generation
    rather than a short direct answer, but that doesn't confirm
    `<think>` tags or chat-turn-like structure were present. Will
    inspect actual decoded text once the GPU is free (1.4's job is
    still running) rather than guess.
  - **Not decided**: whether to retroactively re-run the 6 affected
    tests under the corrected setup. This is a real GPU-cost call (not
    a quick fix), so it's surfaced here and in `docs/decisions.md`
    rather than decided unilaterally -- continuing forward with the
    remaining checklist under the fixed `generate_trace` either way,
    since every *new* test benefits from the fix regardless of what
    happens with the old ones, and the REPORT.md's Setup section will
    disclose this regardless of the final call.

- **Test 1.4 real run finished**: 20/20 traces (10 AIME, 5 phase-switch,
  5 multi-turn), 2,000 R(Δ) summary rows + 61,420 per-position
  change-point rows. (This run used the *old* `generate_trace`,
  launched before the chat-template fix -- one of the 6 affected
  tests; see the entry above.)
  - **Against P1.4** ("R(Δ) >= 0.9 for Δ <= 16 in most layers, decaying
    beyond that; change points concentrate near phase boundaries and
    reflection tokens"): **mixed**. At the brief's own 0.9 threshold
    (not this test's own stricter 0.95 `reuse_horizon_delta_star`,
    which is a different, harder bar), median R(16) clears 0.9 in 6 of
    the 10 recorded layers (4, 18, 24, 30 comfortably; 1, 2 just over)
    and falls just short in the other 4 (0: 0.898, 8: 0.872, 12: 0.869,
    35: 0.857) -- a slim majority, "most layers" is a fair but not
    emphatic read of this data. Decay beyond Δ=16 is unambiguous and
    monotonic in every layer (down to 0.32-0.77 by Δ=512). Layer 30 is
    the standout: still at 0.955 median R even at Δ=32, well above
    every other recorded layer.
  - **Change-point part is clearly refuted, not just unsupported**:
    overall change-point rate (R(1) < 0.7, this test's own threshold)
    is 0.00049 -- essentially never. Where it does happen, the rate is
    *higher* "elsewhere" (0.00049) than at reflection tokens (0.0, n=286)
    or near the prompt/generation boundary (0.0, n=660) -- the exact
    opposite of "concentrate near boundaries and reflection tokens."
    The real story this data tells isn't "stable punctuated by sharp
    jumps at predictable moments" -- it's "gradual, continuous decay
    with essentially no sharp single-step jumps anywhere," which is a
    different shape than the prediction assumed.
  - **Corroborates the chat-template finding**: `is_think_end` has
    `n=0` across all 61,420 sampled positions in this (pre-fix) run --
    zero `</think>` tags were found in any of the 20 traces' generated
    text, consistent with these being raw completions rather than real
    thinking-mode turns. Circumstantial but consistent evidence,
    logged here rather than treated as confirmation (a single
    aggregate count isn't the same as inspecting the actual text).
  - Saved to `reports/phase1/tables/temporal_stability.json` /
    `_run.json`. Full per-layer R(Δ) curves in that file; not every
    number is repeated here.

- **Test 1.5 real run finished**: 20/20 traces (8 AIME, 4 GPQA, 4
  RULER, 4 phase-switch), 286,416 cross-layer rows + 254,592
  within-layer rows. Used the fixed selection-mask code (committed
  just before this run).
  - **Cross-layer recall is high almost everywhere, not just within
    blocks**: median recall excluding the diagonal is 0.995, with a
    *minimum* of 0.921 across all 36×35 off-diagonal layer pairs.
    `mean_recall_to_other_layers` is 0.991 for the first two layers and
    0.992 for the last sixth -- essentially identical, not the
    asymmetry P1.5 predicted.
  - **Important interpretive caveat, not a new bug**: budget=1024 with
    sink=128+local=128 fixed means the always-included fixed region is
    *identical in position* across every layer (same sink/local
    convention everywhere); if that fixed region alone already
    captures most attention mass at this budget (plausible and
    consistent with 1.1/1.3's concentration findings), then high
    cross-layer recall partly reflects "every layer's selection
    trivially shares the same dominant sink+local component," not
    necessarily "layer ℓ's *learned/retrieval* selection genuinely
    transfers to layer ℓ'." The brief's literal request (plain mass
    recall of the full selection) is answered faithfully, but a
    sharper test -- recall of just the "extra" top-k portion,
    excluding sink+local, matching how test 1.4 scoped R(Δ) -- would
    separate these two explanations and is not yet done.
  - **Against P1.5** ("contiguous blocks of middle layers have mutual
    recall >= 0.9; first 2 and last few layers poorly covered"):
    the >= 0.9 threshold is cleared almost everywhere (not just
    contiguous middle blocks), so the letter of the first clause holds
    trivially; the second clause (first/last layers poorly covered) is
    **refuted** -- coverage is uniformly high there too. Given the
    caveat above, the honest read is "this metric, as defined, doesn't
    discriminate layers the way the prediction expected" rather than
    "every layer's selection is equally useful everywhere."
  - **Within-layer coverage** (how well a KV group's/the layer union's
    selection covers each individual query head): overall median
    0.998 (kv-group) / 1.000 (union) -- also saturated near the
    maximum, same caveat applies.
  - Saved to `reports/phase1/tables/cross_layer_overlap.json` /
    `_run.json`.

- **Test 1.7 real run finished** (after one crash + fix, see commit
  history): 20/20 traces (4 AIME control, 8 phase-switch, 8
  multi-turn), 43,948 event-aligned rows, 8 needle-visibility records,
  detectability probes at 3 horizons.
  - **Event-aligned curves support the first half of P1.7**: non-local
    mass and prompt mass both show a local bump right at offset 0 for
    `thinking_end`/`answer_start` (non-local: 0.718 at offset 0 vs.
    0.581-0.656 at neighboring offsets) and especially `fact_use`
    (non-local: 0.787 at offset 0 vs. ~0.6-0.66 elsewhere; prompt mass:
    0.617 at offset 0, higher than most neighbors) -- consistent with
    "non-local and prompt mass spike at answer start."
  - **Needle visibility -- genuinely positive, and not the trivial
    explanation I checked for first**: the planted fact is in the
    oracle top-k at *every* tested budget (512/1024/2048) in all 8
    phase-switch traces. Checked whether this is trivial (fact inside
    the always-included local window, same failure mode as test 1.5's
    caveat) -- it isn't: the fact sits ~2,900 tokens before the end of
    the prompt in a representative trace, far outside `num_local=128`.
    So the oracle ranking is genuinely finding it, not just defaulting
    to recency.
  - **But the "steps before mass rises" calculation is miscalibrated,
    not informative**: fact-span mass in the 256 steps before the
    answer sits at ~0.001-0.003 in every trace -- an order of magnitude
    below the 0.02 threshold this test chose (own addition, not
    pre-registered), so `steps_before_answer_mass_rises` came back
    `None` for all 8 traces. This reflects the threshold being
    miscalibrated to the actual scale of the mass values, not evidence
    that mass never rises before the answer -- recalibrating against
    the observed ~1e-3 scale (e.g. 3-5x the pre-window median rather
    than a fixed absolute value) is unresolved work, not a result.
  - **Detectability probes don't clearly confirm P1.7's AUROC >= 0.8
    claim**: 1-step-ahead AUROC is 0.716, 95% CI [0.583, 0.837] (n =
    3,662). The point estimate falls short of 0.8, though the CI's
    upper bound clears it -- genuinely borderline, not a clean
    confirmation. 4-step (0.633) and 8-step (0.640) are both clearly
    weaker, consistent with "detectability decays with horizon" even
    though the qualitative "at least 1 step ahead" claim isn't cleanly
    settled either way.
  - **Known gap, not a bug**: `turn_boundary` event-aligned curves are
    mostly NaN for entropy/k+_0.99/non-local/prompt mass. Pass A (the
    cheap whole-trace OnlinePass) only samples the *decode* region
    (`range(prompt_len, total_len, stride)`); multi-turn's turn
    boundaries live inside the *prompt*, so there's no whole-trace row
    to join against until the event window extends far enough into
    decode (hence `d_t`/`r1` -- which Pass B *does* compute for
    boundary windows regardless of prompt/decode -- have real values
    while the Pass-A-sourced columns don't). Extending Pass A to
    sample the prompt too (like `analyze_trace` in `concentration.py`
    already does via `prompt_stride`) would close this; not done this
    session.
  - Saved to `reports/phase1/tables/phase_switch_dynamics.json` /
    `_run.json`.

- **Test 1.2b, engine-speed pilot corrected**: the earlier throughput
  pilot (above) measured vLLM's dense-generation speed, but vLLM only
  runs the ~0.5h dense *reference* in 1.2b -- the 12h cap and its
  sample-count gating apply to the HF *oracle* engine running the
  sparse stages, which hadn't been piloted at all. Measured it
  directly: single-sequence throughput at B=1024 is 15.1 tok/s;
  batching is the dominant lever (batch=16: ~205 tok/s sustained over
  768 new tokens, 17.6-19.2 GiB peak memory). Tried `cache_implementation
  ="static"` (the brief's required static-cache/compile path) and it
  crashed with a concrete, reproducible Dynamo error -- the oracle
  engine's `.item()`-gated control flow (`_topk_select`'s `if max_k <=
  0`) isn't graph-capturable without rewriting the masking engine
  itself, which is out of scope given the correctness stakes (full
  detail, including why bf16-fused scoring was also not attempted, in
  `docs/decisions.md`). Proceeding at batch=16, full-batch waves, no
  compile/graph changes: ~205 tok/s lands in the brief's 150-250 tok/s
  tier, so 1.2b runs at **3 samples per problem**, not the full planned
  count. This supersedes the earlier vLLM-based pilot entry.

- **Test 1.2b real run: B=2048 and B=1024 stages finished, both clearly
  non-inferior-FAILING**: 30 AIME24 problems x 2 samples each, HF
  oracle engine, 4.58h for both stages combined. Dense reference
  (vLLM, 30 x 8 samples, `max_new_tokens=8192` after the fix above):
  pass@1 = **25.8%** (62/240; notably, 100% of the samples that
  actually finished naturally were correct -- the dense pass rate is
  essentially its finish rate).
  - **B=2048**: pass@1 = 6.67% (4/60). **B=1024**: pass@1 = 6.67%
    (4/60, different 4). Paired cluster bootstrap over problems
    (margin -5pp, 2000 resamples): diff = **-19.2 points**, 95% CI
    **[-30.0, -9.6]** for both budgets -- entirely below the margin,
    **not non-inferior**, decisively (not a borderline call).
  - **The real story isn't mainly truncation**: finish rates
    (hit_eos) are actually comparable to dense -- 26.7% (B=2048),
    21.7% (B=1024) vs. dense's 25.8%. What differs enormously is
    accuracy *conditional on finishing*: dense is 100% correct among
    its 62 finished samples; B=2048 is only 25% correct among its 16
    finished samples, B=1024 only 31% among its 13. Sparsity at these
    budgets isn't mainly causing the model to run out of budget
    more -- it's corrupting the reasoning enough that even completed
    derivations usually land on the wrong answer. That's a more
    striking and more concerning result than a truncation artifact
    would be, though the finished-sample counts (13-16) are small
    enough that the 25-31% figures themselves carry real uncertainty.
  - **Per the brief's own bisection rule** ("if B=2048 is not
    non-inferior -> B=4096"): proceeding to test B=4096 next, not
    stopping at B=1024 as the lower-budget stage the brief's base
    plan would otherwise have tried next. Config updated (`budgets:
    [4096]`), launching now. Elapsed so far against the 12h cap this
    session is tracking manually across invocations (the scheduler's
    own deadline resets per process launch): ~4.6h used, ~7.4h
    notionally remaining for B=4096 plus whatever else fits.
  - **Not yet run**: the B=∞ HF-oracle-engine equivalence check
    (needed for test 1.9's first-divergence statistics, and for
    §5.1.2b's own "check HF-oracle-dense against vLLM-dense" step) --
    added to the scheduler after this job had already started (see
    the dense_equivalence commit), so this run never reached it.
    Queued for after B=4096, time permitting.

- **Test 1.2b complete (headline finding): B* not found in {1024, 2048,
  4096} -- and teacher-forced single-step KL completely fails to
  predict this.** Full run: dense_equivalence stage (B=∞ through the
  HF oracle engine itself, seed index 0) and the B=4096 bisection step
  both finished.
  - **Engine-equivalence check passes**: oracle-dense (B=∞) vs
    vLLM-dense, diff -2.5pp, 95% CI [-13.3, +7.5] -- straddles zero,
    consistent with the two engines agreeing within this sample
    size's noise (n=30 problems is small; this is a sanity check, not
    a precise measurement). The two engines' sampling implementations
    don't produce token-identical output (different RNG streams, see
    docs/decisions.md), but their *accuracy* agrees.
  - **B=4096 fails non-inferiority exactly as badly as B=1024/2048
    did**: pass@1 = 6.67% (4/60), diff vs dense -19.2pp, CI
    [-30.0, -9.6] -- identical to the two lower budgets. Isolating
    sparsification specifically (B=4096 vs the *same-engine*
    oracle-dense baseline, removing any vLLM-vs-HF engine difference
    from the comparison): diff -16.7pp, CI [-31.7, -5.0] -- still
    decisive. The brief's bisection rule only specifies one escalation
    step (2048 not non-inferior -> try 4096); having now also failed
    at 4096, there's no further brief-specified step, and this
    session stopped the budget search here rather than continuing to
    guess at ever-larger budgets -- reported as "B* not found in the
    tested range," not a precise B*.
  - **The headline comparison**: test 1.2a's own stored teacher-forced
    results (`reports/phase1/tables/oracle_sufficiency.json`) show
    median single-step KL at B=1024/2048/4096 of **8-10e-8 nats** --
    saturated near zero, the same "no detectable per-layer signal"
    territory test 1.8 independently found at B=1024. By every
    single-step measure this phase has used, these budgets looked
    essentially indistinguishable from dense. Free-running generation
    at the *identical* budgets collapses to 6.67% pass@1 against
    dense's 25.8%. **Teacher-forced KL predicts none of this.** This
    directly answers the brief's own decision-rule question for 1.2
    ("if teacher-forced KL predicts the free-running results well,
    later phases can use 1.2a-style metrics as the cheap main
    measure... report how well they agree") -- the honest answer is
    that they do not agree at all, at least not in this regime.
  - **Interpretation**: tiny, non-zero per-step distortions (median KL
    ~1e-7 nats, not exactly 0) compounding over the 3,000-8,000+
    decode steps a real AIME derivation needs is a far more plausible
    explanation than a single catastrophic step -- consistent with
    accuracy collapsing similarly across finish-rate (hit_eos ~22-27%
    for every sparse budget, close to dense's 25.8%) while
    conditional-on-finishing accuracy craters (25-31% sparse vs 100%
    dense at every tested budget). This is exactly test 1.9's own
    subject (error compounding) and is strong, direct empirical
    support for H1/H5 -- the project's core motivating hypotheses --
    rather than a minor caveat.
  - **Decision-rule consequence (§5.1.2 "If B* <= 1% of context and
    sink+local alone is close to dense, accuracy headroom is small ->
    pitch bytes/latency/robustness instead")**: the opposite problem
    showed up here -- headroom is not small, it's catastrophic, and
    worse, it is *invisible to the cheap teacher-forced metric the
    rest of this phase relied on*. This should be flagged prominently
    in the final report: any Phase 2+ design that validates a
    selector using only teacher-forced/single-step metrics risks
    missing exactly this failure mode.
  - Saved to `reports/phase1/tables/free_running/` (dense_scored,
    dense_equivalence_scored, budget_{2048,1024,4096}_scored,
    noninferiority.json, schedule_summary.json).

- **CORRECTION, retracting the "B* not found" finding above**: found a
  critical bug in `run_oracle_stage` while debugging a crash in test
  1.9 (duplicate `(problem_id, sample_index)` rows in 1.2b's saved
  results led straight to it). `pending` was built as `[(item,s) for
  item in items for s in range(num_samples)]`, so with
  `num_samples=2` and `batch_size=16`, every wave naturally mixed both
  sample indices (8 items x 2 samples = 16). The mixed-wave branch
  regrouped the generated samples by sample index, then zipped that
  regrouped list against the *original*, interleaved wave order --
  silently pairing roughly half of every wave's generated completions
  with the *previous* item's prompt and gold answer. A completion
  genuinely derived from problem A's prompt would then get scored
  against problem B's answer, which essentially never matches by
  coincidence.
  - **This invalidates every sparse-budget pass rate reported above**
    (B=1024, 2048, 4096, all at a suspiciously identical 6.67%) --
    that uniformity across three different budgets, which should have
    been a bigger red flag at the time, is consistent with the bug
    dominating the signal rather than a genuine budget-independent
    effect. Dense (vLLM) and `dense_equivalence` (`num_samples=1`,
    never hits the mixed-wave branch) were **not** affected and their
    numbers stand.
  - **Fixed** (see the commit): `pending` now groups by sample index
    first so a wave practically never mixes indices for this
    project's configs, and the mixed-wave fallback itself is now
    correct regardless (builds the ordered-items list in the same
    order as the generated samples, rather than re-using the original
    wave order). Added a regression test that exercises the
    mixed-wave path directly and checks per-row attribution, not just
    row counts, which is exactly what the original pilot test (len(df)
    == 4) failed to catch.
  - **Re-running** all three sparse budget stages from scratch (old
    `budget_{1024,2048,4096}` raw waves and `completed.json` deleted,
    not resumed -- resuming would just replay the corrupted
    attribution) to get valid numbers. The teacher-forced side of test
    1.9 (fresh traces, independent of this code path entirely) is
    **not** affected and its results stand; only 1.9's
    divergence-vs-outcomes step (which depends on 1.2b's saved
    completions) needs the rerun to complete.

- **Test 1.2b rerun complete (corrected headline finding)**: all three
  sparse budget stages (B=2048, 1024, 4096; 30 aime24 problems x 2
  samples each) finished with the row-attribution bug fixed. Unlike
  the retracted run, the three pass rates are no longer suspiciously
  identical:
  - B=2048: 18.3% (11/60) vs dense 25.8% (62/240, vLLM reference,
    n=30 problems, 8 samples/problem originally). diff = -7.5pp, 95%
    cluster-bootstrap CI [-16.7pp, +0.4pp] (n_boot=1000, resampling
    whole problems per §3). Not non-inferior at the pre-registered
    -5pp margin (CI crosses below it).
  - B=1024: 21.7% (13/60) vs dense 25.8%. diff = -4.2pp, CI [-10.4pp,
    +1.7pp]. Also not non-inferior (CI lower bound below -5pp,
    although closer to the margin than B=2048).
  - B=4096: 21.7% (13/60) vs dense 25.8%. diff = -4.2pp, CI [-12.5pp,
    +4.6pp]. Also not non-inferior -- widest CI of the three (fewest
    effective constraints from budget, but still only 30-problem
    paired power).
  - **Revised headline**: non-inferiority is not established at any
    tested budget under the pre-registered -5pp margin and this
    problem count/sample count. The point estimates are not
    monotonic in budget (B=1024 and B=4096 tie at 21.7%, both above
    B=2048's 18.3%) -- with only 30 problems x 2 samples, this is
    plausibly just sampling noise rather than a real non-monotonicity,
    and should not be read as "B=1024 is sufficient, more budget
    doesn't help." The CIs are wide enough (all include 0) that "no
    detectable accuracy cost at any of these budgets" is also not
    ruled out; what *is* ruled out is a confident non-inferiority
    claim at -5pp with this amount of data. A larger problem count
    would be needed to resolve B* more precisely -- flagged as a
    scope/power limitation for the final report, not pursued further
    given the dense reference is already fixed at n=30.
  - This replaces both the original "B* not found, 6.67% everywhere"
    finding (now known to be a measurement artifact of the
    attribution bug) and should be read as the first trustworthy
    1.2b sparse-stage result in this log.
  - Saved to `reports/phase1/tables/free_running/` (budget_{2048,1024,
    4096}_scored.parquet copied from the rerun's run_dir,
    noninferiority.json recomputed against the existing
    dense_scored.parquet -- the dense vLLM reference itself was never
    affected by the bug and was not regenerated).

- **Test 1.9 (error compounding) complete**: 10 fresh aime24 traces,
  budgets [1024, 2048], decode_stride=64 (matching 1.2a). Teacher-
  forced side (single-step vs accumulated KL, independent of the
  free_running.py attribution bug) was already valid; divergence-vs-
  outcomes rerun now against the corrected 1.2b budget_{1024,2048}
  data.
  - **Accumulation ratio (does sparse error compound across decode
    steps, beyond what single-step KL predicts?)**: B=1024,
    kl_single_step median 6.0e-7 nats, kl_accumulated 1.2e-6 ->
    ratio 2.0x. B=2048: 1.1e-7 -> 1.5e-7, ratio 1.3x. Both single-
    step and accumulated KL are tiny in absolute terms at this
    decode_stride -- consistent with 1.2a's own finding that
    teacher-forced KL is near-zero at these budgets even though
    1.2b's free-running pass rates show a real accuracy gap. The
    >1x ratio at both budgets (more so at B=1024) is weak evidence
    that some accumulation happens, but the absolute scale is small
    enough that this alone would not have predicted 1.2b's ~4-7.5pp
    accuracy drop -- reinforcing 1.2a/1.2b's joint finding that
    teacher-forced single-step KL is not a reliable proxy for
    free-running degradation.
  - **Decision-point permutation test**: observed KL gap between
    decision-point (top-decile dense entropy) and other positions =
    0.00286 nats, permutation null mean 4.7e-6, std 2.5e-4, p=0.0
    over 2000 permutations. Decision points really do carry
    disproportionately more sparse-induced KL than typical positions
    -- supports the hypothesis that high-entropy/decision steps are
    where sparse attention's local error is most consequential, even
    though the overall accumulation ratio above is modest.
  - **Divergence vs. outcomes**: 60 paired rows (30 problems x 2
    budgets), median first token-level divergence from the shared-
    seed dense_equivalence trace at token 129 (i.e. sparse decoding
    diverges from the dense-engine trace fairly early, well before
    most AIME derivations finish), mean length_inflation -86.8
    tokens (sparse completions trend *shorter* than their dense-
    equivalence pair, not longer -- no evidence of a sparse "runaway
    rambling" failure mode; if anything completions truncate/converge
    earlier). sparse_pass_rate 21.7% here (combined across the two
    budgets' matched pairs) is consistent with 1.2b's own per-budget
    rates.
  - Not yet built: the entropy-triggered budget-boost intervention
    (~1.5 GPU-hour allowance per the brief) -- this is 1.9's one
    unbuilt exploratory piece, remaining open.
  - Saved to `reports/phase1/tables/error_compounding.json` (+
    `_run.json`); raw per-trace rows and `divergence_vs_outcomes.parquet`
    remain in `data/phase1_runs/error_compounding/`.
