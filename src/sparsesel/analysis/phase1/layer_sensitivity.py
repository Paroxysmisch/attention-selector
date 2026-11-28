"""Test 1.8 -- layer sensitivity (§5.1.8, PI's hypothesis): does
"how much does sparsifying this layer alone hurt next-token
prediction" peak in the middle layers, stay high (but already-dense,
per test 1.1) in layers 0-1, and fall off in the last layers?

Two independent sensitivity measures per (trace, layer, sampled decode
position), both computed from the real model (no synthetic stand-in):

1. **Ablation KL**: reuses the oracle masking engine (§4.1) exactly as
   test 1.2a does, but with `sparse_layers={L}` instead of sweeping the
   budget across every layer at once -- isolates one layer's
   contribution to the next-token distribution. One extra forward per
   layer per trace (36 layers x 15 traces here), same single-step mode
   as 1.2a, so cost scales with num_layers rather than len(budgets).
2. **Gradient-norm sensitivity**: a single dense (unsparsified)
   forward + backward per trace, with `.retain_grad()` on every
   layer's attention output (`AttnOutputGradCapture`, a thin
   `AttentionInterface` passthrough -- same registration mechanism as
   `OracleMaskEngine`, just without masking). Loss is cross-entropy of
   the actual next tokens at the same sampled positions used for the
   ablation measure, so the two measures are directly comparable
   row-for-row. This is the "+1 backward pass/trace" the plan budgets
   for: one pass gives every layer's gradient at once, instead of one
   extra forward per layer the way the ablation measure needs.

The two measures probe different things (ablation: "what do you lose
if removed"; gradient: "how much would the loss change for an
infinitesimal perturbation here") and are not expected to agree in
magnitude -- reported separately, correlated as a sanity check, not
averaged into one number.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from torch import Tensor
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from sparsesel.analysis.phase1.concentration import GeneratedTrace, _build_items, generate_trace
from sparsesel.analysis.phase1.oracle_mask import OracleMaskConfig, OracleMaskEngine
from sparsesel.analysis.phase1.oracle_sufficiency import kl_divergence_rows
from sparsesel.analysis.phase1.run_meta import RunTimer, write_run_json

ATTN_GRAD_FN_NAME = "sparsesel_attn_grad_capture"


@dataclass
class AttnOutputGradCapture:
    """Dense passthrough that registers a backward hook on each
    layer's attention output to capture its gradient directly into
    `self.grads`, rather than stashing the tensor itself.

    This has to be a hook, not a stashed reference read after
    `backward()`: with gradient checkpointing active (required here,
    see `compute_grad_sensitivity`), the forward pass that computes
    `loss` runs each checkpointed layer *without* building a graph (to
    avoid storing activations), so the tensor `_attention_fn` returns
    during that pass never has `requires_grad=True` and holding onto
    it is useless. Checkpointing recomputes each layer's forward a
    second time, with grad tracking, from inside the backward pass
    itself -- `_attention_fn` runs again at that point, and *that*
    call's output does require grad. Registering the hook
    unconditionally inside `_attention_fn` (guarded by
    `requires_grad`) means it attaches to whichever call actually ends
    up wired into the backward graph, regardless of which of the two
    calls that is."""

    grads: dict[int, Tensor] = field(default_factory=dict)
    _registered_name: str | None = None

    def _attention_fn(
        self,
        module: torch.nn.Module,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
        is_causal: bool | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, None]:
        layer_idx: int = getattr(module, "layer_idx", -1)
        out, _ = sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )
        if out.requires_grad:
            out.register_hook(lambda grad, li=layer_idx: self.grads.__setitem__(li, grad))
        return out, None

    def install(self, model) -> None:
        name = f"{ATTN_GRAD_FN_NAME}_{id(self)}"
        AttentionInterface.register(name, self._attention_fn)
        self._registered_name = name
        model.config._attn_implementation = name  # type: ignore[attr-defined]

    def uninstall(self, model) -> None:
        model.config._attn_implementation = "sdpa"  # type: ignore[attr-defined]


@dataclass
class SensitivityRow:
    trace_id: str
    dataset: str
    decode_position: int
    layer: int
    metric: str  # "ablation_kl" or "grad_norm"
    value: float


def _decode_log_positions(trace: GeneratedTrace, decode_stride: int) -> list[int]:
    return list(range(trace.prompt_len, trace.total_len, decode_stride))


def _mean_set_size_by_position(logs: list, positions: list[int]) -> dict[int, float]:
    by_pos: dict[int, list[int]] = {p: [] for p in positions}
    for log in logs:
        if log.position in by_pos:
            by_pos[log.position].append(log.selected_set_size)
    return {p: (sum(v) / len(v) if v else float("nan")) for p, v in by_pos.items()}


def compute_ablation_kl(
    model,
    trace: GeneratedTrace,
    positions: list[int],
    dense_logits: Tensor,
    layers: list[int],
    budget: int,
    num_sink: int,
    num_local: int,
) -> list[SensitivityRow]:
    pos_tensor = torch.tensor(positions, dtype=torch.long)
    input_ids = trace.input_ids.to(model.device)
    rows: list[SensitivityRow] = []

    for layer in layers:
        cfg = OracleMaskConfig(
            rule="topk",
            budget=budget,
            granularity="per_kv_head",
            num_sink=num_sink,
            num_local=num_local,
            sparse_layers={layer},
            sparse_query_positions=frozenset(positions),
        )
        engine = OracleMaskEngine(cfg)
        engine.install(model)
        try:
            with torch.no_grad():
                sparse_logits = (
                    model(input_ids, use_cache=False).logits[0, pos_tensor, :].float().cpu()
                )
        finally:
            engine.uninstall(model)
        torch.cuda.empty_cache()

        kl = kl_divergence_rows(dense_logits, sparse_logits)
        for i, pos in enumerate(positions):
            rows.append(
                SensitivityRow(
                    trace_id=trace.trace_id,
                    dataset=trace.dataset,
                    decode_position=pos - trace.prompt_len,
                    layer=layer,
                    metric="ablation_kl",
                    value=float(kl[i].item()),
                )
            )
    return rows


def compute_grad_sensitivity(
    model,
    trace: GeneratedTrace,
    positions: list[int],
    layers: list[int],
) -> list[SensitivityRow]:
    """One dense forward + one `torch.autograd.grad` call per trace.
    Gradient checkpointing is required here, not optional: an
    un-checkpointed backward through all 36 layers of an 8B-param model
    at ~3K tokens stores every layer's intermediate activations at once
    and reliably OOMs on a 95 GiB GPU (measured -- see
    reports/phase1/LOG.md). Qwen3-8B has `attention_dropout=0.0` and no
    other dropout, so `model.train()` (needed for HF's gradient-
    checkpointing path to actually trigger) changes nothing numerically
    versus `model.eval()`."""
    input_ids = trace.input_ids.to(model.device)
    pos_tensor = torch.tensor(positions, dtype=torch.long, device=model.device)
    # cross-entropy needs an actual next token, so drop any sampled
    # position with nothing after it (only possible for the final stride).
    valid = pos_tensor + 1 < input_ids.shape[1]
    pos_tensor = pos_tensor[valid]
    target_positions = pos_tensor + 1
    valid_positions = [p for p, v in zip(positions, valid.tolist(), strict=False) if v]

    capture = AttnOutputGradCapture()
    capture.install(model)
    was_training = model.training
    # Freezing every parameter (requires_grad=False) before this
    # backward is what keeps it cheap: gradient still flows backward
    # through the weight matrices to the activations the hooks care
    # about (the chain rule doesn't need W itself to require grad for
    # that), but autograd never allocates the ~16 GiB of per-parameter
    # `.grad` buffers a normal `loss.backward()` would -- this test
    # only ever wants activation gradients, never parameter ones.
    param_requires_grad = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in param_requires_grad:
        p.requires_grad_(False)
    model.gradient_checkpointing_enable()
    model.train()
    # the embedding layer's output has requires_grad=False by default
    # (no params upstream of it need gradients for ordinary training);
    # without this, the whole graph has no tensor requiring grad at
    # all once parameters are frozen above, and backward() has
    # nothing to differentiate.
    model.enable_input_require_grads()
    try:
        logits = model(input_ids, use_cache=False).logits[0]
        selected_logits = logits[pos_tensor].float()
        targets = input_ids[0, target_positions]
        loss = torch.nn.functional.cross_entropy(selected_logits, targets)
        loss.backward()
    finally:
        capture.uninstall(model)
        model.gradient_checkpointing_disable()
        model.disable_input_require_grads()
        model.train(was_training)
        for p, orig in param_requires_grad:
            p.requires_grad_(orig)

    rows: list[SensitivityRow] = []
    pos_cpu = pos_tensor.cpu()
    for layer in layers:
        g_full = capture.grads.get(layer)
        if g_full is None:
            grad_norms = [0.0] * len(valid_positions)
        else:
            g = g_full[0, pos_cpu]  # (n_valid, heads, head_dim)
            grad_norms = g.float().flatten(1).norm(dim=-1).tolist()
        for pos, gn in zip(valid_positions, grad_norms, strict=False):
            rows.append(
                SensitivityRow(
                    trace_id=trace.trace_id,
                    dataset=trace.dataset,
                    decode_position=pos - trace.prompt_len,
                    layer=layer,
                    metric="grad_norm",
                    value=float(gn),
                )
            )

    capture.grads.clear()
    torch.cuda.empty_cache()
    return rows


def run_layer_sensitivity_for_trace(
    model,
    trace: GeneratedTrace,
    decode_stride: int,
    layers: list[int],
    budget: int = 1024,
    num_sink: int = 128,
    num_local: int = 128,
) -> pd.DataFrame:
    positions = _decode_log_positions(trace, decode_stride)
    if not positions:
        return pd.DataFrame()

    input_ids = trace.input_ids.to(model.device)
    pos_tensor = torch.tensor(positions, dtype=torch.long)
    with torch.no_grad():
        dense_logits = model(input_ids, use_cache=False).logits[0, pos_tensor, :].float().cpu()
    torch.cuda.empty_cache()

    rows = compute_ablation_kl(
        model, trace, positions, dense_logits, layers, budget, num_sink, num_local
    )
    rows += compute_grad_sensitivity(model, trace, positions, layers)
    return pd.DataFrame([r.__dict__ for r in rows])


def aggregate_layer_sensitivity(df: pd.DataFrame, num_layers: int) -> dict[str, Any]:
    """§5.1.8 outputs: where does sensitivity peak, and are layers 0-1
    sensitive while the last layers are not?"""
    if len(df) == 0:
        return {"n_traces": 0, "n_rows": 0}

    by_layer = (
        df.groupby(["metric", "layer"])["value"]
        .median()
        .reset_index()
        .pivot(index="layer", columns="metric", values="value")
        .reindex(range(num_layers))
    )

    ablation: pd.Series = (
        pd.Series(by_layer["ablation_kl"]) if "ablation_kl" in by_layer else pd.Series(dtype=float)
    )
    grad: pd.Series = (
        pd.Series(by_layer["grad_norm"]) if "grad_norm" in by_layer else pd.Series(dtype=float)
    )

    corr = float(ablation.corr(grad, method="spearman")) if len(ablation) and len(grad) else None

    first_two = list(range(min(2, num_layers)))
    last_n = max(1, num_layers // 6)
    last_layers = list(range(num_layers - last_n, num_layers))
    middle_lo, middle_hi = num_layers // 3, (2 * num_layers) // 3
    middle_layers = list(range(middle_lo, middle_hi))

    def _mean_at(series: pd.Series, idxs: list[int]) -> float | None:
        vals = series.reindex(idxs).dropna()
        return float(vals.mean()) if len(vals) else None

    return {
        "n_traces": int(df["trace_id"].nunique()),
        "n_rows": int(len(df)),
        "num_layers": num_layers,
        "by_layer": by_layer.reset_index().to_dict(orient="records"),
        "spearman_corr_ablation_vs_grad": corr,
        "argmax_layer": {
            "ablation_kl": int(ablation.idxmax()) if len(ablation.dropna()) else None,  # type: ignore[call-overload]
            "grad_norm": int(grad.idxmax()) if len(grad.dropna()) else None,  # type: ignore[call-overload]
        },
        "mean_by_region": {
            "first_two_layers": {
                "ablation_kl": _mean_at(ablation, first_two),
                "grad_norm": _mean_at(grad, first_two),
            },
            "middle_third_layers": {
                "ablation_kl": _mean_at(ablation, middle_layers),
                "grad_norm": _mean_at(grad, middle_layers),
            },
            "last_sixth_layers": {
                "ablation_kl": _mean_at(ablation, last_layers),
                "grad_norm": _mean_at(grad, last_layers),
            },
        },
    }


def run_layer_sensitivity_job(config_path: Path, run_dir: Path) -> dict[str, Any]:
    """Resumable job driver mirroring `oracle_sufficiency.py`'s."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = yaml.safe_load(config_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(exist_ok=True)
    completed_path = run_dir / "completed.json"
    completed: dict[str, str] = (
        json.loads(completed_path.read_text()) if completed_path.exists() else {}
    )

    timer = RunTimer()
    with timer.stage("load_model"):
        tokenizer = AutoTokenizer.from_pretrained(config["model_hf_id"])
        model = AutoModelForCausalLM.from_pretrained(
            config["model_hf_id"], torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")  # type: ignore[assignment]
        model.eval()

    num_layers = model.config.num_hidden_layers
    layers = list(range(num_layers))

    with timer.stage("build_items"):
        items = _build_items(config)

    with timer.stage("generate_and_analyze"):
        for trace_id, dataset, prompt in items:
            if trace_id in completed:
                continue
            trace = generate_trace(
                model,
                tokenizer,
                prompt,
                trace_id=trace_id,
                dataset=dataset,
                max_new_tokens=config["max_new_tokens"],
            )
            df = run_layer_sensitivity_for_trace(
                model,
                trace,
                decode_stride=config["decode_stride"],
                layers=layers,
                budget=config["budget"],
                num_sink=config["num_sink"],
                num_local=config["num_local"],
            )
            df.to_parquet(raw_dir / f"{trace_id}.parquet")
            completed[trace_id] = dataset
            completed_path.write_text(json.dumps(completed, indent=2))
            print(f"  [{trace_id}] done ({dataset}), total_len={trace.total_len}", flush=True)

    with timer.stage("aggregate"):
        all_dfs = [pd.read_parquet(p) for p in sorted(raw_dir.glob("*.parquet"))]
        full = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
        agg = aggregate_layer_sensitivity(full, num_layers)
        (run_dir / "aggregate.json").write_text(json.dumps(agg, indent=2, default=str))

    write_run_json(run_dir, config, timer)
    return agg
