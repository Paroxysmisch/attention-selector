"""Correctness tests for the attention-capture backend (§4.2).

These tests load the real Qwen3-1.7B model and require GPU + network
access to Hugging Face (first run downloads weights). They are skipped
automatically if CUDA is unavailable.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for a realistic capture test"
)

QWEN3_1_7B = "Qwen/Qwen3-1.7B"


@pytest.fixture(scope="module")
def qwen_model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(QWEN3_1_7B)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN3_1_7B, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model = model.to("cuda")  # type: ignore[assignment]
    model.eval()
    return model, tokenizer


def test_recomputed_attention_matches_model_output(qwen_model_and_tokenizer):
    """Recompute captured layer's attention output via naive fp32 softmax
    and compare to the model's own SDPA output (§4.2 required test)."""
    from sparsesel.capture.attention_capture import AttentionCapture

    model, tokenizer = qwen_model_and_tokenizer
    num_layers = model.config.num_hidden_layers
    layers_to_capture = {0, num_layers // 2, num_layers - 1}

    cap = AttentionCapture(layers_to_capture=layers_to_capture)
    cap.install(model)
    try:
        text = "The quick brown fox jumps over the lazy dog and keeps running."
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            model(**inputs)
    finally:
        cap.uninstall(model)

    assert set(cap.layer_captures.keys()) == layers_to_capture

    for layer_idx, captures in cap.layer_captures.items():
        assert len(captures) == 1
        c = captures[0]
        n_kv_groups = c.num_key_value_groups

        q = c.query.float()
        k = c.key.float()
        v = c.value.float()
        if n_kv_groups > 1:
            k = k.repeat_interleave(n_kv_groups, dim=1)
            v = v.repeat_interleave(n_kv_groups, dim=1)

        seq_len = q.shape[2]
        kv_len = k.shape[2]
        scale = 1.0 / (q.shape[-1] ** 0.5)
        scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale

        causal_mask = torch.full(
            (seq_len, kv_len), float("-inf"), device=q.device, dtype=torch.float32
        )
        offset = kv_len - seq_len
        causal_mask = torch.triu(causal_mask, diagonal=offset + 1)
        scores = scores + causal_mask

        attn_weights = torch.softmax(scores, dim=-1)
        naive_output = torch.einsum("bhqk,bhkd->bhqd", attn_weights, v)
        naive_output = naive_output.transpose(1, 2)  # (batch, seq, heads, head_dim)

        model_output = c.attn_output.float()

        abs_diff = (naive_output - model_output).abs()
        # Combined (atol + rtol * |ref|) tolerance, as in torch.allclose: a
        # plain relative error blows up near-zero outputs even when the
        # absolute error is bf16-level noise.
        atol, rtol = 1e-2, 0.05
        within_tol = abs_diff <= atol + rtol * model_output.abs()
        frac_within_tol = within_tol.float().mean().item()
        max_abs_err = abs_diff.max().item()
        mean_abs_err = abs_diff.mean().item()

        assert frac_within_tol > 0.99, (
            f"layer {layer_idx}: only {frac_within_tol:.4f} of entries within "
            f"tol (atol={atol}, rtol={rtol}); max_abs_err={max_abs_err}, "
            f"mean_abs_err={mean_abs_err}"
        )


def test_teacher_forced_logprobs_match_generation(qwen_model_and_tokenizer):
    """Teacher-forced logprobs of generated tokens match those from
    generation, within tolerance (§4.2 required test)."""
    model, tokenizer = qwen_model_and_tokenizer
    prompt = "Write one short sentence about the ocean."
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        gen_out = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
    generated_ids = gen_out.sequences[0, inputs["input_ids"].shape[1] :]
    gen_logprobs = []
    for step, score in enumerate(gen_out.scores):
        logprob = torch.log_softmax(score[0].float(), dim=-1)[generated_ids[step]]
        gen_logprobs.append(logprob.item())

    full_ids = gen_out.sequences
    with torch.no_grad():
        tf_out = model(full_ids)
    prompt_len = inputs["input_ids"].shape[1]
    tf_logits = tf_out.logits[0, prompt_len - 1 : -1].float()
    tf_logprobs = torch.log_softmax(tf_logits, dim=-1)
    tf_selected = tf_logprobs[torch.arange(len(generated_ids)), generated_ids].tolist()

    for i, (g, t) in enumerate(zip(gen_logprobs, tf_selected, strict=True)):
        assert abs(g - t) < 0.05, f"token {i}: generation={g:.4f} teacher-forced={t:.4f}"
