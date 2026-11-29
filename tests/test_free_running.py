"""Tests for test 1.2b's free-running confirmation (§5.1.2b).

CPU-only unit tests for scoring and the non-inferiority bootstrap,
plus a GPU pilot test for `run_oracle_stage`'s resumable batched loop.
"""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from sparsesel.analysis.phase1.free_running import (
    paired_bootstrap_noninferiority,
    score_dataframe,
)


def test_score_dataframe_aime_and_gpqa():
    df = pd.DataFrame(
        {
            "completion_text": ["\\boxed{42}", "The answer is B.", "\\boxed{7}"],
            "answer": ["42", "B", "8"],
            "dataset": ["aime", "gpqa", "aime"],
        }
    )
    scored = score_dataframe(df)
    assert scored["correct"].tolist() == [True, True, False]


def test_score_dataframe_truncated_completion_is_never_correct():
    """A fallback-extracted number from an unfinished derivation must
    not count as correct, even if it happens to match -- this is
    exactly the scenario that silently "scored" 8/240 real dense
    completions correct before max_new_tokens was fixed (see
    docs/decisions.md)."""
    df = pd.DataFrame(
        {
            "completion_text": ["...so far I have computed 42 and will continue..."],
            "answer": ["42"],
            "dataset": ["aime"],
            "finish_reason": ["length"],
        }
    )
    scored = score_dataframe(df)
    assert scored["correct"].tolist() == [False]


def test_score_dataframe_hit_eos_false_is_never_correct():
    df = pd.DataFrame(
        {
            "completion_text": ["\\boxed{42}"],
            "answer": ["42"],
            "dataset": ["aime"],
            "hit_eos": [False],
        }
    )
    scored = score_dataframe(df)
    assert scored["correct"].tolist() == [False]


def test_paired_bootstrap_noninferiority_identical_distributions():
    rng_rows = []
    for pid in [f"p{i}" for i in range(20)]:
        for s in range(3):
            correct = (hash((pid, s)) % 3) != 0  # arbitrary but deterministic
            rng_rows.append({"problem_id": pid, "correct": correct})
    sparse_df = pd.DataFrame(rng_rows)
    dense_df = pd.DataFrame(rng_rows)  # identical -> diff should be ~0, clearly non-inferior

    result = paired_bootstrap_noninferiority(sparse_df, dense_df, margin=-0.05, n_boot=200)
    assert result.diff == pytest.approx(0.0, abs=1e-9)
    assert result.non_inferior
    assert result.n_problems == 20


def test_paired_bootstrap_noninferiority_large_gap_is_inferior():
    sparse_rows = [{"problem_id": f"p{i}", "correct": False} for i in range(20)]
    dense_rows = [{"problem_id": f"p{i}", "correct": True} for i in range(20)]
    sparse_df = pd.DataFrame(sparse_rows)
    dense_df = pd.DataFrame(dense_rows)

    result = paired_bootstrap_noninferiority(sparse_df, dense_df, margin=-0.05, n_boot=200)
    assert result.diff == pytest.approx(-1.0, abs=1e-9)
    assert not result.non_inferior
    assert result.diff_ci95[1] < -0.05


def test_paired_bootstrap_noninferiority_uses_only_common_problems():
    sparse_df = pd.DataFrame({"problem_id": ["a", "b", "c"], "correct": [True, True, False]})
    dense_df = pd.DataFrame({"problem_id": ["a", "b"], "correct": [True, False]})
    result = paired_bootstrap_noninferiority(sparse_df, dense_df, n_boot=100)
    assert result.n_problems == 2


QWEN3_1_7B = "Qwen/Qwen3-1.7B"


@pytest.fixture(scope="module")
def qwen_model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(QWEN3_1_7B)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN3_1_7B, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model = model.to("cuda")  # type: ignore[assignment]
    model.eval()
    return model, tok


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA for a realistic model forward pass"
)
def test_run_oracle_stage_pilot_is_resumable(qwen_model_and_tokenizer, tmp_path):
    from sparsesel.analysis.phase1.free_running import run_oracle_stage
    from sparsesel.analysis.phase1.oracle_mask import OracleMaskConfig

    model, tokenizer = qwen_model_and_tokenizer
    items = [
        {"problem_id": "p0", "dataset": "aime", "prompt": "What is 2 + 2?", "answer": "4"},
        {"problem_id": "p1", "dataset": "aime", "prompt": "What is 3 + 5?", "answer": "8"},
    ]
    cfg = OracleMaskConfig(rule="topk", budget=16, num_sink=4, num_local=4)

    df = run_oracle_stage(
        model,
        tokenizer,
        items,
        num_samples=2,
        oracle_config=cfg,
        run_dir=tmp_path,
        stage_name="pilot",
        max_new_tokens=8,
        batch_size=4,
    )
    assert len(df) == 4  # 2 items x 2 samples
    # batch_size=4 > len(items)=2, so this necessarily exercises the
    # mixed-sample_index-wave path (both p0 and p1 x both samples fit
    # in one wave) -- every row's answer must match its own
    # problem_id, not get cross-attributed to the other item (the
    # real bug this regression test caught: a zip-order mismatch
    # silently paired each generated sample with the *previous*
    # item's prompt/answer in a mixed wave).
    expected_answer = {"p0": "4", "p1": "8"}
    for _, row in df.iterrows():
        assert row["answer"] == expected_answer[str(row["problem_id"])]
    # exactly 2 rows per problem_id (sample_index 0 and 1), and every
    # (problem_id, sample_index) pair appears exactly once -- the bug
    # produced duplicate (problem_id, sample_index) pairs instead.
    pair_counts = df.groupby(["problem_id", "sample_index"]).size()
    assert (pair_counts == 1).all()
    assert len(pair_counts) == 4

    # rerun: everything already completed, should return the same rows
    # without regenerating (and without erroring on an empty wave list).
    df2 = run_oracle_stage(
        model,
        tokenizer,
        items,
        num_samples=2,
        oracle_config=cfg,
        run_dir=tmp_path,
        stage_name="pilot",
        max_new_tokens=8,
        batch_size=4,
    )
    assert len(df2) == len(df)
