"""Model loading for teacher-forced capture (HF transformers, not vLLM).

vLLM is used only for trace *generation* (see docs/decisions.md); capture
always goes through transformers so the AttentionInterface hook works.
"""

from __future__ import annotations

from typing import cast

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from sparsesel.config import ModelConfig


def load_model_and_tokenizer(
    config: ModelConfig,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    tokenizer = AutoTokenizer.from_pretrained(config.hf_id, revision=config.revision)
    model = cast(
        PreTrainedModel,
        AutoModelForCausalLM.from_pretrained(
            config.hf_id,
            revision=config.revision,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        ),
    )
    model = cast(PreTrainedModel, model.to(device))  # type: ignore[arg-type]
    model.eval()
    return model, tokenizer
