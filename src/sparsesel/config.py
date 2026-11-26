"""Pydantic models for configs/*.yaml. No hard-coded paths or magic numbers
elsewhere — every tunable lives in one of these files."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class SamplingConfig(BaseModel):
    temperature: float
    top_p: float
    top_k: int | None = None
    max_new_tokens: int = 32768


class ModelConfig(BaseModel):
    role: str
    hf_id: str
    revision: str = "main"
    gated: bool = False
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    thinking_mode: bool = False
    sampling: SamplingConfig


class ModelsConfig(BaseModel):
    models: dict[str, ModelConfig]


def load_models_config(path: Path) -> ModelsConfig:
    raw = yaml.safe_load(path.read_text())
    return ModelsConfig.model_validate(raw)


class DatasetConfig(BaseModel):
    name: str
    num_items: int
    approx_tokens: int = Field(description="Approximate prompt+generation token budget")


class CaptureConfig(BaseModel):
    model: ModelConfig
    layers_sampled: int = 8
    datasets: list[DatasetConfig]
