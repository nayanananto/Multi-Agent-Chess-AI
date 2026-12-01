"""TOML configuration loading for reproducible council runs."""

from __future__ import annotations
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from typing import Literal
from pydantic import BaseModel, Field


class CouncilSettings(BaseModel):
    provider: str = "openai"
    max_candidates_per_agent: int = Field(default=2, ge=1, le=5)
    quorum: int = Field(default=4, ge=2, le=6)
    max_workers: int = Field(default=6, ge=1, le=12)
    enable_communication: bool = True
    min_relation_strength: float = Field(default=1.0, ge=0.0)
    max_messages_per_agent: int = Field(default=3, ge=0, le=12)
    message_influence: float = Field(default=0.12, ge=0.0, le=0.5)
    enable_tactical_safety_net: bool = True
    max_tactical_safety_candidates: int = Field(default=3, ge=0, le=12)
    deterministic_verifier: Literal[True] = True


class LLMSettings(BaseModel):
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=2048, ge=128)
    max_retries: int = Field(default=3, ge=0, le=10)
    timeout_seconds: float = Field(default=300.0, gt=0.0)
    reasoning_effort: Literal["none", "low", "medium", "high"] = "none"


class StockfishSettings(BaseModel):
    enabled: bool = False
    binary: str = ""
    depth: int = Field(default=14, ge=1, le=40)
    hash_mb: int = Field(default=128, ge=16)
    threads: int = Field(default=1, ge=1)


class AppConfig(BaseModel):
    council: CouncilSettings = Field(default_factory=CouncilSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    stockfish: StockfishSettings = Field(default_factory=StockfishSettings)


def load_config(path: str | Path | None = None) -> AppConfig:
    if path is None:
        return AppConfig()
    source = Path(path)
    return AppConfig.model_validate(tomllib.loads(source.read_text(encoding="utf-8")))
