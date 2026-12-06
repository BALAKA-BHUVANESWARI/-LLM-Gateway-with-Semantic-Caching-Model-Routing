"""Quality-measurement settings: config/quality.yaml, with QUALITY_* environment overrides."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

import yaml
from pydantic import BaseModel, ConfigDict, Field


class QualityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False                      # master switch: judging costs tokens and sends text to the judge model's provider
    judge_model: str | None = None             # a model from config/pricing.yaml whose provider is configured
    sample_rate: float = Field(default=0.0, ge=0, le=1)         # share of eligible routed answers that are judged
    cache_audit_rate: float = Field(default=0.0, ge=0, le=1)    # share of semantic cache hits that are audited
    teams: list[str] = Field(default_factory=list)              # only these teams' traffic is judged; empty = every team
    feed_router: bool = True                   # measured adequacy feeds the routing engine's quality estimates
    adequate_at: float = Field(default=4.0, ge=1, le=5)         # correctness AND relevance must both reach this
    max_judge_tokens_per_day: int | None = Field(default=50_000, ge=1)   # rolling 24 h cap; null = unlimited (explicitly)
    min_interval_s: float = Field(default=2.0, ge=0)            # judge calls are spaced at least this far apart
    max_queue: int = Field(default=50, ge=1)                    # waiting jobs; beyond this new samples are dropped
    max_chars: int = Field(default=4000, ge=200)                # question / answer text shown to the judge, each
    seed: int | None = None                                     # sampling randomness (tests)


def _flag(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def load_quality(path: Path | str, env: Mapping[str, str] | None = None) -> QualityConfig:
    env = os.environ if env is None else env
    p = Path(path)
    data = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else {}
    if env.get("QUALITY_ENABLED"):
        data["enabled"] = _flag(env["QUALITY_ENABLED"])
    if env.get("QUALITY_JUDGE_MODEL"):
        data["judge_model"] = env["QUALITY_JUDGE_MODEL"].strip()
    if env.get("QUALITY_SAMPLE_RATE"):
        data["sample_rate"] = float(env["QUALITY_SAMPLE_RATE"])
    if env.get("QUALITY_CACHE_AUDIT_RATE"):
        data["cache_audit_rate"] = float(env["QUALITY_CACHE_AUDIT_RATE"])
    if env.get("QUALITY_MAX_JUDGE_TOKENS_PER_DAY"):
        raw = env["QUALITY_MAX_JUDGE_TOKENS_PER_DAY"].strip().lower()
        data["max_judge_tokens_per_day"] = None if raw in ("none", "unlimited", "null") else int(raw)
    if env.get("QUALITY_TEAMS"):
        data["teams"] = [t.strip() for t in env["QUALITY_TEAMS"].split(",") if t.strip()]
    return QualityConfig.model_validate(data)
