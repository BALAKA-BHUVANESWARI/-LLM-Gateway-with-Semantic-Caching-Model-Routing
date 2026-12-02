"""Prior beliefs about each model (quality, latency, output length) for the scored routing engine.

Priors answer "what do we expect before we have measured anything?". Live statistics (app/routing/stats.py)
blend into them as requests flow. They are assumptions, not measurements, and are documented as such in
config/model_profiles.yaml.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from ..config import Pricing

COMPLEXITIES = ("easy", "hard")


@dataclass(frozen=True)
class Prior:
    quality: float        # 0..1: assumed share of answers that are good enough
    latency_ms: float     # typical (median) request latency
    out_tokens: float     # typical billed output tokens per answer


def _by_complexity(values: dict[str, float], label: str, *, unit_interval: bool = False) -> dict[str, float]:
    bad = set(values) - set(COMPLEXITIES)
    if bad:
        raise ValueError(f"{label}: unknown complexity {sorted(bad)}; use easy and hard")
    for k, v in values.items():
        if v < 0 or (unit_interval and v > 1):
            raise ValueError(f"{label}.{k}={v} is out of range" + (" (must be 0..1)" if unit_interval else " (must be >= 0)"))
    return values


class _Metrics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    quality: dict[str, float] = {}
    latency_ms: dict[str, float] = {}
    output_tokens: dict[str, float] = {}

    @field_validator("quality")
    @classmethod
    def _q(cls, v):
        return _by_complexity(v, "quality", unit_interval=True)

    @field_validator("latency_ms")
    @classmethod
    def _l(cls, v):
        return _by_complexity(v, "latency_ms")

    @field_validator("output_tokens")
    @classmethod
    def _o(cls, v):
        return _by_complexity(v, "output_tokens")


class ProfileFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tiers: dict[Literal["cheap", "strong"], _Metrics] = {}
    models: dict[str, _Metrics] = {}


# Used when no profiles file exists, and to fill anything the file leaves out.
DEFAULT_TIERS: dict[str, dict[str, dict[str, float]]] = {
    "cheap": {"quality": {"easy": 0.92, "hard": 0.60}, "latency_ms": {"easy": 1500, "hard": 3500},
              "output_tokens": {"easy": 350, "hard": 900}},
    "strong": {"quality": {"easy": 0.95, "hard": 0.88}, "latency_ms": {"easy": 2500, "hard": 6000},
               "output_tokens": {"easy": 450, "hard": 1200}},
}


class ProfileBook:
    """Resolved priors per model and complexity ("easy" | "hard" | "all" = the mean of the two)."""

    def __init__(self, pricing: Pricing, file: ProfileFile | None = None) -> None:
        file = file or ProfileFile()
        unknown = sorted(set(file.models) - set(pricing.models))
        if unknown:
            raise ValueError(f"model profiles name models that are not in the pricing file: {unknown}")
        self._priors: dict[tuple[str, str], Prior] = {}
        for name, info in pricing.models.items():
            merged = {m: dict(v) for m, v in DEFAULT_TIERS[info.tier].items()}
            for source in (file.tiers.get(info.tier), file.models.get(name)):
                if source is not None:
                    for metric in merged:
                        merged[metric].update(getattr(source, metric))
            for c in COMPLEXITIES:
                self._priors[(name, c)] = Prior(merged["quality"][c], merged["latency_ms"][c], merged["output_tokens"][c])

    def prior(self, model: str, complexity: str) -> Prior:
        if complexity in COMPLEXITIES:
            return self._priors[(model, complexity)]
        e, h = self._priors[(model, "easy")], self._priors[(model, "hard")]
        return Prior((e.quality + h.quality) / 2, (e.latency_ms + h.latency_ms) / 2, (e.out_tokens + h.out_tokens) / 2)

    def has(self, model: str) -> bool:
        return (model, "easy") in self._priors


def load_profiles(path: Path | str | None, pricing: Pricing) -> ProfileBook:
    p = Path(path) if path else None
    if p is None or not p.exists():
        return ProfileBook(pricing)
    return ProfileBook(pricing, ProfileFile.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")) or {}))
