"""Cost calculation from the pricing table (config/pricing.yaml)."""
from __future__ import annotations

from dataclasses import dataclass

from ..config import ModelInfo


@dataclass
class Cost:
    input_usd: float
    output_usd: float
    total_usd: float
    simulated: bool  # True for mock models: never real billing


def calculate_cost(info: ModelInfo, input_tokens: int, output_tokens: int) -> Cost:
    input_usd = input_tokens * info.input_per_1m / 1_000_000
    output_usd = output_tokens * info.output_per_1m / 1_000_000
    return Cost(input_usd, output_usd, input_usd + output_usd, info.simulated)
