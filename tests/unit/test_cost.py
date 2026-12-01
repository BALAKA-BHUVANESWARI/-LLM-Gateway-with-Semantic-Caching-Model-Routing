import pytest

from app.config import load_pricing
from app.services.cost import calculate_cost


def test_cost_from_pricing_file():
    info = load_pricing("config/pricing.yaml").models["gpt-4o-mini"]
    c = calculate_cost(info, 1000, 500)
    assert c.input_usd == pytest.approx(0.00015)
    assert c.output_usd == pytest.approx(0.0003)
    assert c.total_usd == pytest.approx(0.00045)
    assert not c.simulated


def test_mock_models_are_flagged_simulated():
    assert load_pricing("config/pricing.yaml").models["mock-strong"].simulated
