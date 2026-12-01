import pytest
from fastapi.testclient import TestClient

from app.config import load_settings
from app.main import create_app

BODY = {"model": "mock-cheap", "messages": [{"role": "user", "content": "What is the capital of France?"}]}


@pytest.fixture
def make_client():
    """Build a TestClient from an env dict; the mock provider needs no API key."""

    def _make(**env):
        env = {"PRICING_FILE": "config/pricing.yaml", **env}
        return TestClient(create_app(settings=load_settings(env), env=env))

    return _make
