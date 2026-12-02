import pytest
from pydantic import ValidationError

from app.config import load_pricing
from app.routing.profiles import DEFAULT_TIERS, ProfileBook, ProfileFile, load_profiles

PRICING = load_pricing("config/pricing.yaml")


def test_priors_default_to_the_models_tier():
    book = ProfileBook(PRICING)
    assert book.prior("gpt-4o-mini", "hard").quality == 0.60 and book.prior("gpt-4o", "hard").quality == 0.88
    assert book.prior("gpt-4o-mini", "easy").out_tokens == 350


def test_all_is_the_mean_of_easy_and_hard():
    book = ProfileBook(PRICING)
    easy, hard, both = (book.prior("gpt-4o", c) for c in ("easy", "hard", "all"))
    assert both.quality == pytest.approx((easy.quality + hard.quality) / 2)
    assert both.latency_ms == pytest.approx((easy.latency_ms + hard.latency_ms) / 2)
    assert both.out_tokens == pytest.approx((easy.out_tokens + hard.out_tokens) / 2)


def test_file_overrides_the_tier_and_then_the_single_model():
    file = ProfileFile.model_validate({"tiers": {"cheap": {"quality": {"hard": 0.7}}},
                                       "models": {"gpt-4o-mini": {"latency_ms": {"easy": 900}}}})
    book = ProfileBook(PRICING, file)
    assert book.prior("gpt-4o-mini", "hard").quality == 0.7           # tier override reaches every cheap model
    assert book.prior("claude-haiku-4-5", "hard").quality == 0.7
    assert book.prior("gpt-4o-mini", "easy").quality == 0.92          # fields the file leaves out keep the default
    assert book.prior("gpt-4o-mini", "easy").latency_ms == 900        # model override
    assert book.prior("claude-haiku-4-5", "easy").latency_ms == 1500  # ...does not leak to other models


def test_a_profile_for_an_unpriced_model_is_rejected():
    file = ProfileFile.model_validate({"models": {"gpt-99": {"quality": {"easy": 0.5}}}})
    with pytest.raises(ValueError, match="gpt-99"):
        ProfileBook(PRICING, file)


@pytest.mark.parametrize("bad", [
    {"models": {"gpt-4o": {"quality": {"easy": 1.5}}}},        # quality above 1
    {"models": {"gpt-4o": {"latency_ms": {"easy": -1}}}},      # negative latency
    {"models": {"gpt-4o": {"quality": {"medium": 0.5}}}},      # only easy and hard exist
    {"models": {"gpt-4o": {"speed": {"easy": 1}}}},            # unknown metric
    {"tiers": {"medium": {}}},                                 # unknown tier
])
def test_invalid_profile_files_are_rejected(bad):
    with pytest.raises(ValidationError):
        ProfileFile.model_validate(bad)


def test_missing_file_means_the_defaults(tmp_path):
    book = load_profiles(tmp_path / "absent.yaml", PRICING)
    assert book.prior("gpt-4o", "hard").quality == DEFAULT_TIERS["strong"]["quality"]["hard"]
    assert load_profiles(None, PRICING).has("gpt-4o")


def test_shipped_profiles_cover_every_priced_model_and_keep_their_documented_overrides():
    book = load_profiles("config/model_profiles.yaml", PRICING)
    assert all(book.has(name) for name in PRICING.models)
    assert book.prior("openai/gpt-oss-20b", "easy").out_tokens == 900      # reasoning models bill hidden thinking tokens
    assert book.prior("gpt-4o", "hard").quality > book.prior("gpt-4o-mini", "hard").quality
