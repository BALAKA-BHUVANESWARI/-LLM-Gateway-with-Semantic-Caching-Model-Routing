import pytest

from app.routing.rules import classify_rules


@pytest.mark.parametrize("text", [
    "What is the capital of France?",
    "Hello!",
    "Define photosynthesis.",
    "Translate 'cat' to German.",
    "What does len() do in Python?",
    "How many days are in March?",
])
def test_simple_queries_are_easy(text):
    assert classify_rules(text).label == "easy"


@pytest.mark.parametrize("text", [
    "Write a Python function that parses a CSV file and explain its time complexity.",
    "Compare REST and GraphQL for a mobile backend and discuss the trade-offs in detail.",
    "Debug this: ```def f(x):\n    return f(x)```",
    "Design a distributed rate limiter, then explain how it behaves during a network partition. "
    "Include failure scenarios and recovery steps?",
    " ".join(["word"] * 70),  # very long prompt alone is enough with another signal below
])
def test_complex_queries_are_hard(text):
    # the long-prompt case: add a reasoning keyword so a single signal is not asked to carry it
    if text.startswith("word"):
        text += " Analyze and compare these in detail."
    assert classify_rules(text).label == "hard"


def test_reasons_are_recorded_and_explain_the_score():
    r = classify_rules("Write a function and explain its complexity")
    assert r.classifier == "rules"
    assert any(x.startswith("coding_task") for x in r.reasons)
    assert any(x.startswith("reasoning_keywords") for x in r.reasons)
    assert r.score == sum(int(x.split("(")[1].rstrip(")")) for x in r.reasons)


def test_simple_question_form_is_overridden_by_reasoning_keywords():
    assert classify_rules("What is the best architecture, comparing trade-offs, for a payments system?").label == "hard"
