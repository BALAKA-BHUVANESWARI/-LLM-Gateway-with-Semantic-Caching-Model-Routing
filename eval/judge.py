"""LLM-as-a-judge command line. The judge itself lives in app/quality/judge.py (the gateway uses it live too);
this module keeps `python -m eval.judge` and `from eval import judge` working.

    python -m eval.judge --calibrate --model openai/gpt-oss-120b     # needs the provider's API key in the environment

`eval/datasets/judge_calibration.jsonl` ships with assistant-assigned scores (human_reviewed=false): do not trust its agreement
numbers. Produce real human labels with `python -m eval.human_review` and calibrate against those instead.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from app.config import load_pricing, load_settings
from app.providers import build_providers
from app.quality.judge import (  # noqa: F401  (re-exported: tests and tools import these from eval.judge)
    CRITERIA, RETRYABLE, RUBRIC_VERSION, SYSTEM, Judge, JudgeBudget, JudgeResult, VerdictCache, agreement, build_prompt,
    calibrate, mean_score, parse_scores, verdict_key,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true", required=True)
    ap.add_argument("--model", required=True, help="a model from config/pricing.yaml whose provider key is set")
    ap.add_argument("--data", type=Path, default=Path("eval/datasets/judge_calibration.jsonl"))
    a = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    pricing = load_pricing("config/pricing.yaml")
    providers = build_providers(load_settings({}), os.environ)
    provider = providers.get(pricing.models[a.model].provider)
    if provider is None:
        raise SystemExit(f"provider for {a.model} is not configured (API key env var missing)")
    print(json.dumps(asyncio.run(calibrate(Judge(provider, a.model, pricing), a.data)), indent=2))


if __name__ == "__main__":
    main()
