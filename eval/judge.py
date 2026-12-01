"""LLM-as-a-judge: score answers 1-5 on correctness, relevance, completeness, instruction following.

The judge sees the question, an optional reference answer, an optional baseline answer (context only: it is NOT
assumed correct) and the candidate answer. Judge reliability is checked against a small human-scored set:

    python -m eval.judge --calibrate --model openai/gpt-oss-120b     # needs the provider's API key in the environment

`eval/datasets/judge_calibration.jsonl` ships with assistant-assigned scores (human_reviewed=false): replace them with
your own scores and set human_reviewed=true before trusting the agreement numbers.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from app.config import load_pricing, load_settings
from app.errors import ProviderError
from app.providers import build_providers
from app.schemas.chat import ChatCompletionRequest
from app.services.cost import calculate_cost

CRITERIA = ["correctness", "relevance", "completeness", "instruction_following"]
SYSTEM = (
    "You are a strict, impartial grader. Score the CANDIDATE answer from 1 (very poor) to 5 (excellent) on: "
    "correctness (factually/logically right; use the reference if given), relevance (addresses the question), "
    "completeness (covers what was asked), instruction_following (respects format/length/constraints in the question). "
    "The baseline answer, if shown, is only context and may itself be wrong. "
    'Reply with ONLY a JSON object like {"correctness":4,"relevance":5,"completeness":3,"instruction_following":5}.'
)


@dataclass
class JudgeResult:
    scores: dict[str, int] | None   # None if the judge output could not be parsed
    cost_usd: float
    raw: str


def parse_scores(text: str) -> dict[str, int] | None:
    m = re.search(r"\{[^{}]*\}", text, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        scores = {k: int(data[k]) for k in CRITERIA}
    except (ValueError, KeyError, TypeError):
        return None
    return scores if all(1 <= v <= 5 for v in scores.values()) else None


def build_prompt(question: str, answer: str, reference: str | None = None, baseline: str | None = None) -> str:
    parts = [f"QUESTION:\n{question}"]
    if reference:
        parts.append(f"REFERENCE ANSWER (trusted):\n{reference}")
    if baseline is not None:
        parts.append(f"BASELINE ANSWER (context only, may be wrong):\n{baseline}")
    parts.append(f"CANDIDATE ANSWER (score this one):\n{answer}")
    return "\n\n".join(parts)


RETRYABLE = {"rate_limit", "timeout", "unavailable", "invalid_response"}


class Judge:
    def __init__(self, provider, model: str, pricing, sleep=asyncio.sleep) -> None:
        self.provider, self.model, self.info = provider, model, pricing.models[model]
        self.sleep = sleep

    async def _complete(self, req):
        """Provider call that waits out rate limits (honouring Retry-After) instead of failing the whole benchmark."""
        for attempt in range(1, 7):
            try:
                return await self.provider.complete(req, self.model)
            except ProviderError as exc:
                if exc.kind not in RETRYABLE or attempt == 6:
                    raise
                wait = exc.retry_after if exc.retry_after is not None else min(2 ** attempt, 30)
                await self.sleep(min(wait, 60) + 0.5)

    async def score(self, question: str, answer: str, reference: str | None = None, baseline: str | None = None) -> JudgeResult:
        req = ChatCompletionRequest(
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": build_prompt(question, answer, reference, baseline)}],
            temperature=0, max_tokens=1500,  # reasoning models spend tokens thinking before the JSON
        )
        cost, raw = 0.0, ""
        for _ in range(2):  # one retry if the output is not valid JSON
            try:
                c = await self._complete(req)
            except ProviderError as exc:   # an unscored answer is reported as unscored, never as a score
                return JudgeResult(None, cost, f"provider error: {exc.kind}")
            cost += calculate_cost(self.info, c.prompt_tokens, c.completion_tokens).total_usd
            raw = c.content
            scores = parse_scores(raw)
            if scores:
                return JudgeResult(scores, cost, raw)
        return JudgeResult(None, cost, raw)


def mean_score(scores: dict[str, int]) -> float:
    return sum(scores.values()) / len(scores)


def agreement(judge: list[dict[str, int]], human: list[dict[str, int]]) -> dict:
    """Judge-vs-human agreement per criterion: mean absolute error, share within +-1, Spearman rank correlation."""
    from scipy.stats import spearmanr

    out = {}
    for c in CRITERIA:
        j, h = [x[c] for x in judge], [x[c] for x in human]
        errs = [abs(a - b) for a, b in zip(j, h)]
        rho = spearmanr(j, h).statistic if len(set(j)) > 1 and len(set(h)) > 1 else None
        out[c] = {"mae": round(sum(errs) / len(errs), 3), "within_1": round(sum(e <= 1 for e in errs) / len(errs), 3),
                  "spearman": None if rho is None else round(float(rho), 3)}
    return out


async def calibrate(judge: Judge, path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    judged, humans, cost, failed = [], [], 0.0, 0
    for r in rows:
        res = await judge.score(r["question"], r["answer"], r.get("reference"))
        cost += res.cost_usd
        if res.scores is None:
            failed += 1
            continue
        judged.append(res.scores)
        humans.append(r["human"])
    return {"items": len(rows), "unparseable": failed, "human_reviewed": all(r["human_reviewed"] for r in rows),
            "judge_cost_usd": cost, "agreement": agreement(judged, humans) if judged else None}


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
