"""Pure cache logic: eligibility, normalization, hashing and semantic safety guards."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass

from ..config import CacheSettings
from ..schemas.chat import ChatCompletionRequest

# ---- eligibility ---------------------------------------------------------------------
_SENSITIVE = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.-]+"                                   # email
    r"|\+?\d[\d\s().-]{8,}\d"                                     # phone / long digit runs
    r"|\b\d{3}-\d{2}-\d{4}\b"                                     # SSN-like
    r"|sk-[A-Za-z0-9]{10,}|AKIA[0-9A-Z]{16}|Bearer\s+\S{10,}"     # API keys / tokens
    r"|-----BEGIN [A-Z ]*PRIVATE KEY"
    r"|\b(password|passcode|passphrase|otp|ssn|social security|credit card|account number|api[_ -]?key|secret key)\b"
    r"|\bmy (account|order|balance|address|salary|medical|diagnosis|invoice|booking|login|card)\b",
    re.I,
)
_TIME_SENSITIVE = re.compile(
    r"\b(today|tonight|tomorrow|yesterday|now|currently|current|latest|recent|recently|newest|"
    r"this (morning|afternoon|evening|week|month|year)|right now|at the moment|weather|news|"
    r"stock price|breaking|trending|as of)\b",
    re.I,
)


@dataclass
class Eligibility:
    exact: bool
    semantic: bool
    reason: str  # "ok" or why caching is skipped / limited


def looks_sensitive(text: str) -> bool:
    """Emails, phone numbers, keys, 'password'... : text that must not be cached or sent to a third party (e.g. the judge)."""
    return bool(_SENSITIVE.search(text))


def check_eligibility(request: ChatCompletionRequest, cfg: CacheSettings) -> Eligibility:
    """Conservative: when unsure, do not cache. Streaming and anything involving tools are never cached: a
    cached answer cannot replay a stream's chunking, and a tool call is an action request whose result
    depends on the caller's tools and live state, not a stable question-answer pair."""
    if request.stream:
        return Eligibility(False, False, "streaming")
    if request.tools or any(m.role == "tool" or m.tool_calls for m in request.messages):
        return Eligibility(False, False, "tools")
    if request.temperature is None or request.temperature > cfg.max_temperature:
        return Eligibility(False, False, "temperature_not_low")
    text = "\n".join(m.content for m in request.messages)
    if looks_sensitive(text):
        return Eligibility(False, False, "sensitive")
    if _TIME_SENSITIVE.search(text):
        return Eligibility(False, False, "time_sensitive")
    # Semantic reuse only for stand-alone questions: a follow-up like "what about the second one?"
    # depends on earlier turns, so near-identical wording can mean a different thing.
    user_turns = sum(m.role == "user" for m in request.messages)
    single_turn = user_turns == 1 and not any(m.role == "assistant" for m in request.messages)
    if not single_turn:
        return Eligibility(True, False, "multi_turn_exact_only")
    return Eligibility(True, cfg.semantic_enabled, "ok")


# ---- normalization & hashing ---------------------------------------------------------
def normalize_text(text: str) -> str:
    """Only changes that cannot alter meaning: Unicode NFC and trimming the ends."""
    return unicodedata.normalize("NFC", text).strip()


def _sha(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _params(request: ChatCompletionRequest) -> dict:
    return {
        "temperature": request.temperature,
        "top_p": request.top_p,
        "max_tokens": request.max_tokens,
        "stop": request.stop_list(),
    }


def exact_hash(request: ChatCompletionRequest, team: str, model: str, version: str) -> str:
    return _sha({
        "v": version, "team": team, "model": model, **_params(request),
        "messages": [[m.role, normalize_text(m.content)] for m in request.messages],
    })


def semantic_scope(request: ChatCompletionRequest, team: str, model: str, version: str) -> str:
    """Everything that must be identical for two single-turn requests to share an answer,
    except the user's question itself: team, model, system prompt, generation params, version.
    Used as the TAG pre-filter of the vector search."""
    system = [normalize_text(m.content) for m in request.messages if m.role == "system"]
    return _sha({"v": version, "team": team, "model": model, "system": system, **_params(request)})[:32]


def request_fingerprint(request: ChatCompletionRequest) -> str:
    """Short hash of the full normalized conversation. Stored with each cache entry so evaluations can
    check WHICH request a cache hit was served from (see EVAL_DEBUG_HEADERS). Not reversible to the text."""
    return _sha([[m.role, normalize_text(m.content)] for m in request.messages])[:16]


def last_user_message(request: ChatCompletionRequest) -> str:
    return normalize_text(next(m.content for m in reversed(request.messages) if m.role == "user"))


# ---- semantic guards -----------------------------------------------------------------
_NUMBERS = re.compile(r"\d+(?:\.\d+)?")
# 'non-' (non-leap, non-fiction) is a negation too, but a hyphenated one: the whole-word alternatives in the pattern never see it. The cache audit found
# 'How many days are in a non-leap year?' being answered from the leap-year entry (cosine 0.94).
_NEGATION = re.compile(r"\b(not|no|never|without|cannot|except|neither|nor)\b|n't\b|\bnon[-\u2010\u2011]\w", re.I)
_CODE = re.compile(r"```.*?```", re.S)


def guard_signature(text: str) -> str:
    """Cheap lexical facts that embeddings blur. Two questions may only share an answer if
    their numbers, negation and code blocks agree (e.g. '5 items' vs '50 items')."""
    code = "".join(_CODE.findall(text))
    return json.dumps(
        {"nums": sorted(set(_NUMBERS.findall(text))), "neg": bool(_NEGATION.search(text)),
         "code": hashlib.sha256(code.encode()).hexdigest()[:16] if code else ""},
        sort_keys=True,
    )
