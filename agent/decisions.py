"""Wekoya Bridge decision models (Jev) — cheap structured yes/no & labels.

Docs: POST https://wekoya-api.wekoya.tech/v1/decisions
Cheap path: jev-latest / jev-preview (~₦78 / M input tokens, ~1s).
Answers are free; only input is billed. No free-text generation.

Used to route plan-vs-direct without fragile regex or a full chat call.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from config import get_settings

logger = logging.getLogger("nally.decisions")

DEFAULT_MODEL = "jev-latest"
TIMEOUT = 15.0


def _endpoint() -> str:
    s = get_settings()
    base = (s.wekoya_base_url or "https://wekoya-api.wekoya.tech/v1").rstrip("/")
    return f"{base}/decisions"


def decide(
    state: str | dict | list,
    questions: dict[str, Any],
    *,
    model: str | None = None,
) -> dict[str, Any]:
    """Call POST /v1/decisions. Returns the full JSON body or raises."""
    s = get_settings()
    api_key = s.wekoya_api_key or s.active_api_key()
    if not api_key:
        raise RuntimeError("WEKOYA_API_KEY is required for decision models")
    body = {
        "model": model or s.decision_model or DEFAULT_MODEL,
        "state": state,
        "questions": questions,
    }
    with httpx.Client(timeout=TIMEOUT) as client:
        r = client.post(
            _endpoint(),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=body,
        )
        if r.status_code >= 400:
            try:
                detail = r.json()
            except Exception:
                detail = r.text
            raise RuntimeError(f"decisions {r.status_code}: {detail}")
        return r.json()


def needs_plan(user_message: str) -> tuple[bool, float, str]:
    """Return (needs_plan, confidence, reason_label).

    Uses Jev noul + choice — robust to typos ("regrex", "buld a page")
    because the model reads intent, not exact keywords.
    On any API failure: returns (False, 0.0, "fallback") so the agent
    still answers via the fast ReAct path (never crash planning).
    """
    questions = {
        "needs_plan": {
            "type": "noul",
            "instructions": (
                "Does this user message require a multi-step plan "
                "(building a website or app, creating multiple files, "
                "multi-source research, multi-step workflows) rather than "
                "a single short answer or one quick tool call?"
            ),
            "criteria": {
                "true": (
                    "Build, create, scaffold, implement, design a page/app, "
                    "multi-file work, music/beat production, quant/backtest workflow, research then write, several dependent steps"
                ),
                "false": (
                    "Simple question, math, one fact lookup, remember one note, "
                    "greetings, single short action"
                ),
            },
        },
        "task_kind": {
            "type": "choice",
            "instructions": "What kind of request is this?",
            "criteria": {
                "build": "Create or edit a website, app, project, or multiple files",
                "music": "Make a beat, loop, instrumental, Afrobeats or amapiano groove, MIDI or song production",
                "quant": "Trading strategy, backtest, market data, quant research, portfolio or alpha idea",
                "research": "Look up or compare information from the web or docs",
                "memory": "Save or recall a fact in private knowledge",
                "qa": "Answer a question or chat with little or no tools",
                "other": "Does not fit the labels above",
            },
        },
    }
    try:
        data = decide(user_message, questions)
        answers = data.get("answers") or {}
        noul = float((answers.get("needs_plan") or {}).get("noul") or 0.0)
        choice = str((answers.get("task_kind") or {}).get("choice") or "other")
        # Threshold: act on plan when Jev is fairly sure it is multi-step.
        # Builds force plan even if noul is mid (common for short build asks).
        planned = noul >= 0.55 or (choice in ("build", "music", "quant") and noul >= 0.35)
        conf = float((answers.get("needs_plan") or {}).get("confidence") or noul)
        return planned, conf, choice
    except Exception as e:
        logger.warning("Jev needs_plan failed (%s); using offline heuristic", e)
        return _offline_needs_plan(user_message)


def _offline_needs_plan(user_message: str) -> tuple[bool, float, str]:
    """Keyword heuristic only when Jev is unreachable (tests / no key)."""
    t = (user_message or "").lower()
    if any(w in t for w in ("backtest", "trading strategy", "quant", "sma cross", "market data", "sharpe", "drawdown", "ohlcv")):
        return True, 0.75, "quant"
    if any(w in t for w in ("beat", "afrobeats", "afrobeat", "amapiano", "drum pattern", "instrumental", "log drum", "make a loop")):
        return True, 0.7, "music"
    if any(w in t for w in ("build", "scaffold", "create a", "make a", "website", "landing", "app for")):
        return True, 0.6, "build"
    if any(w in t for w in ("research", "compare", "look up", "search for")):
        return True, 0.5, "research"
    if any(w in t for w in ("remember", "save this", "store this", "note that")):
        return False, 0.7, "memory"
    return False, 0.5, "qa"
