"""Structured planning schemas + robust structured-output invocation.

Adopted from LangGraph's plan-and-execute pattern (planner -> executor ->
replanner), with two adaptations for OpenAI-compatible gateways:
- ``done``/``steps`` instead of a Response|Plan union: union structured
  output is flaky on several gateways; two flat fields are not.
- JSON-parse fallback: if ``with_structured_output`` errors (some
  providers reject it), parse a JSON object from a plain completion, then
  fall back to a safe default. Planning must never crash the agent.
"""

from __future__ import annotations

import json
import re
import time

from langchain_core.messages import SystemMessage
from pydantic import BaseModel, Field


class Plan(BaseModel):
    needs_plan: bool = Field(description="True only for multi-step tasks (builds, multi-source research, creations)")
    steps: list[str] = Field(default_factory=list, description="2-5 concrete outcome steps; empty when needs_plan is false")


class Replan(BaseModel):
    done: bool = Field(description="True when the request is fully accomplished by completed steps")
    steps: list[str] = Field(default_factory=list, description="Only steps still needed; empty when done is true")


def _extract_json(text: str) -> str | None:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    return m.group(0) if m else None


def structured_invoke(llm, schema: type[BaseModel], messages, fallback: BaseModel):
    """Invoke ``llm`` for ``schema`` with two fallbacks. Never raises."""
    try:
        return llm.with_structured_output(schema).invoke(messages)
    except Exception:
        pass
    try:
        resp = llm.invoke(messages)
        text = resp.content if isinstance(getattr(resp, "content", None), str) else str(getattr(resp, "content", ""))
        raw = _extract_json(text)
        if raw:
            return schema.model_validate(json.loads(raw))
    except Exception:
        pass
    return fallback


def clean_steps(steps, cap: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for s in steps or []:
        s = str(s).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out[:cap]


def last_human_text(state) -> str:
    for m in reversed(state.get("messages") or []):
        if m.__class__.__name__ == "HumanMessage":
            c = m.content
            return c if isinstance(c, str) else str(c)
    msgs = state.get("messages") or []
    return str(msgs[-1].content) if msgs else ""


def timed(label: str, start: float) -> str:
    return f"{label}:{(time.perf_counter() - start) * 1000:.0f}ms"
