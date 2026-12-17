"""LLM provider wiring — Wekoya (Nally Provider) + others."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from config import get_settings


def create_chat_model(
    *,
    temperature: float = 0.3,
    model_override: str | None = None,
) -> ChatOpenAI:
    s = get_settings()
    model_name = model_override or s.active_model()
    api_key = s.active_api_key() or "dummy"
    base_url = s.active_base_url()

    kwargs: dict = {
        "model": model_name,
        "api_key": api_key,
        "base_url": base_url,
        "temperature": temperature,
        "timeout": 180.0,
        # Free-tier gateways 429 under burst (measured live); the OpenAI
        # client's backoff retries absorb transient TPM/modules limits.
        "max_retries": 3,
    }

    if s.llm_provider in ("wekoya", "nally") and model_name.startswith("gpt-6"):
        kwargs["extra_body"] = {"reasoning_effort": "none"}

    if s.llm_provider == "nim":
        kwargs["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": False},
        }

    return ChatOpenAI(**kwargs)


def create_light_model():
    """Cheap/fast model for planner + replanner structured calls."""
    s = get_settings()
    return create_chat_model(temperature=0.0, model_override=s.light_model())


def get_llm():
    return create_chat_model()
