"""Configuration for Nally LangGraph agent.

Providers (LLM):
  - wekoya / nally  → Bridge by Wekoya (OpenAI-compatible, billed in naira)
  - openai
  - nim, groq, opencode (optional)

Web/Browse: Nally Creepy Crawley (hardcoded service + optional API key)
RAG settings use the RAG_ prefix (compatible with OpenNally).
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

# Hardcoded web/browser provider (Creepy Crawley) — same as OpenNally
CREEPY_CRAWLEY_BASE_URL = "https://nallycreepycrawley.onrender.com"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    # ------------------------------------------------------------------
    # LLM Provider  ("wekoya" / "nally" is the preferred Nally Provider)
    # ------------------------------------------------------------------
    llm_provider: Literal["wekoya", "nally", "openai", "nim", "groq", "opencode"] = "wekoya"

    # Wekoya / Nally Provider (OpenAI-compatible gateway)
    wekoya_api_key: str = ""
    wekoya_base_url: str = "https://wekoya-api.wekoya.tech/v1"
    wekoya_model: str = "gpt-6-luna"
    wekoya_model_light: str = "gpt-oss-120b"
    wekoya_model_hard: str = "mimo-v2.6-pro"
    wekoya_model_fallback: str = "glm-5.3-flash"

    # Wekoya decision models (Jev) — plan routing, not chat
    decision_model: str = "jev-latest"  # cheap: jev-latest | jev-preview

    # OpenAI
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    # NVIDIA NIM
    nim_api_key: str = ""
    nim_base_url: str = "https://integrate.api.nvidia.com/v1"
    nim_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"

    # Groq
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"
    groq_model_light: str = "openai/gpt-oss-20b"

    # Opencode Zen
    opencode_api_key: str = ""
    opencode_base_url: str = "https://opencode.ai/zen/v1"
    opencode_model: str = "opencode/gpt-5.5"

    # ------------------------------------------------------------------
    # Web / Browse (Creepy Crawley)
    # ------------------------------------------------------------------
    web_provider_api_key: str = ""          # Bearer token for Creepy Crawley
    web_provider_base_url: str = CREEPY_CRAWLEY_BASE_URL  # informational

    # ------------------------------------------------------------------
    # Telegram + Neon
    # ------------------------------------------------------------------
    telegram_bot_token: str = ""
    neon_database_url: str = ""
    database_url: str = ""

    # Optional legacy Tavily (unused when Creepy Crawley is active)
    tavily_api_key: str = ""

    # Agent budgets (planner/executor graph) — bounds cost & latency
    agent_recursion_limit: int = 25
    max_plan_steps: int = 3
    max_replans: int = 3
    max_total_steps: int = 12
    executor_tool_rounds: int = 4
    direct_tool_rounds: int = 6

    # RAG (Chroma persist dir; shared with OpenNally's default layout)
    rag_persist_dir: str = "./rag_store"

    # Safety / limits
    max_file_size_mb: float = 5.0
    allowed_file_extensions: str = ".txt,.md,.py,.json,.csv,.yaml,.yml,.html,.css,.js,.ts,.tsx,.jsx,.vue,.toml,.sh"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def active_base_url(self) -> str:
        p = self.llm_provider
        if p in ("wekoya", "nally"):
            return self.wekoya_base_url
        if p == "nim":
            return self.nim_base_url
        if p == "groq":
            return self.groq_base_url
        if p == "opencode":
            return self.opencode_base_url
        return self.openai_base_url

    def active_api_key(self) -> str:
        p = self.llm_provider
        if p in ("wekoya", "nally"):
            return self.wekoya_api_key or self.openai_api_key
        if p == "nim":
            return self.nim_api_key
        if p == "groq":
            return self.groq_api_key
        if p == "opencode":
            return self.opencode_api_key
        return self.openai_api_key

    def light_model(self) -> str:
        """Fast/cheap model for planner + replanner (short structured calls).

        Measured on Groq: gpt-oss-20b structured call ~0.6s vs 120b ~1.4s,
        with equally valid plans — planning does not need the big model.
        """
        p = self.llm_provider
        if p in ("wekoya", "nally"):
            return self.wekoya_model_light
        if p == "groq":
            return self.groq_model_light
        return self.active_model()

    def active_model(self) -> str:
        p = self.llm_provider
        if p in ("wekoya", "nally"):
            return self.wekoya_model
        if p == "nim":
            return self.nim_model
        if p == "groq":
            return self.groq_model
        if p == "opencode":
            return self.opencode_model
        return self.openai_model

    @property
    def postgres_url(self) -> str:
        return self.neon_database_url or self.database_url or os.getenv("DATABASE_URL", "")

    @property
    def allowed_extensions(self) -> set[str]:
        return {e.strip() for e in self.allowed_file_extensions.split(",") if e.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()


def validate_config() -> None:
    s = get_settings()
    missing = []
    if not s.telegram_bot_token:
        missing.append("TELEGRAM_BOT_TOKEN")
    if not s.active_api_key():
        missing.append(
            f"API key for provider '{s.llm_provider}' "
            "(e.g. WEKOYA_API_KEY or OPENAI_API_KEY)"
        )
    if not s.postgres_url:
        missing.append("NEON_DATABASE_URL (or DATABASE_URL)")
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")


# Backwards-compatible names
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
NEON_DATABASE_URL = os.getenv("NEON_DATABASE_URL") or os.getenv("DATABASE_URL", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
MAX_FILE_SIZE_MB = float(os.getenv("MAX_FILE_SIZE_MB", "5"))
ALLOWED_FILE_EXTENSIONS = set(
    e.strip()
    for e in os.getenv(
        "ALLOWED_FILE_EXTENSIONS", ".txt,.md,.py,.json,.csv,.yaml,.yml,.html,.css,.js,.ts,.tsx,.jsx,.vue,.toml,.sh"
    ).split(",")
)
