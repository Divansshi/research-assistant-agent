"""
Settings for the research agent.

Everything configurable lives here and is read from environment variables
(or from a `.env` file, which python-dotenv loads for us). Keeping settings in
one place means the rest of the code never calls os.getenv() directly, so it's
easy to see every knob the project has.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Project root = the folder that contains `research_agent/`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load variables from `.env` if the file exists. Real environment variables win.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_bool(name: str, default: bool) -> bool:
    """Read a true/false environment variable ("1", "true", "yes" count as true)."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


# Default models per provider. You can override them with LLM_MODEL /
# LLM_FALLBACK_MODEL in `.env`. The fallback model is tried automatically when
# the main one fails (for example when the free tier's daily quota runs out).
# Note: Google only serves the older 2.5 models to accounts that already used
# them, so new API keys need a 3.x model. `python scripts/check_setup.py` lists
# the models your key can use.
DEFAULT_MODELS = {
    "gemini": ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"),
    "anthropic": ("claude-haiku-5-5", "claude-sonnet-5-5"),
}


@dataclass
class Settings:
    provider: str = "offline"          # "gemini", "anthropic" or "offline"
    model: str = ""
    fallback_model: str = ""
    google_api_key: str = ""
    anthropic_api_key: str = ""
    tavily_api_key: str = ""
    require_plan_approval: bool = False  # human-in-the-loop on/off by default
    max_research_rounds: int = 2         # how many times the agent may loop back to research
    max_revisions: int = 1               # how many times the fact-checker may send a draft back
    max_tool_calls_per_round: int = 6
    tool_timeout_seconds: int = 15
    checkpoint_db: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "checkpoints.sqlite")
    knowledge_base_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "knowledge_base")
    simulate_failure: str = ""           # tool name to break on purpose, e.g. "web_search"

    @property
    def is_offline(self) -> bool:
        return self.provider == "offline"


def load_settings() -> Settings:
    """Build a Settings object from the environment.

    LLM_PROVIDER can be "gemini", "anthropic", "offline" or "auto" (default).
    "auto" picks the first provider that has an API key and falls back to
    offline mode (no LLM, rule-based) if there is none, so the project always
    runs, even on a fresh clone with no keys.
    """
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()

    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto"
    if provider == "auto":
        if google_key:
            provider = "gemini"
        elif anthropic_key:
            provider = "anthropic"
        else:
            provider = "offline"

    default_model, default_fallback = DEFAULT_MODELS.get(provider, ("", ""))

    db = os.getenv("CHECKPOINT_DB", "").strip()
    return Settings(
        provider=provider,
        model=os.getenv("LLM_MODEL", "").strip() or default_model,
        fallback_model=os.getenv("LLM_FALLBACK_MODEL", "").strip() or default_fallback,
        google_api_key=google_key,
        anthropic_api_key=anthropic_key,
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        require_plan_approval=_env_bool("REQUIRE_PLAN_APPROVAL", False),
        max_research_rounds=max(1, _env_int("MAX_RESEARCH_ROUNDS", 2)),
        max_revisions=max(0, _env_int("MAX_REVISIONS", 1)),
        max_tool_calls_per_round=max(1, _env_int("MAX_TOOL_CALLS_PER_ROUND", 6)),
        tool_timeout_seconds=max(3, _env_int("TOOL_TIMEOUT_SECONDS", 15)),
        checkpoint_db=Path(db) if db else PROJECT_ROOT / "data" / "checkpoints.sqlite",
        simulate_failure=os.getenv("SIMULATE_TOOL_FAILURE", "").strip(),
    )
