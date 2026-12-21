"""
The LLM layer: a thin wrapper around a LangChain chat model.

Why wrap it instead of calling the model directly in every node?
  * One place to handle failures. Every call is retried and, if the main model
    fails (quota, outage, bad JSON), the next model in the list is tried. If all
    of them fail we raise `LLMError`, and the node falls back to rule-based
    logic (see heuristics.py) instead of crashing.
  * The nodes only need three abilities, so the interface stays small:
      - structured(): get a reply that fits a pydantic schema
      - choose_tools(): native tool/function calling
      - write(): plain text generation
  * Tests can swap in a fake object with the same three methods.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from .config import Settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Every model we tried failed. The caller should degrade gracefully.

    str(error) is a short, user-friendly reason; `details` keeps the raw errors for debugging.
    """

    def __init__(self, reason: str, details: str = ""):
        super().__init__(reason)
        self.details = details


def friendly_reason(error_text: str) -> str:
    """Turn a raw provider error into something a user can understand."""
    text = error_text.lower()
    if "429" in text or "resource_exhausted" in text or "quota" in text or "rate limit" in text:
        return "the model's free quota or rate limit was reached"
    if "401" in text or "403" in text or "api key" in text or "permission" in text or "unauthorized" in text:
        return "the API key was rejected or access was blocked"
    if "timeout" in text or "timed out" in text:
        return "the model took too long to respond"
    if "404" in text or "not found" in text:
        return "the model name wasn't found (check LLM_MODEL)"
    if "validation" in text or "json" in text or "no structured output" in text:
        return "the model's reply wasn't in the expected format"
    return "the model service returned an error"


class LangChainLLM:
    def __init__(self, models: list[Any], label: str):
        if not models:
            raise ValueError("At least one chat model is required.")
        self.models = models     # tried in order: main model first, then the fallback model
        self.label = label       # shown in the UI, e.g. "gemini / gemini-3.5-flash-lite"

    def _messages(self, system: str, user: str):
        return [SystemMessage(content=system), HumanMessage(content=user)]

    def _try_each_model(self, task: str, call):
        errors = []
        for model in self.models:
            try:
                return call(model)
            except Exception as exc:  # quota errors, timeouts, invalid JSON...
                name = getattr(model, "model", None) or getattr(model, "model_name", "model")
                errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:200]}")
                log.info("LLM %s failed on %s: %s", name, task, exc)
        details = " | ".join(errors)
        raise LLMError(friendly_reason(details), details=f"{task}: {details}")

    def structured(self, schema: type[T], system: str, user: str) -> T:
        def call(model):
            result = model.with_structured_output(schema).invoke(self._messages(system, user))
            if result is None:
                raise ValueError("model returned no structured output")
            return result if isinstance(result, schema) else schema.model_validate(result)
        return self._try_each_model(f"structured output ({schema.__name__})", call)

    def choose_tools(self, system: str, user: str, tools: list) -> list[dict]:
        def call(model):
            reply = model.bind_tools(tools).invoke(self._messages(system, user))
            return [{"name": tc["name"], "args": dict(tc.get("args") or {})} for tc in reply.tool_calls]
        return self._try_each_model("tool selection", call)

    def write(self, system: str, user: str) -> str:
        def call(model):
            text = model.invoke(self._messages(system, user)).text.strip()
            if not text:
                raise ValueError("model returned an empty answer")
            return text
        return self._try_each_model("writing", call)


def build_llm(settings: Settings) -> Optional[LangChainLLM]:
    """Create the LLM for the configured provider, or None for offline mode.

    Provider packages are imported lazily, so you only need the package for
    the provider you actually use.
    """
    if settings.provider == "offline":
        return None

    names = [settings.model] + ([settings.fallback_model]
                                if settings.fallback_model and settings.fallback_model != settings.model else [])

    if settings.provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("LLM_PROVIDER is 'gemini' but GOOGLE_API_KEY is empty. Add it to .env.")
        from langchain_google_genai import ChatGoogleGenerativeAI
        models = [ChatGoogleGenerativeAI(model=name, google_api_key=settings.google_api_key,
                                         max_retries=2, timeout=60) for name in names]
    elif settings.provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("LLM_PROVIDER is 'anthropic' but ANTHROPIC_API_KEY is empty. Add it to .env.")
        from langchain_anthropic import ChatAnthropic
        models = [ChatAnthropic(model=name, api_key=settings.anthropic_api_key,
                                max_retries=2, timeout=60, max_tokens=2048) for name in names]
    else:
        raise ValueError(f"Unknown LLM_PROVIDER '{settings.provider}'. Use gemini, anthropic or offline.")

    return LangChainLLM(models, label=f"{settings.provider} / {settings.model}")
