"""
Setup checker: run this when something isn't working.

  python scripts/check_setup.py

It checks, one by one, and prints the REAL error messages:
  1. which LLM provider and model the agent will use
  2. (Gemini) which models your API key is allowed to use
  3. a tiny test call to your configured model
  4. each search tool (DuckDuckGo/Tavily, arXiv, knowledge base)

Your API key is never printed.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from research_agent.config import load_settings  # noqa: E402
from research_agent.tools import build_registry  # noqa: E402


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def main() -> None:
    settings = load_settings()

    heading("1. Configuration")
    print(f"Provider:       {settings.provider}")
    print(f"Model:          {settings.model or '(none)'}")
    print(f"Fallback model: {settings.fallback_model or '(none)'}")
    print(f"Gemini key set: {'yes' if settings.google_api_key else 'no'}")
    print(f"Tavily key set: {'yes' if settings.tavily_api_key else 'no (DuckDuckGo will be used)'}")

    if settings.provider == "gemini":
        heading("2. Gemini models your key can use")
        try:
            from google import genai
            client = genai.Client(api_key=settings.google_api_key)
            usable = []
            for model in client.models.list():
                name = (model.name or "").removeprefix("models/")
                actions = model.supported_actions or []
                if "generateContent" in actions and "gemini" in name and "flash" in name \
                        and not any(x in name for x in ("image", "tts", "audio", "live", "embedding")):
                    usable.append(name)
            for name in sorted(usable):
                marker = "  <- configured" if name in (settings.model, settings.fallback_model) else ""
                print(f"  {name}{marker}")
            if not usable:
                print("  (no Flash models listed)")
        except Exception as exc:
            print(f"  Could not list models: {type(exc).__name__}: {exc}")

    if settings.provider != "offline":
        heading("3. Test call to the configured model(s)")
        from research_agent.llm import build_llm
        try:
            llm = build_llm(settings)
        except Exception as exc:
            print(f"  Setup error: {exc}")
            llm = None
        if llm:
            for model in llm.models:
                name = getattr(model, "model", "model")
                try:
                    reply = model.invoke("Reply with the single word: ready").text.strip()
                    print(f"  {name}: OK (replied '{reply[:30]}')")
                except Exception as exc:
                    print(f"  {name}: FAILED -> {type(exc).__name__}: {str(exc)[:300]}")

    heading("4. Tools")
    registry = build_registry(settings)
    for tool, query in (("web_search", "warehouse management system"),
                        ("arxiv_search", "demand forecasting"),
                        ("knowledge_base_search", "safety stock")):
        spec = registry.specs[tool]
        try:
            hits = spec.func(query, 2)
            print(f"  {tool}: OK ({len(hits)} results)" + (f" e.g. {hits[0].title[:60]}" if hits else ""))
        except Exception as exc:
            print(f"  {tool}: FAILED -> {type(exc).__name__}: {str(exc)[:300]}")

    print("\nIf a model shows FAILED, set LLM_MODEL in .env to one of the names listed in step 2.")


if __name__ == "__main__":
    main()
