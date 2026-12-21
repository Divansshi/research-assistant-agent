# Research Assistant Agent (LangGraph)

A research agent built with LangGraph. You give it a topic, it plans the research, searches with three tools, checks whether it has enough evidence, writes an answer with numbered citations, and then fact-checks its own answer before showing it. Conversations are saved to SQLite, so you can close the program, open it again and carry on where you left off.

It ships with a small knowledge base on warehouse management, manufacturing execution, inventory control and ERP integration, so it can answer operations questions offline as well as from the web.

![Agent graph](docs/architecture.png)

## How the brief is covered

| Requirement | Where it lives |
|---|---|
| Takes a research topic as input | `cli.py`, `app.py` → `planner` node |
| At least 2 tools | `web_search` (Tavily or DuckDuckGo), `arxiv_search` (arXiv API), `knowledge_base_search` (BM25 over local docs) in `research_agent/tools/` |
| Tool / function calling mechanism | The LLM picks tools through native function calling (`bind_tools`); `ToolRegistry.run()` validates the arguments and runs them (`tools/base.py`) |
| Conversation state across turns | `messages`, `evidence`, `turn` and `topic` in `state.py`; follow-ups like "summarise that" reuse earlier sources |
| Sources for answers | Inline `[n]` citations; the source list is built by code from real tool results, so URLs can't be invented. Numbers stay the same for the whole conversation, so [4] always means the same source |
| 3+ distinct nodes | 7 nodes: planner, human_review, researcher, grader, responder, fact_checker, finalize (`nodes.py`) |
| Conditional edges | 4 routing functions in `graph.py` (plan approval, research loop, rewrite loop, invalid input) |
| State persistence between interactions | `SqliteSaver` checkpointer keyed by `thread_id`; survives restarts |
| Graceful error handling | Retries, timeouts, tool fallbacks, LLM model fallback, rule-based degradation, input validation (see below) |

Extras: human-in-the-loop plan approval with `interrupt()`, a fact-checker loop that sends unsupported drafts back for one rewrite, a Streamlit UI that shows each node as it runs, an offline mode that needs no API key, and 33 tests that run without network access.

## Setup (macOS)

You need Python 3.10 or newer. Check with:

```bash
python3 --version
```

If it says 3.9 or lower, install Python 3.12 from https://www.python.org/downloads/ and open a new terminal.

```bash
git clone https://github.com/<your-username>/research-assistant-agent.git
cd research-assistant-agent

python3 -m venv .venv          # create an isolated environment for this project
source .venv/bin/activate      # turn it on (your prompt shows "(.venv)")
pip install -r requirements.txt

cp .env.example .env           # then open .env and paste your key
```

### Getting a free Gemini API key

1. Go to https://aistudio.google.com/apikey and sign in with a Google account.
2. Click "Create API key" and copy it.
3. In `.env`, set `GOOGLE_API_KEY=your-key-here`.

If something doesn't work, run `python scripts/check_setup.py`. It lists the Gemini models your key can use, makes a test call and tests each tool, printing the real error messages.

No key? The agent still runs in offline mode: the same graph, with simple rules in place of the LLM. Useful for trying things out and for the tests, but the answers are extractive rather than written.

## Running it

Web interface:

```bash
streamlit run app.py
```

Terminal:

```bash
python cli.py                    # new conversation
python cli.py --thread demo      # continue the conversation called "demo"
python cli.py --approve          # approve each research plan before it runs
```

Inside the CLI, `/help` lists the commands: `/history`, `/sources`, `/threads`, `/approve on`, `/fail on` (simulates a web search outage) and more.

### Things to try

1. "Compare batch picking and zone picking for a small e-commerce warehouse." (multi-step plan, several tools)
2. "Which of those works better when most orders have only one or two items?" ("those" is resolved from the previous turn)
3. "Summarise that in three bullet points." (planner chooses `reuse`, no new searching)
4. Turn on "Simulate web search outage" and ask "What are the latest trends in warehouse automation?" (a question that needs the web). The log shows the retry, the fallback to the knowledge base, and a note in the answer.
5. Quit, run `python cli.py --thread <same id>` and ask a follow-up. The agent still remembers.

## Tests

```bash
pytest -q
```

33 tests, about 2 seconds, no network and no API key. Web and arXiv search are replaced by fakes, and the LLM is either offline rules or a scripted fake. They cover routing, both loops and their limits, memory across turns and restarts, thread isolation, plan approve / edit / cancel, tool retries, timeouts and fallbacks, LLM failure, an unknown tool name from the LLM, and empty input.

## Project structure

```
research_agent/
  config.py        settings from .env
  state.py         the shared state (what the agent remembers)
  schemas.py       pydantic models for structured LLM output
  prompts.py       every prompt in one place
  nodes.py         the seven nodes
  graph.py         wiring: edges and routing functions
  llm.py           LLM wrapper with model fallback
  heuristics.py    rule-based fallbacks for every LLM step
  assistant.py     ResearchAssistant: runs the graph, streams events, manages threads
  tools/           base.py (registry, retries, fallbacks), web_search, arxiv_search, knowledge_base
knowledge_base/    reference notes the knowledge base tool searches
tests/             pytest suite
docs/              architecture diagram, write-up, learning guide, demo script
scripts/           export_graph.py regenerates the diagram from the code
app.py             Streamlit UI
cli.py             terminal UI
```

## Error handling

| Failure | What happens |
|---|---|
| Tool raises an error or times out | Retried once with backoff, then its fallback tool runs (web → knowledge base, arXiv → web). The user sees a note. |
| All tools fail | The responder says it found no sources instead of letting the LLM guess. |
| LLM names a tool that doesn't exist, or sends bad arguments | Rejected by the registry's validation and logged; other calls still run. |
| Main model fails (quota, outage, bad JSON) | The fallback model is tried, then rule-based logic for that step. The answer explains what happened. |
| Empty or very long input | Handled inside the graph: `planner` routes straight to `finalize` with a message. |
| Loops that never finish | Research rounds and rewrites have limits, plus a recursion limit of 40 steps per turn. |

## Configuration

All settings are in `.env` (see `.env.example`). The most useful ones are `LLM_PROVIDER`, `LLM_MODEL`, `REQUIRE_PLAN_APPROVAL`, `MAX_RESEARCH_ROUNDS` and `SIMULATE_TOOL_FAILURE`.

To regenerate the architecture diagram after changing the graph: `python scripts/export_graph.py` (the PNG needs `brew install graphviz`).

## Known limitations

- Web results are only as good as the search snippets; the agent doesn't open and read full pages.
- The knowledge base uses keyword ranking (BM25). It misses synonyms that embeddings would catch.
- The Gemini free tier has a small daily request limit. Each question uses about five LLM calls.

More detail on the design and trade-offs is in `docs/Research_Agent_Writeup.docx`.
