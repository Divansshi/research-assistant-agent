<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=F8A5C2&height=160&section=header&text=Research%20Assistant%20Agent&fontSize=42&fontColor=ffffff&fontAlignY=36&desc=A%20LangGraph%20agent%20that%20plans%2C%20searches%2C%20cites%20and%20remembers&descSize=16&descAlignY=58" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/LangGraph-1.3-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" />
  <img src="https://img.shields.io/badge/Gemini-Flash--Lite-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-1.68-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white" />
  <img src="https://img.shields.io/badge/tests-33_passing-4CAF50?style=for-the-badge&logo=pytest&logoColor=white" />
</p>

<p align="center">
  Ask a research question. The agent makes a plan, picks its own tools, checks it has enough evidence, writes a cited answer and fact-checks it before you see it. Close it, open it tomorrow, and it still remembers the conversation.
</p>

---

## 🎬 Demo

<p align="center">
  <img src="docs/demo/research-assistant-demo.gif" alt="Research Assistant Agent demo: asking a question, a cited answer with its sources, a follow-up answered from memory, editing and approving the plan, a simulated web search outage, and reopening a saved conversation" width="880" />
</p>

<p align="center">
  <sub>Ask a question · cited answer · real sources · follow-up from memory · edit and approve the plan · web search outage handled · reopen a saved chat.
  <a href="https://youtu.be/IY8zFioX17k">▶ Watch the full walkthrough on YouTube (6 min, with audio)</a></sub>
</p>

---

## ✨ What it does

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>🔎 Researches</h3>
      <ul>
        <li>Splits a topic into up to four sub-questions</li>
        <li>Chooses between web search, arXiv papers and a local knowledge base</li>
        <li>Searches again if the evidence has gaps (up to 2 rounds)</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>📝 Answers</h3>
      <ul>
        <li>Writes the answer with <code>[n]</code> citations</li>
        <li>Builds the source list from real tool results, so links can't be made up</li>
        <li>Fact-checks each claim against its source and rewrites once if needed</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🧠 Remembers</h3>
      <ul>
        <li>Understands follow-ups like "which of those..."</li>
        <li>Reuses earlier sources for "summarise that" instead of searching again</li>
        <li>Saves every conversation to SQLite, so it survives a restart</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>🛟 Doesn't crash</h3>
      <ul>
        <li>Retries a failed tool, then switches to a backup tool</li>
        <li>Falls back to a second Gemini model, then to simple rules</li>
        <li>Tells you in a note what went wrong</li>
      </ul>
    </td>
  </tr>
</table>

The knowledge base covers warehouse management, manufacturing execution, inventory and ERP integration, so the agent can answer operations questions even without the web.

---

## ✅ How the brief is covered

| | Requirement | Where it is |
|:-:|---|---|
| 💬 | Takes a research topic as input | `app.py` (web UI) and `cli.py` (terminal), handled by the `planner` node |
| 🧰 | At least 2 tools | 3 tools in `research_agent/tools/`: `web_search` (Tavily or DuckDuckGo), `arxiv_search`, `knowledge_base_search` (BM25 over local notes) |
| 📞 | Tool / function calling | The LLM picks tools with native function calling (`bind_tools`). `ToolRegistry.run()` in `tools/base.py` validates the arguments and runs them |
| 🔁 | State across turns | `messages`, `evidence`, `turn` and `topic` in `state.py` carry over between questions |
| 📚 | Sources for answers | Inline `[n]` citations plus a source list built by code. A number keeps pointing to the same source for the whole conversation |
| 🧩 | 3+ distinct nodes | 7 nodes in `nodes.py`: planner, human_review, researcher, grader, responder, fact_checker, finalize |
| 🔀 | Conditional edges | 4 routing functions in `graph.py`: plan approval, research loop, rewrite loop, invalid input |
| 💾 | State persistence | `SqliteSaver` checkpointer keyed by `thread_id` |
| 🛡️ | Graceful error handling | Retries, timeouts, tool and model fallbacks, rule-based backup, input checks ([details](#️-error-handling)) |

**Extras:** plan approval before searching (human-in-the-loop with `interrupt()`), the fact-checker loop, a Streamlit UI that shows each step live, an offline mode that needs no API key, and 33 tests that run without internet.

---

## ⚙️ How it works

<p align="center">
  <img src="docs/architecture.png" alt="Agent graph: planner, human review, researcher, grader, responder, fact checker and finalize, with dashed arrows for conditional edges" width="760" />
</p>

<p align="center"><sub>Generated from the compiled graph with <code>scripts/export_graph.py</code>. Dashed arrows are conditional edges.</sub></p>

```mermaid
flowchart LR
    A([Question]) --> P[planner]
    P -- empty input --> F
    P -- "summarise that" --> R
    P -- approval on --> H{human_review}
    P --> S[researcher]
    H -- approve / edit --> S
    H -- cancel --> F
    S --> G{grader:<br/>enough evidence?}
    G -- no, round < 2 --> S
    G -- yes --> R[responder]
    R --> C{fact_checker}
    C -- unsupported claim --> R
    C -- ok --> F[finalize]
    F --> E([Answer + sources])
```

- **planner** rewrites follow-ups into a standalone question and decides the mode: research, reuse earlier sources, or reject empty input.
- **researcher** shows the three tools to Gemini, runs the calls it picks in parallel and stores each result as numbered evidence.
- **grader** decides whether there is enough to answer. If not, it suggests new searches and loops back.
- **responder** writes the answer, citing only evidence numbers that exist.
- **fact_checker** checks each claim against the source it cites and sends the draft back once if something doesn't match.
- **finalize** attaches the source list and saves the turn to the conversation.

After every node the checkpointer saves the whole state to `data/checkpoints.sqlite`, so picking the same conversation ID later carries on from where you stopped.

---

## 🚀 Run it locally

You need **Python 3.10 or newer** (`python3 --version` to check).

```bash
git clone https://github.com/Divansshi/research-assistant-agent.git
cd research-assistant-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Get a free Gemini key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey), open `.env` and paste it after `GOOGLE_API_KEY=`. Then:

```bash
streamlit run app.py
```

Open **http://localhost:8501**.

<details>
<summary><b>Using the terminal instead</b></summary>

<br/>

```bash
python cli.py                    # new conversation
python cli.py --thread demo      # carry on the conversation called "demo"
python cli.py --approve          # approve each research plan before it runs
```

Type `/help` inside for commands like `/history`, `/sources`, `/threads` and `/fail on` (simulates a web search outage).

</details>

<details>
<summary><b>Something not working?</b></summary>

<br/>

```bash
python scripts/check_setup.py
```

It shows which Gemini models your key can use, makes a test call and tries each tool, printing the real error for anything that fails. It never prints your key.

No key at all? The agent still runs in offline mode with simple rules in place of the LLM. The answers are pasted together from the sources rather than written, but the whole graph works.

</details>

### 💡 Things to try

1. `Compare batch picking and zone picking for a small e-commerce warehouse.` (multi-step plan, several tools)
2. `Which of those works better when most orders have only one or two items?` (remembers what "those" means)
3. `Summarise that in three bullet points.` (reuses sources, no new search)
4. `What are recent research approaches to demand forecasting with machine learning?` (uses arXiv)
5. Turn on **Simulate web search outage** and ask `What are the latest trends in warehouse automation?` The Tool calls tab shows the retry and the fallback.
6. Stop the app, start it again, pick the same conversation from **Saved conversations** and ask a follow-up.

---

## 🧪 Tests

```bash
pytest -q
```

33 tests in about 2 seconds, with no internet and no API key. Web and arXiv search are faked, and the LLM is either the offline rules or a scripted fake. They cover routing, both loops and their limits, memory across turns and restarts, separate threads, plan approve / edit / cancel, tool retries, timeouts and fallbacks, LLM failure, a made-up tool name from the LLM, and empty input.

---

## 🛡️ Error handling

| Failure | What happens |
|---|---|
| A tool errors or times out | Retried once, then its backup runs (web → knowledge base, arXiv → web). The answer gets a note |
| Every tool fails | The responder says it found no sources instead of guessing |
| The LLM asks for a tool that doesn't exist, or sends bad arguments | Rejected and logged; the other calls still run |
| The main model fails (quota, outage, bad JSON) | The fallback model is tried, then rule-based logic for that step |
| Empty or very long input | The planner routes straight to `finalize` with a message |
| A loop that never ends | Research rounds and rewrites are capped, plus a 40-step limit per turn |

---

## 🧰 Tech stack

| Layer | Tools |
|---|---|
| **Agent** | LangGraph 1.3 (StateGraph, conditional edges, `interrupt()`), LangChain Core |
| **LLM** | Google Gemini (`gemini-3.5-flash-lite`, fallback `gemini-3.1-flash-lite`); Claude also supported |
| **Tools** | DuckDuckGo or Tavily, arXiv API, BM25 search over Markdown notes |
| **Memory** | `langgraph-checkpoint-sqlite` |
| **Interface** | Streamlit, plus a terminal CLI |
| **Testing** | pytest with a fake LLM and fake search tools |

<details>
<summary><b>⚙️ Configuration</b></summary>

<br/>

All settings live in `.env` (copy it from `.env.example`). `.env` is git-ignored, so your keys never get pushed.

| Variable | Purpose | Default |
|---|---|---|
| `GOOGLE_API_KEY` | Gemini key | empty (offline mode) |
| `TAVILY_API_KEY` | Optional, better web search | empty (DuckDuckGo) |
| `LLM_MODEL` / `LLM_FALLBACK_MODEL` | Main and backup model | `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` |
| `REQUIRE_PLAN_APPROVAL` | Pause for approval before searching | `false` |
| `MAX_RESEARCH_ROUNDS` | How many times the grader can send it back to search | `2` |
| `MAX_REVISIONS` | How many rewrites the fact-checker can ask for | `1` |
| `SIMULATE_TOOL_FAILURE` | Break a tool on purpose, e.g. `web_search` | off |

To redraw the diagram after changing the graph: `python scripts/export_graph.py` (the PNG needs `brew install graphviz`).

</details>

<details>
<summary><b>📁 Project structure</b></summary>

<br/>

```
research_agent/
  state.py          what the agent remembers
  nodes.py          the seven nodes
  graph.py          edges and routing functions
  prompts.py        every prompt in one place
  schemas.py        pydantic models for structured LLM output
  llm.py            Gemini / Claude wrapper with model fallback
  heuristics.py     rule-based backup for every LLM step
  assistant.py      runs the graph, streams events, manages conversations
  config.py         settings from .env
  tools/            registry with retries and fallbacks, plus the three tools
knowledge_base/     notes the knowledge base tool searches
tests/              pytest suite
scripts/            setup checker and diagram export
docs/               architecture diagram and write-up
app.py              Streamlit UI
cli.py              terminal UI
```

</details>

---

## 🔭 What's next

- [x] Fact-checker loop for unsupported claims
- [x] Plan approval before searching
- [x] Offline mode and tests with no API key
- [ ] Read full web pages instead of only search snippets
- [ ] Embeddings plus BM25 for the knowledge base, so it catches synonyms
- [ ] An evaluation set of about 30 questions to track citation accuracy after each change
- [ ] Research sub-questions in parallel with LangGraph's `Send` API
- [ ] A read-only tool over a live warehouse database
- [ ] Postgres checkpointer and a FastAPI service for production

More on the design decisions, trade-offs and the main challenge is in [`docs/Research_Agent_Writeup.docx`](docs/Research_Agent_Writeup.docx).

---

<p align="center">
  Built by <b>Divansshi Mukunthan</b><br/>
  <a href="https://www.linkedin.com/in/divansshiii">LinkedIn</a> · <a href="https://github.com/Divansshi">GitHub</a>
</p>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=F8A5C2&height=100&section=footer" />
</p>
