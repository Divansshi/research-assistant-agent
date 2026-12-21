# Demo script (about 4 minutes)

Record with QuickTime (File > New Screen Recording) or Loom. Before you start: `.env` has your Gemini key, run `rm -f data/checkpoints.sqlite` for a clean slate, then `streamlit run app.py`. Close other tabs and make the browser window wide.

## 0:00 Intro (20 seconds)
"This is a research assistant agent built with LangGraph. It plans, searches with three tools, checks its evidence, writes a cited answer and fact-checks it. Conversations are saved, so it remembers across turns and restarts."
Open the "Agent graph" panel in the sidebar and point at the nodes and the two loops.

## 0:20 Multi-step query with tool calls (60 seconds)
Ask: **Compare batch picking and zone picking for a small e-commerce warehouse.**
While it runs, point at the status box: planner's sub-questions, researcher's tool calls, grader's decision, fact-checker passing.
When it finishes, show the `[n]` citations, then the "Sources" tab and the "Tool calls" tab.

## 1:20 State across turns (45 seconds)
Ask: **Which of those works better when most orders have only one or two items?**
Point out that "those" was understood from the previous turn (the planner rewrites it into a standalone question).
Then ask: **Summarise that in three bullet points.**
Open "Last run" and show the path skipped the researcher: the planner chose to reuse existing sources.

## 2:05 Human-in-the-loop (40 seconds)
Turn on "Ask me to approve the plan". Ask: **What are recent research approaches to demand forecasting with machine learning?**
Edit one step or add one, then click "Approve and research". Show `arxiv_search` in the tool calls.

## 2:45 Error handling (35 seconds)
Turn on "Simulate web search outage". Ask: **What are the latest trends in warehouse automation?**
Show the "Tool calls" tab: attempts = 2, fallback = knowledge_base_search. Show the note at the end of the answer.

## 3:20 Persistence after restart (30 seconds)
In the terminal: stop Streamlit (Ctrl+C) and start it again. Pick the old conversation from "Saved conversations". The whole chat is still there. Ask one more follow-up to prove it.

## 3:50 Close (10 seconds)
Run `pytest -q` in the terminal to show 33 tests passing, then: "Thanks for watching."

If the Gemini free quota runs out mid-recording, the agent keeps working and says so in the answer. Wait a minute, or set `LLM_MODEL` in `.env` to a Flash-Lite model listed by `python scripts/check_setup.py`, and record again.
