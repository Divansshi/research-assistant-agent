# Learning guide: how this agent works

Read this with the code open beside it. Each section points to the file where the idea lives.

## 1. The big picture

An LLM on its own takes text in and gives text out. It can't search, it forgets everything between calls, and it will happily make up a source. This project wraps the LLM in a program that gives it tools, memory and checks.

LangGraph is the library that structures that program. You describe the agent as a graph:

- Nodes are steps. Each one is a normal Python function (`nodes.py`).
- Edges say which step comes next (`graph.py`).
- Conditional edges are edges with a decision: a small function looks at the state and returns the name of the next node.
- State is a dictionary that every node can read and update (`state.py`).
- A checkpointer saves the state after every step, filed under a `thread_id` (`assistant.py`).

## 2. One question, step by step

Say you ask: "Compare batch picking and zone picking."

1. `assistant.stream()` sends `{"messages": [HumanMessage(...)]}` into the graph with `thread_id` in the config. Because `messages` uses the `add_messages` reducer, the new message is appended to the saved history instead of replacing it.
2. `planner` reads the history and the new question. The LLM must reply in the shape of the `ResearchPlan` schema (`schemas.py`), so we get a Python object back, not loose text. It also resets the per-turn fields so nothing leaks from the previous question.
3. `route_after_planner` decides: invalid input → `finalize`; follow-up that only needs a rewrite → `responder`; approval switched on → `human_review`; otherwise → `researcher`.
4. `researcher` shows the three tools to the LLM with `bind_tools`. The LLM replies with tool calls such as `{"name": "knowledge_base_search", "args": {"query": "batch picking"}}`. The LLM never runs code itself. `ToolRegistry.run()` checks the tool name and arguments, runs the function in a thread with a timeout, retries once, and uses the fallback tool if needed. Results become numbered `Evidence`.
5. `grader` asks: is this enough? If not, it suggests new queries, and `route_after_grader` sends the graph back to `researcher`. That loop is limited by `MAX_RESEARCH_ROUNDS`.
6. `responder` writes the answer using only the numbered evidence and cites it as `[1]`, `[2]`.
7. `fact_checker` does two checks. First, plain code checks that every `[n]` exists. Then the LLM checks that each claim is supported by its source. If something fails, `route_after_fact_check` sends the draft back to `responder` once with the feedback.
8. `finalize` builds the source list in code from the real tool results and appends the answer to `messages`. The checkpointer saves everything.

Your next question in the same thread starts at step 1 with all of that still in the state.

## 3. Key ideas to be able to explain

**Why a graph instead of one big prompt?** Each step has one job, so it's easier to test, debug and limit. You can see exactly which step failed, and loops are explicit and bounded instead of hidden inside a prompt.

**What is a reducer?** A rule for merging a node's update into the state. The default is overwrite. `add_messages` appends, which is how chat history builds up.

**What is structured output?** Giving the LLM a pydantic schema so it must answer in that JSON shape. It removes most parsing bugs and lets us validate the reply.

**What is tool calling?** The model is told which functions exist (name, description, argument schema). It replies with which one to call and with what arguments; our code runs it and feeds the result back.

**How does memory work?** `SqliteSaver` writes a checkpoint after every node to `data/checkpoints.sqlite`, keyed by `thread_id`. Same id means the same conversation, even after a restart. A new id starts fresh.

**How does human-in-the-loop work?** `interrupt()` inside `human_review` pauses the graph and saves its state. The app shows the plan; when you click approve, the app calls the graph again with `Command(resume=decision)` and `interrupt()` returns your decision.

**Why can't the agent invent URLs?** The LLM only writes `[n]` numbers. The code maps the numbers to evidence the tools actually returned, and drops any number that doesn't exist.

**What happens without an API key?** `heuristics.py` has a rule-based version of every LLM step. The same graph runs, which is how the tests work without internet. The same rules are the safety net when the LLM fails mid-conversation.

## 4. The challenge (for your interview)

When the graph resumes after `interrupt()`, LangGraph runs the `human_review` node again from its first line. It doesn't continue from the middle. We saw this in a test: code before `interrupt()` ran twice. If that code had called an API or added to a list, it would have done so twice. The fix is to keep everything before `interrupt()` free of side effects and do the real work after it, which is why `human_review` calls `interrupt()` first.

## 5. Likely interview questions

- How would you scale the knowledge base? Replace BM25 with embeddings in a vector database (pgvector, Chroma), keep BM25 for hybrid search, and chunk documents by size with overlap.
- How would you run this in production? Swap SQLite for the Postgres checkpointer, run it behind an API (FastAPI), add tracing with LangSmith, and add rate limiting and per-user threads.
- How do you stop infinite loops? Every loop has a counter checked in its routing function, plus LangGraph's `recursion_limit`.
- How do you test LLM code? Inject a fake LLM with scripted replies, so tests are fast, free and deterministic. Then run a small evaluation set against the real model separately.
- What would you improve? See the write-up: reading full web pages, embeddings, an evaluation set, streaming tokens, parallel research per sub-question with `Send`.
