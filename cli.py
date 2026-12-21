"""
Command-line interface for the research agent.

Run:   python cli.py                     (new conversation)
       python cli.py --thread demo       (continue the conversation called "demo",
                                          even after closing and reopening the program)
       python cli.py --approve           (ask me to approve each research plan)

Type /help inside the program for commands.
"""

from __future__ import annotations

import argparse
import sys

from research_agent import ResearchAssistant, new_thread_id

NODE_LABELS = {
    "planner": "Planning",
    "human_review": "Plan review",
    "researcher": "Researching",
    "grader": "Checking evidence",
    "responder": "Writing answer",
    "fact_checker": "Fact-checking",
    "finalize": "Finalising",
}

HELP = """Commands:
  /new              start a new conversation
  /thread <id>      switch to (or create) a conversation by id
  /threads          list saved conversations
  /history          show this conversation's messages
  /sources          show every source collected in this conversation
  /approve on|off   ask me to approve research plans before searching
  /fail on|off      simulate a web search outage (to demo error handling)
  /quit             exit
Anything else is sent to the agent as a question."""


def dim(text: str) -> str:
    return f"\033[2m{text}\033[0m" if sys.stdout.isatty() else text


def bold(text: str) -> str:
    return f"\033[1m{text}\033[0m" if sys.stdout.isatty() else text


def describe(node: str, data: dict) -> str:
    """One readable line per finished node, so you can watch the graph work."""
    if node == "planner":
        if data.get("mode") == "invalid":
            return "input rejected"
        if data.get("mode") == "reuse":
            return "follow-up detected: reusing sources already collected (no new search)"
        plan = data.get("plan", [])
        return f"{len(plan)} sub-question(s): " + " | ".join(p["question"] for p in plan)
    if node == "researcher":
        this_round = [r for r in data.get("tool_log", []) if r["round"] == data.get("research_rounds")]
        calls = [f"{r['tool']}('{r['args'].get('query', '')[:40]}') -> {r['status']}"
                 + (f" via {r['used_fallback']}" if r["used_fallback"] else "") for r in this_round]
        return f"round {data.get('research_rounds')}: " + "; ".join(calls)
    if node == "grader":
        grade = data.get("grade", {})
        if grade.get("sufficient"):
            return "enough evidence, moving on to writing"
        return "needs more: " + ", ".join(grade.get("follow_up_queries", [])) if grade.get(
            "follow_up_queries") else "gaps remain, answering with what we have"
    if node == "fact_checker":
        check = data.get("fact_check", {})
        if check.get("passed"):
            return f"passed ({check.get('checked_by')})"
        return "problems found, sending back for a rewrite" if check.get("send_back") else "issues noted in answer"
    if node == "human_review":
        return data.get("plan_status", "")
    return ""


def review_plan(payload: dict) -> dict:
    print(bold("\nProposed research plan:"))
    for i, step in enumerate(payload.get("plan", []), 1):
        print(f"  {i}. {step['question']}")
    choice = input("Approve (a), edit (e) or cancel (c)? [a] ").strip().lower()
    if choice.startswith("c"):
        return {"action": "cancel"}
    if choice.startswith("e"):
        print("Type one sub-question per line. Empty line to finish.")
        lines = []
        while True:
            line = input("  > ").strip()
            if not line:
                break
            lines.append(line)
        return {"action": "edit", "sub_questions": lines}
    return {"action": "approve"}


def run_turn(assistant: ResearchAssistant, thread: str, question: str, options: dict) -> None:
    events = assistant.stream(thread, question=question, **options)
    while True:
        interrupted = None
        for event in events:
            if event.kind == "node":
                print(dim(f"  [{NODE_LABELS.get(event.node, event.node)}] {describe(event.node, event.data)}"))
            elif event.kind == "interrupt":
                interrupted = event.data
            elif event.kind == "done":
                print("\n" + event.data.get("answer", "") + "\n")
        if interrupted is None:
            return
        events = assistant.stream(thread, resume=review_plan(interrupted), **options)


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph research assistant")
    parser.add_argument("--thread", help="conversation id to continue (default: a new one)")
    parser.add_argument("--approve", action="store_true", help="ask me to approve research plans")
    args = parser.parse_args()

    try:
        assistant = ResearchAssistant()
    except ValueError as exc:  # e.g. provider chosen but API key missing
        print(f"Configuration problem: {exc}")
        sys.exit(1)

    thread = args.thread or new_thread_id()
    options = {"require_approval": args.approve, "simulate_failure": ""}
    print(bold("Research Assistant (LangGraph)") + f"  model: {assistant.model_label}")
    state = assistant.state(thread)
    previous = state.get("turn", 0)
    print(f"Conversation: {thread}" + (f"  (resumed, {previous} earlier turn(s) remembered)" if previous else ""))
    print("Type a research question, or /help.\n")

    while True:
        try:
            text = input(bold("You: ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.startswith("/"):
            command, _, arg = text.partition(" ")
            if command == "/quit":
                break
            elif command == "/help":
                print(HELP)
            elif command == "/new":
                thread = new_thread_id()
                print(f"New conversation: {thread}")
            elif command == "/thread" and arg:
                thread = arg.strip()
                print(f"Switched to {thread} ({assistant.state(thread).get('turn', 0)} earlier turn(s))")
            elif command == "/threads":
                print("\n".join(assistant.list_threads()) or "(none yet)")
            elif command == "/history":
                for message in assistant.state(thread).get("messages", []):
                    who = "You" if message.type == "human" else "Agent"
                    print(f"{who}: {message.text[:300]}{'...' if len(message.text) > 300 else ''}\n")
            elif command == "/sources":
                for e in assistant.state(thread).get("evidence", []):
                    print(f"[{e['id']}] {e['title']} - {e['url']} ({e['tool']}, turn {e['turn']})")
            elif command == "/approve":
                options["require_approval"] = arg.strip() == "on"
                print(f"Plan approval {'on' if options['require_approval'] else 'off'}")
            elif command == "/fail":
                options["simulate_failure"] = "web_search" if arg.strip() == "on" else ""
                print(f"Simulated web search outage {'on' if options['simulate_failure'] else 'off'}")
            else:
                print("Unknown command. Type /help.")
            continue
        run_turn(assistant, thread, text, options)

    print(f"Bye! Continue later with: python cli.py --thread {thread}")
    assistant.close()


if __name__ == "__main__":
    main()
