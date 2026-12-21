"""
Export the agent's graph as a diagram, generated FROM THE CODE.

  docs/graph.mmd          Mermaid text (GitHub renders this in the README)
  docs/architecture.png   picture (needs Graphviz: `brew install graphviz` on a Mac)

Because the diagram comes from the compiled graph, it can't drift out of sync
with the code.

Run:  python scripts/export_graph.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from research_agent.config import load_settings  # noqa: E402
from research_agent.graph import build_graph  # noqa: E402
from research_agent.nodes import AgentDeps  # noqa: E402
from research_agent.tools import build_registry  # noqa: E402

EDGE_LABELS = {
    ("planner", "human_review"): "approval on",
    ("planner", "researcher"): "new research",
    ("planner", "responder"): "follow-up: reuse sources",
    ("planner", "finalize"): "invalid input",
    ("human_review", "researcher"): "approved / edited",
    ("human_review", "finalize"): "cancelled",
    ("grader", "researcher"): "gaps: search again",
    ("grader", "responder"): "enough evidence",
    ("fact_checker", "responder"): "unsupported claims: rewrite",
    ("fact_checker", "finalize"): "verified",
}
STYLE = {
    "planner": ("#EEEDFE", "#534AB7"), "researcher": ("#EEEDFE", "#534AB7"),
    "grader": ("#FAEEDA", "#854F0B"), "responder": ("#EEEDFE", "#534AB7"),
    "fact_checker": ("#FAEEDA", "#854F0B"), "human_review": ("#E1F5EE", "#0F6E56"),
    "finalize": ("#EFEFEF", "#5E5E5E"),
}
SUBTITLES = {
    "planner": "rewrites follow-ups, plans sub-questions",
    "human_review": "interrupt(): approve / edit / cancel",
    "researcher": "LLM picks tools, safe parallel calls",
    "grader": "enough evidence?",
    "responder": "answer with [n] citations",
    "fact_checker": "checks every claim vs sources",
    "finalize": "adds real source list, saves turn",
}


def main() -> None:
    settings = load_settings()
    app = build_graph(AgentDeps(settings=settings, llm=None, tools=build_registry(settings)))
    graph = app.get_graph()

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "graph.mmd").write_text(graph.draw_mermaid(), encoding="utf-8")
    print("wrote docs/graph.mmd")

    lines = [
        "digraph G {",
        '  graph [rankdir=TB, fontname="Helvetica", nodesep=0.5, ranksep=0.45, pad=0.3, dpi=200];',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, penwidth=1.2];',
        '  edge [fontname="Helvetica", fontsize=9.5, color="#666666", fontcolor="#444444", arrowsize=0.7];',
        '  __start__ [label="User question", shape=box, style="rounded", color="#999999", fontcolor="#444444"];',
        '  __end__ [label="Answer + sources\\n(saved to SQLite checkpoint)", shape=box, style="rounded",'
        ' color="#999999", fontcolor="#444444"];',
    ]
    for node_id in graph.nodes:
        if node_id in STYLE:
            fill, line = STYLE[node_id]
            label = f"<<b>{node_id}</b><br/><font point-size='9.5'>{SUBTITLES[node_id]}</font>>"
            lines.append(f'  {node_id} [label={label}, fillcolor="{fill}", color="{line}", fontcolor="#26215C"];')
    lines.append('  tools [label="Tools\\nweb_search | arxiv_search |\\nknowledge_base_search", shape=folder,'
                 ' style="filled", fillcolor="#E1F5EE", color="#0F6E56", fontsize=10];')
    lines.append('  researcher -> tools [dir=both, style=dashed, color="#0F6E56", label=" tool calls"];')
    lines.append("  {rank=same; researcher; tools}")
    for edge in graph.edges:
        label = EDGE_LABELS.get((edge.source, edge.target), "")
        style = ', style="dashed"' if edge.conditional else ""
        attr = f' [label=" {label}"{style}]' if label else (f" [{style[2:]}]" if style else "")
        lines.append(f"  {edge.source} -> {edge.target}{attr};")
    lines.append("}")
    dot_source = "\n".join(lines)
    (docs / "architecture.dot").write_text(dot_source, encoding="utf-8")

    if shutil.which("dot"):
        subprocess.run(["dot", "-Tpng", str(docs / "architecture.dot"), "-o", str(docs / "architecture.png")],
                       check=True)
        print("wrote docs/architecture.png")
    else:
        print("Graphviz not installed, skipped PNG (brew install graphviz).")


if __name__ == "__main__":
    main()
