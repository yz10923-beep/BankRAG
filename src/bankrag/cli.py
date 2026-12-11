"""bankrag CLI: ingest -> index -> ask / chat / eval."""

from __future__ import annotations

import argparse
import time
import uuid

from . import llm
from .config import SETTINGS


def _print_trace(trace: list[dict]) -> None:
    for step in trace:
        info = {k: v for k, v in step.items() if k not in ("node", "s") and v not in (None, [], "")}
        print(f"  · {step['node']:13s} {step.get('s', 0):5.2f}s {info if info else ''}")


def _review_decision(payload: dict) -> dict:
    """Ask the person at the terminal to approve, edit or reject a draft answer."""
    print("\n=== 待审核的回答 ===\n" + payload["draft"])
    if payload.get("unsupported"):
        print(f"(数字核对未通过：{payload['unsupported']})")
    while True:
        choice = input("\n[a]pprove / [e]dit / [r]eject > ").strip().lower()[:1]
        if choice == "a":
            return {"action": "approve"}
        if choice == "e":
            return {"action": "edit", "text": input("修改后的回答 > ").strip()}
        if choice == "r":
            return {"action": "reject"}


def _graph_turn(app, question: str, thread: str, review: bool) -> dict:
    from .graph import resume, run_turn
    state = run_turn(app, question, thread, review_mode="always" if review else "off")
    while state.get("__interrupt__"):  # the graph paused at the review node
        state = resume(app, thread, _review_decision(state["__interrupt__"][0].value))
    return state


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="bankrag")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="PDFs in data/raw -> data/index/pages.jsonl")
    p.add_argument("--no-tables", action="store_true")

    p = sub.add_parser("index", help="chunk + embed")
    p.add_argument("--chunker", choices=["fixed", "section"], default="section")

    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question")
    p.add_argument("--chunker", default="section")
    p.add_argument("--pipeline", choices=["linear", "graph"], default="graph")
    p.add_argument("--review", action="store_true", help="graph: a person approves the answer")

    p = sub.add_parser("chat", help="multi-turn conversation with the graph (memory per session)")
    p.add_argument("--chunker", default="section")
    p.add_argument("--review", action="store_true")

    p = sub.add_parser("eval-retrieval", help="how much evidence ONE search can reach")
    p.add_argument("--chunker", default="section")
    p.add_argument("--split", default="dev")

    p = sub.add_parser("eval-answers", help="end-to-end accuracy, evidence recall, cost")
    p.add_argument("--chunker", default="section")
    p.add_argument("--pipeline", choices=["linear", "graph"], default="graph")
    p.add_argument("--split", default="dev")

    p = sub.add_parser("check-judge", help="sanity checks on the LLM judges")
    p.add_argument("--split", default="dev")

    p = sub.add_parser("graph", help="print the graph as Mermaid")

    a = ap.parse_args(argv)

    if a.cmd == "ingest":
        from .ingest import ingest_dir
        ingest_dir(SETTINGS.raw_dir, SETTINGS.index_dir / "pages.jsonl", tables=not a.no_tables)
    elif a.cmd == "index":
        from .retrieve import build_index
        print(f"  index written to {build_index(a.chunker)}")
    elif a.cmd == "graph":
        from .graph import Agent, build_graph

        class _NoIndex:
            chunks: list = []
        print(build_graph(Agent(_NoIndex())).get_graph().draw_mermaid())
    elif a.cmd in ("ask", "chat"):
        from .retrieve import Retriever
        r = Retriever(a.chunker)
        if a.cmd == "ask" and a.pipeline == "linear":
            from .pipeline import run_linear
            t0 = time.perf_counter()
            out = run_linear(r, a.question)
            print(out["answer"], "\n\n" + out["context"][:1500])
            print(f"\ntotal {time.perf_counter() - t0:.2f}s | {llm.USAGE.summary()}")
            return
        from .graph import Agent, build_graph
        app = build_graph(Agent(r))
        thread = uuid.uuid4().hex
        if a.cmd == "ask":
            t0 = time.perf_counter()
            state = _graph_turn(app, a.question, thread, a.review)
            print(state["answer"], "\n")
            _print_trace(state.get("trace", []))
            print(f"\ntotal {time.perf_counter() - t0:.2f}s | {llm.USAGE.summary()}")
            return
        print("多轮对话（同一会话内记得上下文）。空行退出。")
        while True:
            q = input("\n你 > ").strip()
            if not q:
                break
            t0 = time.perf_counter()
            state = _graph_turn(app, q, thread, a.review)
            if state.get("standalone") and state["standalone"] != q:
                print(f"（理解为：{state['standalone']}）")
            print(f"\n助手 > {state['answer']}\n({time.perf_counter() - t0:.1f}s, "
                  f"{len(state.get('facts', []))} lookups)")
    else:
        from . import evaluate as ev
        if a.cmd == "eval-retrieval":
            print(ev.eval_retrieval(a.chunker, a.split))
        elif a.cmd == "eval-answers":
            print(ev.eval_answers(a.chunker, a.split, pipeline=a.pipeline))
        elif a.cmd == "check-judge":
            print(ev.check_judge(a.split))
        print(f"\n{llm.USAGE.summary()}")


if __name__ == "__main__":
    main()
