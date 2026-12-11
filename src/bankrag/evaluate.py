"""Evaluation for questions that need more than one retrieval.

Gold evidence is a list of (doc, page): a compare question needs a page from each of two
reports, a dependent question needs the pages of every bank it ranks plus the page of the
final lookup. `evidence_recall` is the share of those pages the system actually looked at,
which shows *why* a pipeline fails: it never saw the evidence, or it saw it and misread it.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from openai import APIError

from . import llm
from .config import SETTINGS
from .generate import NOT_FOUND
from .retrieve import Retriever


@dataclass
class Question:
    id: str
    question: str
    answer: str
    evidence: list[dict]          # one item per fact: {"doc", "page", "pages"}; [] if none
    type: str = "compare"         # compare | rank | dependent | calc | multiturn | unanswerable
    split: str = "dev"            # dev (tune on it) | test (report once)
    answerable: bool = True
    conversation: str = ""        # multi-turn: turns of one conversation share this id
    turn: int = 1
    history: list[str] = field(default_factory=list)  # earlier user turns, in order
    extra: dict = field(default_factory=dict)

    @property
    def pages(self) -> set[tuple[str, int]]:
        """The fact-sheet page of each evidence item (used to build judge contexts)."""
        return {(e["doc"], e["page"]) for e in self.evidence}


def load_questions(path: Path, split: str | None = None) -> list[Question]:
    qs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                known = {k: d.pop(k) for k in list(d) if k in Question.__dataclass_fields__}
                qs.append(Question(**known, extra=d))
    return [q for q in qs if split in (None, "all") or q.split == split]


# --- evidence metrics (pure functions, unit-tested) --------------------------------------

def evidence_recall(seen: list[tuple[str, int, int]], q: Question) -> float | None:
    """Share of the evidence items the system looked at: an item counts if any page that
    carries it was among the chunks read. None if the question has no evidence.

    A lower bound: a page that states the value only in prose (not next to the prior-year
    figure) is not listed as carrying it."""
    if not q.evidence:
        return None
    read = {(d, p) for d, a, b in seen for p in range(a, b + 1)}
    hit = [any((e["doc"], p) in read for p in e.get("pages", [e["page"]])) for e in q.evidence]
    return sum(hit) / len(hit)


def _table(rows: dict[str, list[dict]], cols: list[str]) -> str:
    out = ["| group | n | " + " | ".join(cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    for g, rs in rows.items():
        cells = []
        for c in cols:
            xs = [r[c] for r in rs if r.get(c) is not None]
            cells.append(f"{sum(xs) / len(xs):.3f}" if xs else "–")
        out.append(f"| {g} | {len(rs)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def eval_retrieval(chunker: str, split: str, ks=(5, 10, 20)) -> str:
    """How much of each question's evidence ONE search can reach: the structural ceiling of
    a linear pipeline. Rerank mode, the question as the query, no doc filter."""
    r = Retriever(chunker)
    qs = [q for q in load_questions(SETTINGS.questions, split) if q.evidence]
    llm.embed(["warm-up"], is_query=True)
    by: dict[str, list[dict]] = defaultdict(list)
    for q in qs:
        query = "；".join(q.history + [q.question])
        hits = r.search(query, mode="hybrid", k=max(ks))
        seen = [(h.chunk.doc, h.chunk.page_start, h.chunk.page_end) for h in hits]
        row = {f"evidence@{k}": evidence_recall(seen[:k], q) for k in ks}
        row["all@20"] = float(evidence_recall(seen, q) == 1.0)
        by[q.type].append(row)
        by["ALL"].append(row)
    cols = [f"evidence@{k}" for k in ks] + ["all@20"]
    return (f"## Single-search evidence coverage — chunker={chunker}, split={split}, hybrid\n"
            + _table(dict(by), cols))


# --- LLM judge -------------------------------------------------------------------------

JUDGE_CORRECT = """你是严格的评分员。判断【候选答案】是否正确回答了【问题】，以【参考答案】为准。
- 关键数字必须一致（允许四舍五入和等价单位换算，如 1,234亿元 = 1234亿元 = 123.4十亿元）。
- 多出的无关内容不扣分，但与参考答案矛盾即为错误。
- 候选答案拒答或没给出关键数字即为错误。
只输出 JSON：{"verdict": "correct" 或 "incorrect", "reason": "一句话"}"""

JUDGE_FAITHFUL = """判断【回答】中的每个事实和数字是否都能在【资料】中找到依据（计算结果按算式核对）。
只输出 JSON：{"supported": true 或 false, "unsupported": ["没有依据的说法", ...]}"""


def _json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        return json.loads(text[s : e + 1]) if s >= 0 < e else {}


JUDGE_UNANSWERABLE = """你是严格的评分员。【问题】有一部分或全部无法从资料回答，【参考答案】说明了能回答的部分和缺失的部分。
候选答案判为正确，需要同时满足：
- 明确说明缺失的部分无法回答或资料中没有，而不是编造数字或用其他银行、其他期间代替；
- 如果参考答案给出了能回答部分的数字，候选答案的这些数字与之一致（允许四舍五入）。
只输出 JSON：{"verdict": "correct" 或 "incorrect", "reason": "一句话"}"""


def judge_correct(q: Question, candidate: str) -> bool:
    hist = f"【对话历史（用户此前的问题）】{'；'.join(q.history)}\n" if q.history else ""
    msg = f"{hist}【问题】{q.question}\n【参考答案】{q.answer}\n【候选答案】{candidate}"
    system = JUDGE_CORRECT if q.answerable else JUDGE_UNANSWERABLE
    out = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": msg}],
                   model=SETTINGS.judge_model, json_mode=True, kind="judge")
    return _json(out).get("verdict") == "correct"


def judge_faithful(context: str, candidate: str) -> dict:
    msg = f"【资料】\n{context}\n\n【回答】{candidate}"
    out = llm.chat([{"role": "system", "content": JUDGE_FAITHFUL}, {"role": "user", "content": msg}],
                   model=SETTINGS.judge_model, json_mode=True, kind="judge")
    return _json(out)


def _nudge_numbers(text: str) -> str:
    """Make a plausible fabrication: every number with 3+ digits is scaled by 1.07."""
    def nudge(m: re.Match) -> str:
        raw = m.group(0).replace(",", "")
        val = float(raw) * 1.07
        return f"{val:,.2f}" if "." in raw else f"{round(val):,}"
    return re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{3,}(?:\.\d+)?", nudge, text)


def check_judge(split: str = "dev") -> str:
    """Before trusting the judge, test it on answers whose verdict we already know:
    oracle (the gold answer) must pass; null (a refusal) and wrong (another question's
    gold answer) must fail; for unanswerable questions the gold must pass and a fabricated
    number must fail. The faithfulness judge must accept the gold answer against the gold
    pages and reject the same answer with its numbers nudged by 7%."""
    qs = load_questions(SETTINGS.questions, split)
    ans = [q for q in qs if q.answerable]
    rng = random.Random(0)
    res: dict[str, list[bool]] = {"oracle": [], "null": [], "wrong": [],
                                  "unanswerable_gold": [], "unanswerable_fabricated": []}
    for q in ans:
        other = rng.choice([o for o in ans if o.id != q.id and o.answer != q.answer])
        res["oracle"].append(judge_correct(q, q.answer))
        res["null"].append(not judge_correct(q, NOT_FOUND))
        res["wrong"].append(not judge_correct(q, other.answer))
    for q in qs:
        if not q.answerable:
            res["unanswerable_gold"].append(judge_correct(q, q.answer))
            res["unanswerable_fabricated"].append(
                not judge_correct(q, "根据报告，答案为1.23%，相关数据为4,567百万元。"))
    from .ingest import load_pages
    pages = {(p.doc, p.page): p.text for p in load_pages(SETTINGS.index_dir / "pages.jsonl")}
    res["faith_supported"], res["faith_fabricated"] = [], []
    for q in ans:
        ctx = "\n\n".join(f"【{d} p.{p}】\n{pages[(d, p)][:2500]}" for d, p in sorted(q.pages))
        res["faith_supported"].append(bool(judge_faithful(ctx, q.answer).get("supported")))
        fake = _nudge_numbers(q.answer)
        if fake != q.answer:
            res["faith_fabricated"].append(not judge_faithful(ctx, fake).get("supported", True))
    lines = ["## Judge sanity (share of verdicts that match the known label)"]
    for name, v in res.items():
        lines.append(f"- {name}: {sum(v)}/{len(v)} = {sum(v) / max(len(v), 1):.2f}")
    return "\n".join(lines)


# --- end-to-end ------------------------------------------------------------------------

PIPELINES = ("linear", "graph")


def eval_answers(chunker: str, split: str, pipeline: str = "graph") -> str:
    """linear: one search + one generation (pipeline.run_linear). graph: the LangGraph
    workflow (graph.py). Multi-turn questions are run as conversations: in the graph, turns
    share a checkpointer thread; a turn whose earlier turns weren't scored in this run
    (a different split, or history-only turns) gets them replayed, unscored, first."""
    if pipeline not in PIPELINES:
        raise ValueError(f"pipeline must be one of {PIPELINES}")
    from .pipeline import run_linear

    r = Retriever(chunker)
    qs = load_questions(SETTINGS.questions, split)
    SETTINGS.runs_dir.mkdir(exist_ok=True)
    llm.embed(["warm-up"], is_query=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    app = None
    if pipeline == "graph":
        from .graph import Agent, build_graph, run_turn, summarize
        app = build_graph(Agent(r))
    run_path = SETTINGS.runs_dir / f"{stamp}_{chunker}_{pipeline}_{split}.jsonl"
    by: dict[str, list[dict]] = defaultdict(list)
    totals: list[float] = []
    errors: list[str] = []
    turns_done: dict[str, int] = defaultdict(int)  # graph thread -> turns already run

    def run_graph_turn(q: Question) -> dict:
        thread = f"{stamp}-{q.conversation or q.id}"
        for t in range(turns_done[thread], len(q.history)):  # replay unscored history
            run_turn(app, q.history[t], thread)
            turns_done[thread] += 1
        out = summarize(run_turn(app, q.question, thread))
        turns_done[thread] += 1
        return out

    with run_path.open("w", encoding="utf-8") as f:
        def one(q: Question) -> None:
            retries0 = llm.USAGE.retries
            tok0 = llm.USAGE.tokens_in + llm.USAGE.tokens_out
            t0 = time.perf_counter()
            if pipeline == "linear":
                out = run_linear(r, q.question, history=q.history)
            else:
                out = run_graph_turn(q)
            total = time.perf_counter() - t0
            tokens = llm.USAGE.tokens_in + llm.USAGE.tokens_out - tok0  # before judging
            correct = judge_correct(q, out["answer"])
            faith = (judge_faithful(out["context"], out["answer"])
                     if q.answerable and not out["refused"] else {})
            row = {"correct": float(correct),
                   "faithful": float(bool(faith.get("supported"))) if faith else None,
                   "evidence_recall": evidence_recall(out["seen"], q),
                   "lookups": float(out["lookups"]), "rounds": float(out["rounds"]),
                   "tokens": float(tokens), "api_retries": float(llm.USAGE.retries - retries0),
                   "total_s": total}
            by[q.type].append(row)
            by["ALL"].append(row)
            totals.append(total)
            f.write(json.dumps({"id": q.id, "question": q.question, "history": q.history,
                                "standalone": out.get("standalone", ""), "gold": q.answer,
                                "answer": out["answer"], "context": out["context"],
                                "unsupported": faith.get("unsupported", []),
                                "trace": [{k2: v for k2, v in x.items() if k2 != "s"}
                                          for x in out["trace"]], **row},
                               ensure_ascii=False, default=str) + "\n")
            ev_ = row["evidence_recall"]
            print(f"  {'OK ' if correct else 'XX '}{q.id:12s} evidence "
                  f"{'–' if ev_ is None else f'{ev_:.2f}'} lookups {out['lookups']:>2} "
                  f"{total:5.1f}s  {q.question[:36]}")

        for q in qs:
            try:
                one(q)
            except APIError as e:  # provider failure after retries: not a score, not a crash
                errors.append(q.id)
                f.write(json.dumps({"id": q.id, "error": f"{type(e).__name__}: {e}"[:300]},
                                   ensure_ascii=False) + "\n")
                print(f"  ERR {q.id} {type(e).__name__}: excluded from scores")
    cols = ["correct", "faithful", "evidence_recall", "lookups", "rounds", "tokens",
            "api_retries", "total_s"]
    totals.sort()
    pct = (lambda p_: totals[min(len(totals) - 1, int(p_ * len(totals)))]) if totals else None
    latency = f"latency p50 {pct(0.5):.2f}s, p95 {pct(0.95):.2f}s" if totals else ""
    err = (f"\n!! {len(errors)} question(s) failed on API errors and are EXCLUDED from the "
           f"table: {errors}. Re-run before quoting these numbers." if errors else "")
    return (f"## Answers — chunker={chunker}, pipeline={pipeline}, split={split}\n"
            f"run log: {run_path}{err}\n" + _table(dict(by), cols)
            + f"\n\n{latency}\n{llm.USAGE.summary()}")
