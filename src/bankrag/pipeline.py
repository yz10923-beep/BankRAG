"""The linear baseline, plus two helpers the graph reuses.

- run_linear: retrieve (hybrid + LLM rerank) -> generate, once. It sees one top-k list, so
  a question whose evidence sits in two reports, or whose second lookup depends on the
  first answer, is out of its reach by construction. It is the baseline graph.py is
  measured against.
- unsupported_numbers: a deterministic check that every number in an answer appears in
  the evidence or follows from it by arithmetic or a unit change.
- rewrite_query: rewrites a lookup into report terminology after a miss.
"""

from __future__ import annotations

import itertools
import json
import re
import time

from . import llm
from .generate import answer, format_context
from .retrieve import Retriever

K = 5  # chunks given to the generator


# --- deterministic number check -------------------------------------------------------

_CITE = re.compile(r"\[\d+\]")
_DATE = re.compile(r"(?:19|20)\d{2}\s*年(?:度)?|\d{1,2}\s*月\s*\d{1,2}\s*日|\d{1,2}\s*月|\d{1,2}\s*日")
_NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def _numbers(text: str) -> list[tuple[str, float]]:
    """(as written, absolute value) for every number; signs and brackets are dropped because
    reports write a decrease as (8,070), -8,070 or 减少8,070."""
    return [(m, float(m.replace(",", ""))) for m in _NUM.findall(text)]


def _decimals(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def _close(x: float, target: str, value: float) -> bool:
    """x matches a number written as `target`, allowing for rounding at its precision."""
    tol = 0.5 * 10 ** -_decimals(target) + 1e-9
    return abs(abs(x) - value) <= tol * 1.01 or (value > 0 and abs(abs(x) - value) / value < 5e-4)


def unsupported_numbers(answer_text: str, context: str) -> list[str]:
    """Numbers in the answer that neither appear in the context nor follow from it.

    Operands grow as numbers are accepted, so a chain such as "合计45,516 ... 占比
    45,516÷66,631≈68.31%" passes: the sum is derived first, then used for the ratio."""
    ans = _DATE.sub(" ", _CITE.sub(" ", answer_text))
    ctx_vals = {v for _, v in _numbers(context)}
    scales = [10.0 ** k for k in range(-4, 5)]
    todo = [(s, v) for s, v in _numbers(ans)
            if len(s.replace(",", "").replace(".", "")) >= 3 or "." in s]  # skip small ints
    operands = {v for _, v in todo if v in ctx_vals}

    def derivable(s: str, v: float) -> bool:
        for a, b in itertools.product(sorted(operands), repeat=2):
            cands = [a + b, a - b, a * b, a * b / 100]
            if b:
                cands += [a / b, a / b * 100, (a - b) / b * 100]
            if any(_close(x * k, s, v) for x in cands for k in (1.0, 100.0, 0.01)):
                return True
        return False

    changed = True
    while changed and todo:  # repeat while new numbers are accepted (chained arithmetic)
        changed = False
        for item in list(todo):
            s, v = item
            if any(_close(c * k, s, v) for c in ctx_vals for k in scales) or derivable(s, v):
                todo.remove(item)
                operands.add(v)
                changed = True
    return [s for s, _ in todo]


# --- query rewriting -------------------------------------------------------------------

REWRITE_SYSTEM = """你帮检索系统改写查询。用户的问题在银行年报里没有直接检索到答案。
请把问题改写成年报里会出现的正式用语（例如"给股东挣了多少钱"→"归属于本行股东的净利润"，
"坏账"→"不良贷款率"，"存款利率"→"平均付息率"），保留银行名称、年份和口径（本集团/本行）。
不要猜测答案，不要加入问题里没有的信息。
只输出 JSON：{"query": "改写后的查询"}"""


def rewrite_query(question: str, previous: str) -> str:
    out = llm.chat([{"role": "system", "content": REWRITE_SYSTEM},
                    {"role": "user", "content": f"原问题：{question}\n上一次的查询：{previous}"}],
                   json_mode=True, kind="rewrite")
    try:
        q = json.loads(out[out.find("{") : out.rfind("}") + 1]).get("query", "")
    except ValueError:
        q = ""
    return q.strip() or question


def run_linear(retriever: Retriever, question: str, history: list[str] | None = None,
               k: int = K) -> dict:
    """One retrieval, one generation. A linear pipeline has no conversation memory, so for
    a follow-up turn the earlier user turns are prepended to the question: that is the
    best a stateless pipeline can do."""
    q = question
    if history:
        q = "对话历史（用户此前的问题）：" + "；".join(history) + f"\n当前问题：{question}"
    t0 = time.perf_counter()
    hits = retriever.search(q, mode="rerank", k=k)
    t1 = time.perf_counter()
    a = answer(q, hits)
    return {"answer": a.text, "refused": a.refused, "context": format_context(hits),
            "seen": [(h.chunk.doc, h.chunk.page_start, h.chunk.page_end) for h in hits],
            "lookups": 1, "rounds": 1,
            "trace": [{"node": "retrieve+rerank", "s": t1 - t0},
                      {"node": "generate", "refused": a.refused, "s": time.perf_counter() - t1}]}
