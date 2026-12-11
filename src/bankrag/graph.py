"""Analyst workflow over several annual reports, as a LangGraph StateGraph.

The questions this answers can't be done with one retrieval: the evidence is in several
reports ("招商和平安谁的不良率高"), or a later lookup depends on an earlier result ("净利润
增速最快的那家，它的拨备覆盖率"), or the question only makes sense with the conversation
("那上一年呢？"). The graph:

    START -> contextualize -> plan --(lookups)--> extract x N (parallel, Send) -> calculate -+
                               ^  \\--(calcs only)-----------------------------> calculate -+
                               |   \\--(done / out of rounds)--> compose -> verify            |
                               +-------------------------------------------------------------+
    verify --(numbers ok)--> review --> respond -> END
           \\--(unsupported, 1st time)--> compose (with feedback)
    review: interrupt() for a human decision when review is on (approve / edit / reject)

- contextualize: rewrites a follow-up into a standalone question using the conversation,
  which the checkpointer keeps per thread_id.
- plan: an LLM planner that never answers and never does arithmetic. Each round it reads
  what is known so far and emits structured lookups ({bank, period, metric}) and
  calculations (expressions over fact ids). Dependent questions take two rounds: round 1
  gathers and ranks, round 2 looks up for the winner.
- extract: one branch per lookup, run in parallel. Each searches only that bank's report
  (doc filter), reranks, and has the LLM read a single value with its source page. On a
  miss it rewrites the query once and retries.
- calculate: a deterministic calculator (AST-checked arithmetic, plus argmax/argmin), so no
  number in the answer is the model's mental math.
- compose: writes the answer only from facts and calculator results, with citations, and
  states what is missing.
- verify: every number in the answer must come from a fact or calculation (pipeline.py).
- review: human-in-the-loop compliance gate, using LangGraph's interrupt + checkpointer.
"""

from __future__ import annotations

import ast
import json
import operator
import re
import time
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from . import llm
from .generate import NOT_FOUND
from .pipeline import rewrite_query, unsupported_numbers
from .retrieve import Hit, Retriever

MAX_ROUNDS = 4          # plan rounds per turn
MAX_LOOKUPS = 12        # per turn, against a runaway planner
MAX_REGENERATIONS = 1
POOL, K = 20, 5         # hybrid candidates per lookup, chunks the extractor reads
HISTORY_TURNS = 6       # messages the contextualizer sees


# --- state -------------------------------------------------------------------------------

def _acc(left: list | None, right: list | None) -> list:
    """Append reducer that a new turn can reset: an update of None clears the list. The
    conversation persists in the checkpointer, but facts and traces are per turn."""
    if right is None:
        return []
    return (left or []) + right


class AgentState(TypedDict, total=False):
    messages: Annotated[list, operator.add]  # the conversation, kept across turns
    question: str                            # this turn, as typed
    standalone: str                          # this turn, made self-contained
    review_mode: str                         # "off" | "always"
    rounds: int
    pending: list                            # lookups the planner asked for this round
    pending_calcs: list
    missing: Annotated[list, _acc]           # what the planner says the reports lack
    facts: Annotated[list, _acc]             # one per lookup, found or not
    calcs: Annotated[list, _acc]
    answer: str
    verify_errors: list
    regenerations: int
    feedback: str
    review: dict                             # the reviewer's decision, if any
    trace: Annotated[list, _acc]


def new_turn(question: str, review_mode: str = "off") -> dict:
    """Input for one conversation turn: resets per-turn fields, appends the user message."""
    return {"question": question, "messages": [{"role": "user", "content": question}],
            "review_mode": review_mode, "rounds": 0, "pending": [], "pending_calcs": [],
            "missing": None, "facts": None, "calcs": None, "trace": None, "answer": "",
            "verify_errors": [], "regenerations": 0, "feedback": "", "review": {},
            "standalone": question}


# --- the calculator ------------------------------------------------------------------------

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow}
_FUNCS = {"abs": abs, "round": round, "max": max, "min": min, "sum": lambda *a: sum(a),
          "avg": lambda *a: sum(a) / len(a)}


def calculate(expr: str, env: dict[str, float]) -> float | str:
    """Evaluate arithmetic over named values without eval(). argmax/argmin return the
    *name* of the winning argument, so the planner can pick "the bank with the highest
    X" without comparing numbers itself."""
    def ev(n: ast.AST) -> Any:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise ValueError(f"unknown name {n.id}")
            return env[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in _BINOPS:
            return _BINOPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            name = n.func.id
            if name in ("argmax", "argmin"):
                if not all(isinstance(a, ast.Name) for a in n.args):
                    raise ValueError(f"{name} takes names")
                vals = {a.id: ev(a) for a in n.args}
                return (max if name == "argmax" else min)(vals, key=vals.get)
            if name in _FUNCS:
                return _FUNCS[name](*[ev(a) for a in n.args])
        raise ValueError(f"not allowed: {ast.dump(n)[:60]}")
    return ev(ast.parse(expr, mode="eval"))


# --- prompts -------------------------------------------------------------------------------

CONTEXTUALIZE = """把用户在多轮对话中的最新一句话改写成一个独立、完整的问题：补全省略的银行名称、
年份或日期、指标和比较对象，使不看对话也能理解。不要回答问题，不要加入对话里没有的信息。
只输出 JSON：{"question": "改写后的问题"}"""

PLAN = """你是银行年报分析的规划器。你不回答问题，也不做任何计算，只决定下一步要查哪些数据、算哪些式子。

可用的年报（每份含当年和上年的对比数据）：{corpus}
其他银行、其他年份或季度的数据都不在资料中。

每一轮输出 JSON：
{{"lookups": [{{"id": "L1", "bank": "招商银行", "period": "2025年", "metric": "不良贷款率"}}],
  "calcs": [{{"id": "C1", "expr": "(L1-L2)/L2*100", "desc": "招商银行归母净利润同比增速(%)"}}],
  "missing": ["资料中没有的内容，例如：交通银行不在资料中"],
  "done": false}}

规则：
1. lookup 一次只查一个银行、一个期间、一个指标。期间写"2025年"或"2024年"（年末时点指标同样这样写）。
   指标用年报常用名称，例如：营业收入、归属于本行股东的净利润（或归属于母公司股东的净利润）、总资产、
   加权平均净资产收益率、成本收入比、净息差、不良贷款率、拨备覆盖率、核心一级资本充足率、资本充足率。
2. 任何比较、差值、增速、合计、平均、倍数、排名都用 calcs 计算，不要自己算。expr 只能用已有或本轮的
   L/C 编号、数字、+ - * / ( )，以及 max min sum avg abs round argmax argmin。
   argmax(C1,C2,...) 返回取值最大的那个编号，用于"增速最快的那家"这类选择。
3. 依赖上一步结果的问题分轮做：先查齐数据并用 argmax/argmin 选出对象，等下一轮看到结果后再查该对象的指标。
4. 不要重复查已经查到的数据。资料中没有的银行或期间不要查，写进 missing。
5. 需要的数据和计算都齐了（或确定无法获得）时，输出 "done": true，lookups 和 calcs 为空。
6. 单位：【已查到的数据】里的金额已统一为百万元，比率为 %。需要亿元时在 expr 里显式除以 100，
   例如 "(L1+L2)/100"；desc 里写的单位必须和 expr 实际算出的单位一致。"""

EXTRACT = """你从银行年报片段中读取一个指标的数值。
要读取：{bank} {period} 的「{metric}」。
- 只读与要求一致的口径：优先本集团（合并）口径；注意列对应的年份或日期，"上年"列不是当年。
- 指标名可能略有不同（例如"净息差"也写作"净利息收益率"，"不良贷款率"也写作"不良贷款比率"），
  意思相同即可，并在 label 里写出资料中的原名。
- 只读资料里明确写出的数，不要计算或估计。资料里没有明确给出所求年份的数值时 found=false：
  不要把另一年的数当作所求年份的数，也不要根据"较上年增加/下降多少"倒推。
- column 写这个数所在的列头或日期原文（例如"2024年12月31日"、"2025年"）；如果数出现在正文句子里，
  写句中修饰它的时间词（例如"2025年末"、"上年末"）。
只输出 JSON：{{"found": true/false, "value": "数值原文，如 1,234.56 或 0.94", "unit": "百万元/亿元/%/...",
"column": "列头或时间词原文", "label": "资料中的指标名", "source": 片段编号,
"quote": "包含该数值的原文短句或表格行"}}"""

COMPOSE = f"""你是银行年报分析助手，根据【已查到的数据】和【计算结果】回答用户的问题。
1. 只使用给出的数据和计算结果，不要使用其他知识，不要自己计算新的数字。
2. 引用数据时在后面标注编号，例如"不良贷款率为0.94% [1]"；计算结果保留两位小数。
   计算结果后面显示的单位就是它的单位（两个百分比相减的单位是"个百分点"）；没有显示单位时按 desc 理解，
   换算单位时写明换算（例如 590,709百万元 = 5,907.09亿元）。
3. 先给结论，再列出所用数据。
4. 如果问题的一部分在资料中找不到（见【缺失】或 found=false 的数据），明确说明"报告中未找到……"，
   能回答的部分照常回答；如果完全无法回答，只回答"{NOT_FOUND}"并说明缺少什么。"""


# --- nodes ---------------------------------------------------------------------------------

def _json(text: str) -> dict:
    try:
        return json.loads(text[text.find("{"): text.rfind("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return {}


def parse_value(raw: str) -> float | None:
    """'1,234.56' -> 1234.56; '(410)' and '-410' -> -410; '0.94%' -> 0.94."""
    s = str(raw).strip().replace(",", "").replace("，", "").rstrip("%％")
    neg = s.startswith("(") and s.endswith(")") or s.startswith("（") and s.endswith("）")
    s = s.strip("()（）")
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


_YEAR = re.compile(r"(?:19|20)\d{2}")
_PREV_WORDS = ("上年", "上期", "上一年", "去年", "期初", "年初")
_THIS_WORDS = ("本年", "本期", "报告期", "期末", "年末", "当年", "今年")


def column_matches(column: str, period: str, report_year: int) -> bool:
    """Does the column (or time word) the extractor says it read belong to the requested
    period? An explicit year must be exactly the one asked for ("2025年较2024年增减" is
    not a value column). Without a year, relative words are resolved against the report's
    year; previous-period words are checked first, since "上年末" also contains "年末"."""
    col = re.sub(r"\s+", "", str(column or ""))
    asked = _YEAR.search(period or "")
    if not col or not asked:
        return False
    want = int(asked.group(0))
    years = {int(y) for y in _YEAR.findall(col)}
    if years:
        return years == {want}
    if any(w in col for w in _PREV_WORDS):
        return want == report_year - 1
    if any(w in col for w in _THIS_WORDS):
        return want == report_year
    return False


_MONEY_TO_MILLION = {"元": 1e-6, "千元": 1e-3, "万元": 1e-2, "百万元": 1.0, "亿元": 100.0,
                     "十亿元": 1000.0}


def normalize_unit(value: float, unit: str) -> tuple[float, str]:
    """Amounts to 百万元 (the unit most report tables use), ratios to %. Planner and
    calculator then never mix 亿元 with 百万元."""
    u = re.sub(r"人民币|\s", "", str(unit or ""))
    if u in _MONEY_TO_MILLION:
        return value * _MONEY_TO_MILLION[u], "百万元"
    if u in ("%", "％", "百分比"):
        return value, "%"
    return value, u


def clean_raw(raw: str, unit: str) -> str:
    """'1.05%' with unit '%' -> '1.05', so the display isn't '1.05%%'."""
    r = str(raw).strip()
    for suffix in (unit, "%", "％"):
        if suffix and r.endswith(suffix):
            r = r[: -len(suffix)].strip()
    return r


def calc_unit(expr: str, units: dict[str, str]) -> str | None:
    """The unit of an expression's result, or None if it has none or can't be told.
    百万元 + 百万元 -> 百万元; % - % -> 个百分点; X / 100 with X in 百万元 -> 亿元;
    X / constant keeps X's unit (an average); growth rates and ratios -> None."""
    def u(n: ast.AST) -> str | None:
        if isinstance(n, ast.Expression):
            return u(n.body)
        if isinstance(n, ast.Constant):
            return "const"
        if isinstance(n, ast.Name):
            return units.get(n.id)
        if isinstance(n, ast.UnaryOp):
            return u(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = u(n.left), u(n.right)
            if isinstance(n.op, (ast.Add, ast.Sub)):
                if a == b and a not in (None, "const"):
                    return "个百分点" if a == "%" and isinstance(n.op, ast.Sub) else a
                return None
            if isinstance(n.op, ast.Div) and b == "const" and a not in (None, "const"):
                if a == "百万元" and getattr(n.right, "value", None) == 100:
                    return "亿元"
                return a
            return None
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id in ("sum", "max", "min", "avg", "abs", "round"):
                args = [u(x) for x in n.args[:1 if n.func.id == "round" else None]]
                if args and all(x == args[0] for x in args) and args[0] not in (None, "const"):
                    return args[0]
        return None
    try:
        out = u(ast.parse(expr, mode="eval"))
    except SyntaxError:
        return None
    return None if out == "const" else out


def _num(v: float) -> str:
    return f"{v:,.2f}" if abs(v) >= 1000 else f"{v:.4f}"


def _fact_line(n: int, f: dict) -> str:
    if not f.get("found"):
        why = f"（{f['reason']}）" if f.get("reason") else ""
        return f"{f['id']}: {f['bank']} {f['period']} {f['metric']} = 未找到{why}"
    shown = f"{f['raw']}{f['unit']}"
    if f.get("raw_unit") and f["raw_unit"] != f["unit"]:  # converted: show both
        shown = f"{_num(f['value'])}{f['unit']}（原文：{f['raw']}{f['raw_unit']}）"
    return (f"[{n}] {f['id']}: {f['bank']} {f['period']} {f['metric']} = {shown}"
            f"（资料原名：{f['label']}；列：{f.get('column', '')}；来源：{f['doc']} p.{f['page']}）")


def evidence_text(facts: list[dict], calcs: list[dict], missing: list[str]) -> str:
    """What compose and verify see: numbered facts, calculator results, gaps."""
    lines = ["【已查到的数据】"] + [_fact_line(n, f) for n, f in enumerate(facts, 1)]
    if calcs:
        lines.append("【计算结果】")
        for c in calcs:
            val = c.get("value")
            shown = (_num(val) + (c.get("unit") or "")) if isinstance(val, float) else str(val)
            lines.append(f"{c['id']}: {c.get('desc', '')} = {shown}" if "error" not in c
                         else f"{c['id']}: {c.get('desc', '')} 计算失败（{c['error']}）")
    if missing:
        lines.append("【缺失】" + "；".join(missing))
    return "\n".join(lines)


class Agent:
    def __init__(self, retriever: Retriever) -> None:
        self.r = retriever
        self.banks = sorted({c.doc.split("_")[0] for c in retriever.chunks})
        self.docs = sorted({c.doc for c in retriever.chunks})

    # contextualize ------------------------------------------------------------------------
    def contextualize(self, s: AgentState) -> dict:
        history = s.get("messages", [])[:-1][-HISTORY_TURNS:]
        if not history:
            return {"standalone": s["question"]}
        t0 = time.perf_counter()
        convo = "\n".join(f"{'用户' if m['role'] == 'user' else '助手'}：{m['content'][:300]}"
                          for m in history)
        out = _json(llm.chat([{"role": "system", "content": CONTEXTUALIZE},
                              {"role": "user", "content": f"【对话】\n{convo}\n\n【最新一句】{s['question']}"}],
                             json_mode=True, kind="contextualize"))
        q = (out.get("question") or "").strip() or s["question"]
        return {"standalone": q, "trace": [{"node": "contextualize", "standalone": q,
                                            "s": time.perf_counter() - t0}]}

    # plan ---------------------------------------------------------------------------------
    def plan(self, s: AgentState) -> dict:
        t0 = time.perf_counter()
        known = evidence_text(s.get("facts", []), s.get("calcs", []), s.get("missing", []))
        msg = f"【问题】{s['standalone']}\n\n{known}\n\n这是第 {s['rounds'] + 1} 轮（最多 {MAX_ROUNDS} 轮）。"
        system = PLAN.format(corpus="、".join(self.docs))
        out = _json(llm.chat([{"role": "system", "content": system}, {"role": "user", "content": msg}],
                             json_mode=True, kind="plan"))
        done_ids = {f["id"] for f in s.get("facts", [])} | {c["id"] for c in s.get("calcs", [])}
        have = {(f["bank"], f["period"], f["metric"]) for f in s.get("facts", [])}
        budget = MAX_LOOKUPS - len(s.get("facts", []))
        lookups = []
        for lk in out.get("lookups") or []:
            if not isinstance(lk, dict) or not all(lk.get(k) for k in ("id", "bank", "period", "metric")):
                continue
            key = (lk["bank"], lk["period"], lk["metric"])
            if lk["id"] in done_ids or key in have or len(lookups) >= budget:
                continue
            have.add(key)
            lookups.append({k: str(lk[k]) for k in ("id", "bank", "period", "metric")})
        calcs = [c for c in out.get("calcs") or []
                 if isinstance(c, dict) and c.get("id") and c.get("expr") and c["id"] not in done_ids]
        missing = [m for m in out.get("missing") or [] if isinstance(m, str)
                   and m not in s.get("missing", [])]
        return {"pending": lookups, "pending_calcs": calcs, "missing": missing,
                "rounds": s["rounds"] + 1,
                "trace": [{"node": "plan", "round": s["rounds"] + 1,
                           "lookups": [f"{l['id']} {l['bank']}{l['period']}{l['metric']}" for l in lookups],
                           "calcs": [f"{c['id']}={c['expr']}" for c in calcs],
                           "done": bool(out.get("done")), "s": time.perf_counter() - t0}]}

    # extract (one parallel branch per lookup) ---------------------------------------------
    def _read(self, lk: dict, query: str) -> tuple[dict, list[Hit]]:
        cands = self.r.search(query, mode="hybrid", k=POOL, doc_filter=lk["bank"])
        if not cands:
            return {}, []
        ranked = llm.rerank(query, [h.chunk.display for h in cands], top_n=K)
        hits = [cands[i] for i, _ in ranked]
        blocks = "\n\n".join(f"[{n}] 来源：{h.chunk.doc} p.{h.chunk.page_start}\n{h.chunk.display}"
                             for n, h in enumerate(hits, 1))
        out = _json(llm.chat([{"role": "system", "content": EXTRACT.format(**lk)},
                              {"role": "user", "content": f"【资料】\n{blocks}"}],
                             json_mode=True, kind="extract"))
        return out, hits

    def extract(self, lk: dict) -> dict:
        t0 = time.perf_counter()
        fact = {**lk, "found": False}
        if lk["bank"] not in self.banks:
            fact["reason"] = "该银行不在资料中"
            return {"facts": [fact], "trace": [{"node": "extract", "id": lk["id"], "found": False,
                                                "reason": fact["reason"], "s": 0.0}]}
        query = f"{lk['bank']}{lk['period']}{lk['metric']}"
        out, hits = self._read(lk, query)
        read, why = self._accept(lk, out, hits)
        tries, rejected = 1, []
        if read is None:  # corrective retry: report terminology, same bank
            if why:
                rejected.append(why)
            query = rewrite_query(query, query)
            out, hits2 = self._read(lk, query)
            hits, tries = hits2 or hits, 2
            read, why = self._accept(lk, out, hits)
            if read is None and why:
                rejected.append(why)
        if read is not None:
            fact.update(found=True, **read)
        elif rejected:
            fact["reason"] = rejected[-1]
        fact["seen"] = [(h.chunk.doc, h.chunk.page_start, h.chunk.page_end) for h in hits]
        return {"facts": [fact], "trace": [{"node": "extract", "id": lk["id"], "query": query,
                                            "tries": tries, "found": fact["found"],
                                            "value": fact.get("raw"), "column": fact.get("column"),
                                            "rejected": rejected, "page": fact.get("page"),
                                            "s": time.perf_counter() - t0}]}

    @staticmethod
    def _accept(lk: dict, out: dict, hits: list[Hit]) -> tuple[dict | None, str]:
        """Check the extractor's structured output before it becomes a fact. Returns
        (fact fields, "") if accepted, else (None, reason); reason "" means simply not found."""
        if not out.get("found"):
            return None, ""
        value = parse_value(out.get("value", ""))
        src = out.get("source")
        hit = hits[int(src) - 1] if isinstance(src, (int, str)) and str(src).isdigit() \
            and 1 <= int(src) <= len(hits) else (hits[0] if hits else None)
        if value is None or hit is None:
            return None, f"无法解析数值：{out.get('value')}"
        report_year = int(m.group(0)) if (m := _YEAR.search(hit.chunk.doc)) else 0
        column = str(out.get("column", ""))
        if not column_matches(column, lk["period"], report_year):
            return None, f"列与所查期间不符：{lk['period']} ≠ 「{column}」"
        raw_unit = str(out.get("unit", ""))
        norm, unit = normalize_unit(value, raw_unit)
        return {"value": norm, "unit": unit, "raw": clean_raw(out.get("value", ""), raw_unit),
                "raw_unit": raw_unit, "column": column, "label": out.get("label", lk["metric"]),
                "quote": str(out.get("quote", ""))[:200], "doc": hit.chunk.doc,
                "page": hit.chunk.page_start, "chunk": hit.chunk.id}, ""

    # calculate ----------------------------------------------------------------------------
    def calculate(self, s: AgentState) -> dict:
        env = {f["id"]: f["value"] for f in s.get("facts", []) if f.get("found")}
        env.update({c["id"]: c["value"] for c in s.get("calcs", [])
                    if isinstance(c.get("value"), (int, float))})
        units = {f["id"]: f.get("unit", "") for f in s.get("facts", []) if f.get("found")}
        units.update({c["id"]: c.get("unit") for c in s.get("calcs", [])})
        results = []
        for c in s.get("pending_calcs", []):
            r = {"id": c["id"], "expr": c["expr"], "desc": c.get("desc", "")}
            try:
                val = calculate(c["expr"], env)
                r["value"] = float(val) if isinstance(val, (int, float)) else val
                if isinstance(r["value"], float):
                    env[c["id"]] = r["value"]
                    r["unit"] = units[c["id"]] = calc_unit(c["expr"], units)
            except (ValueError, ZeroDivisionError, TypeError, SyntaxError) as e:
                r["error"] = str(e)[:100]
            results.append(r)
        return {"calcs": results, "pending_calcs": [],
                "trace": [{"node": "calculate", "results": {r["id"]: r.get("value", r.get("error"))
                                                            for r in results}}]}

    # compose / verify ---------------------------------------------------------------------
    def compose(self, s: AgentState) -> dict:
        t0 = time.perf_counter()
        ev = evidence_text(s.get("facts", []), s.get("calcs", []), s.get("missing", []))
        user = f"{ev}\n\n【问题】{s['standalone']}"
        if s.get("feedback"):
            user += f"\n\n【上一次回答的问题】{s['feedback']}"
        text = llm.chat([{"role": "system", "content": COMPOSE}, {"role": "user", "content": user}],
                        kind="compose").strip()
        return {"answer": text, "feedback": "",
                "trace": [{"node": "compose", "s": time.perf_counter() - t0}]}

    def verify(self, s: AgentState) -> dict:
        ev = evidence_text(s.get("facts", []), s.get("calcs", []), s.get("missing", []))
        bad = unsupported_numbers(s["answer"], ev)
        update: dict[str, Any] = {"verify_errors": bad, "trace": [{"node": "verify", "unsupported": bad}]}
        if bad and s.get("regenerations", 0) < MAX_REGENERATIONS:
            update["feedback"] = ("以下数字在数据和计算结果中找不到依据：" + "、".join(bad)
                                  + "。只能使用给出的数据和计算结果。")
            update["regenerations"] = s.get("regenerations", 0) + 1
        return update

    # human review -------------------------------------------------------------------------
    def review(self, s: AgentState) -> dict:
        """Pauses the graph and hands the draft to a person. The checkpointer saves the
        state, the caller resumes with Command(resume={"action": ..., "text": ...})."""
        if s.get("review_mode") != "always":
            return {}
        decision = interrupt({"draft": s["answer"], "question": s["standalone"],
                              "unsupported": s.get("verify_errors", [])})
        action = (decision or {}).get("action", "reject")
        answer = {"approve": s["answer"], "edit": (decision or {}).get("text") or s["answer"]}.get(
            action, "该回答未通过人工审核，已撤回。")
        return {"answer": answer, "review": {"action": action},
                "trace": [{"node": "review", "action": action}]}

    def respond(self, s: AgentState) -> dict:
        return {"messages": [{"role": "assistant", "content": s["answer"]}]}


# --- routers -------------------------------------------------------------------------------

def route_after_plan(s: AgentState) -> Any:
    if s.get("pending") and s["rounds"] <= MAX_ROUNDS:
        return [Send("extract", lk) for lk in s["pending"]]  # parallel fan-out
    if s.get("pending_calcs") and s["rounds"] <= MAX_ROUNDS:
        return "calculate"
    return "compose"


def route_after_calculate(s: AgentState) -> str:
    return "plan" if s["rounds"] < MAX_ROUNDS else "compose"


def route_after_verify(s: AgentState) -> str:
    return "compose" if s.get("feedback") else "review"


def build_graph(agent: Agent, checkpointer: Any = None):
    g = StateGraph(AgentState)
    g.add_node("contextualize", agent.contextualize)
    g.add_node("plan", agent.plan)
    g.add_node("extract", agent.extract)
    g.add_node("calculate", agent.calculate)
    g.add_node("compose", agent.compose)
    g.add_node("verify", agent.verify)
    g.add_node("review", agent.review)
    g.add_node("respond", agent.respond)

    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "plan")
    g.add_conditional_edges("plan", route_after_plan, ["extract", "calculate", "compose"])
    g.add_edge("extract", "calculate")  # runs once, after every parallel branch has finished
    g.add_conditional_edges("calculate", route_after_calculate, ["plan", "compose"])
    g.add_edge("compose", "verify")
    g.add_conditional_edges("verify", route_after_verify, ["compose", "review"])
    g.add_edge("review", "respond")
    g.add_edge("respond", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


# --- running a turn ------------------------------------------------------------------------

def run_turn(app, question: str, thread_id: str, review_mode: str = "off") -> dict:
    """One user turn. Conversation memory lives in the checkpointer under thread_id, so
    the next call with the same thread_id sees this turn. If review is on, the result has
    "__interrupt__" and the caller must resume()."""
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    return app.invoke(new_turn(question, review_mode), config=cfg)


def resume(app, thread_id: str, decision: dict) -> dict:
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    return app.invoke(Command(resume=decision), config=cfg)


def summarize(state: dict) -> dict:
    """The run in the same shape as pipeline.run_linear, for evaluation."""
    facts = state.get("facts", [])
    seen = [tuple(x) for f in facts for x in f.get("seen", [])]
    seen += [(f["doc"], f["page"], f["page"]) for f in facts if f.get("found")]
    return {"answer": state.get("answer", ""), "refused": NOT_FOUND in state.get("answer", ""),
            "context": evidence_text(facts, state.get("calcs", []), state.get("missing", [])),
            "seen": seen, "lookups": len(facts), "rounds": state.get("rounds", 0),
            "standalone": state.get("standalone", ""), "trace": state.get("trace", [])}
