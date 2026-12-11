"""Offline tests for the LangGraph workflow in a scripted world: no index, no API.

Each LLM role (contextualize, plan, extract, compose, rewrite) is a deterministic fake, so
the tests check the graph's mechanics: parallel fan-out, dependent rounds, the calculator,
missing data, conversation memory across turns, the number check, and human review.
"""

import json
import re

import pytest

pytest.importorskip("langgraph")

from bankrag import graph as G  # noqa: E402
from bankrag import llm  # noqa: E402
from bankrag.chunking import Chunk  # noqa: E402
from bankrag.retrieve import Hit  # noqa: E402

TABLE = {  # (bank, period, metric) -> (value as printed, page)
    ("招商银行", "2025年", "不良贷款率"): ("0.94", 16),
    ("平安银行", "2025年", "不良贷款率"): ("1.05", 17),
    ("平安银行", "2024年", "不良贷款率"): ("1.06", 17),
    ("招商银行", "2025年", "归属于本行股东的净利润"): ("150,181", 14),
    ("招商银行", "2024年", "归属于本行股东的净利润"): ("148,391", 14),
    ("平安银行", "2025年", "归属于本行股东的净利润"): ("42,633", 17),
    ("平安银行", "2024年", "归属于本行股东的净利润"): ("44,508", 17),
}
CHUNKS = [Chunk(f"{b}_2025#s{n}", f"{b}_2025", pg, pg, "", f"【{b}_2025】\n{p} {m} {v}")
          for n, ((b, p, m), (v, pg)) in enumerate(TABLE.items())]


class FakeRetriever:
    chunks = CHUNKS

    def __init__(self):
        self.searches = []

    def search(self, query, mode, k, doc_filter=None):
        self.searches.append((query, doc_filter))
        return [Hit(c, 1.0) for c in self.chunks if doc_filter is None or c.doc.startswith(doc_filter)][:k]


def fake_rerank(query, docs, top_n):
    # put the chunk mentioning the queried period and metric first, like a good reranker
    def score(d):
        return sum(w in d for w in re.findall(r"20\d\d年|不良贷款率|净利润", query))
    order = sorted(range(len(docs)), key=lambda i: -score(docs[i]))
    return [(i, 1.0) for i in order[:top_n]]


def planner(question: str, known: str) -> dict:
    """Scripted planner: what a good planner would emit, round by round."""
    if "交通银行" in question:
        if "L1" not in known:
            return {"lookups": [{"id": "L1", "bank": "招商银行", "period": "2025年", "metric": "不良贷款率"}],
                    "missing": ["交通银行不在资料中"]}
        return {"done": True}
    if "增速最快" in question:  # dependent: rank first, then look up the winner
        if "L1" not in known:
            m = "归属于本行股东的净利润"
            return {"lookups": [{"id": f"L{i}", "bank": b, "period": p, "metric": m}
                                for i, (b, p) in enumerate([("招商银行", "2025年"), ("招商银行", "2024年"),
                                                            ("平安银行", "2025年"), ("平安银行", "2024年")], 1)],
                    "calcs": [{"id": "C1", "expr": "(L1-L2)/L2*100", "desc": "招商增速"},
                              {"id": "C2", "expr": "(L3-L4)/L4*100", "desc": "平安增速"},
                              {"id": "C3", "expr": "argmax(C1,C2)", "desc": "增速最快"}]}
        if "L5" not in known:
            winner = "招商银行" if re.search(r"C3: .* = C1", known) else "平安银行"
            return {"lookups": [{"id": "L5", "bank": winner, "period": "2025年", "metric": "不良贷款率"}]}
        return {"done": True}
    # compare (also the standalone form of a follow-up turn)
    banks = [b for b in ("招商银行", "平安银行") if b in question]
    period = "2024年" if "2024" in question else "2025年"
    lks = [{"id": f"L{i}", "bank": b, "period": period, "metric": "不良贷款率"} for i, b in enumerate(banks, 1)]
    if "L1" in known:
        return {"done": True}
    calcs = [{"id": "C1", "expr": "L2-L1", "desc": "差值"}] if len(lks) == 2 else []
    # a sloppy planner repeats a lookup: the graph must drop the duplicate
    return {"lookups": lks + lks[:1], "calcs": calcs}


class World:
    """Fake chat for every role; records calls so tests can inspect them."""

    def __init__(self, fabricate_once=False, wrong_year_first=False):
        self.calls = []
        self.fabricate_once = fabricate_once
        self.wrong_year_first = wrong_year_first  # first read of a 2024 value cites the 2025 column

    def chat(self, messages, model=None, temperature=0.0, json_mode=False, kind="chat"):
        system, user = messages[0]["content"], messages[-1]["content"]
        self.calls.append(kind)
        if kind == "contextualize":
            assert "招商银行" in user  # the history is visible
            return json.dumps({"question": "平安银行2024年末不良贷款率是多少？"}, ensure_ascii=False)
        if kind == "plan":
            q = re.search(r"【问题】(.*)", user).group(1)
            return json.dumps(planner(q, user), ensure_ascii=False)
        if kind == "extract":
            bank, period, metric = re.search(r"要读取：(\S+) (\S+) 的「(.+?)」", system).groups()
            if (bank, period, metric) not in TABLE:
                return '{"found": false}'
            v, _ = TABLE[(bank, period, metric)]
            n = 1 + next(i for i, line in enumerate(user.split("\n\n")) if f"{period} {metric} {v}" in line)
            unit = "百万元" if "净利润" in metric else "%"
            column = period
            if self.wrong_year_first and period == "2024年" and "rewrite" not in self.calls:
                v, column = TABLE[(bank, "2025年", metric)][0], "2025年末"  # the classic misread
            return json.dumps({"found": True, "value": v + ("%" if unit == "%" else ""), "unit": unit,
                               "column": column, "label": metric, "source": n,
                               "quote": f"{metric} {v}"}, ensure_ascii=False)
        if kind == "rewrite":
            return '{"query": "改写后的查询"}'
        if kind == "compose":
            if self.fabricate_once and "上一次回答的问题" not in user:
                return "差值为 7.77 个百分点 [1]。"  # a number from nowhere
            nums = re.findall(r"= ([\d.,-]+)", user)
            return "结论：" + "，".join(nums) + " [1]。"
        raise AssertionError(kind)


@pytest.fixture
def world(monkeypatch):
    def make(**kw):
        w = World(**kw)
        monkeypatch.setattr(llm, "chat", w.chat)
        monkeypatch.setattr(llm, "rerank", fake_rerank)
        r = FakeRetriever()
        return w, r, G.build_graph(G.Agent(r))
    return make


def nodes(state):
    return [s["node"] for s in state["trace"]]


def test_compare_fans_out_one_branch_per_report(world):
    w, r, app = world()
    s = G.run_turn(app, "招商银行和平安银行2025年末不良贷款率谁更高？", "t1")
    assert nodes(s).count("extract") == 2                      # duplicate lookup dropped
    assert {d for _, d in r.searches} == {"招商银行", "平安银行"}  # each branch: its own report
    facts = {f["bank"]: f for f in s["facts"]}
    assert facts["招商银行"]["value"] == 0.94 and facts["招商银行"]["page"] == 16
    assert facts["平安银行"]["doc"] == "平安银行_2025"
    assert s["calcs"][0]["value"] == pytest.approx(0.11)       # computed, not generated
    assert "0.1100" in s["answer"] and s["verify_errors"] == []


def test_dependent_question_takes_a_second_round_for_the_winner(world):
    w, r, app = world()
    s = G.run_turn(app, "招商和平安中归母净利润同比增速最快的那家，2025年末不良贷款率是多少？", "t2")
    rounds = [t for t in s["trace"] if t["node"] == "plan"]
    assert len(rounds) == 3                                    # gather+rank, look up winner, done
    calc = {c["id"]: c["value"] for c in s["calcs"]}
    assert calc["C3"] == "C1"                                  # argmax returns the id: 招商
    assert calc["C1"] == pytest.approx((150181 - 148391) / 148391 * 100)
    l5 = next(f for f in s["facts"] if f["id"] == "L5")
    assert (l5["bank"], l5["value"]) == ("招商银行", 0.94)


def test_bank_outside_the_corpus_is_reported_missing_not_searched(world):
    w, r, app = world()
    s = G.run_turn(app, "招商银行和交通银行2025年末不良贷款率谁更高？", "t3")
    assert all(d != "交通银行" for _, d in r.searches)
    assert "交通银行不在资料中" in s["missing"]
    assert "【缺失】交通银行不在资料中" in G.summarize(s)["context"]


def test_follow_up_turn_uses_conversation_memory_and_resets_per_turn_state(world):
    w, r, app = world()
    G.run_turn(app, "招商银行2025年末不良贷款率是多少？", "conv")
    s = G.run_turn(app, "那平安银行上一年末呢？", "conv")
    assert s["standalone"] == "平安银行2024年末不良贷款率是多少？"
    assert [m["role"] for m in s["messages"]] == ["user", "assistant", "user", "assistant"]
    assert [(f["bank"], f["period"]) for f in s["facts"]] == [("平安银行", "2024年")]  # not turn 1's
    assert nodes(s)[0] == "contextualize"
    # a fresh thread has no memory: nothing to contextualize
    s2 = G.run_turn(app, "招商银行2025年末不良贷款率是多少？", "other")
    assert "contextualize" not in nodes(s2)


def test_unsupported_number_triggers_one_regeneration(world):
    w, r, app = world(fabricate_once=True)
    s = G.run_turn(app, "招商银行和平安银行2025年末不良贷款率谁更高？", "t5")
    assert w.calls.count("compose") == 2
    v = [t for t in s["trace"] if t["node"] == "verify"]
    assert v[0]["unsupported"] == ["7.77"] and v[1]["unsupported"] == []
    assert "7.77" not in s["answer"]


@pytest.mark.parametrize("decision, expect", [
    ({"action": "approve"}, None),
    ({"action": "edit", "text": "人工修改后的回答"}, "人工修改后的回答"),
    ({"action": "reject"}, "该回答未通过人工审核，已撤回。"),
])
def test_review_pauses_the_graph_and_resumes_with_the_decision(world, decision, expect):
    w, r, app = world()
    s = G.run_turn(app, "招商银行和平安银行2025年末不良贷款率谁更高？", "rv", review_mode="always")
    assert s.get("__interrupt__")                              # paused, state checkpointed
    draft = s["__interrupt__"][0].value["draft"]
    assert "messages" in s and len(s["messages"]) == 1         # not answered yet
    n_calls = len(w.calls)
    s = G.resume(app, "rv", decision)
    assert len(w.calls) == n_calls                             # resuming re-runs no LLM step
    assert s["answer"] == (expect or draft)
    assert s["messages"][-1] == {"role": "assistant", "content": s["answer"]}


def test_calculator_is_arithmetic_only():
    env = {"L1": 10.0, "L2": 4.0, "C1": 1.5}
    assert G.calculate("(L1-L2)/L2*100", env) == 150.0
    assert G.calculate("avg(L1, L2, C1)", env) == pytest.approx(15.5 / 3)
    assert G.calculate("argmin(L1, L2, C1)", env) == "C1"
    for bad in ["__import__('os').system('x')", "L1.real", "open('f')", "L9 + 1", "[1,2]"]:
        with pytest.raises((ValueError, SyntaxError)):
            G.calculate(bad, env)


def test_parse_value_handles_report_formats():
    assert G.parse_value("1,234.56") == 1234.56
    assert G.parse_value("(410)") == -410
    assert G.parse_value("0.94%") == 0.94
    assert G.parse_value("不适用") is None


def test_value_from_the_wrong_year_column_is_rejected_and_retried(world):
    w, r, app = world(wrong_year_first=True)
    s = G.run_turn(app, "那平安银行2024年末不良贷款率是多少？", "wy")
    ex = next(t for t in s["trace"] if t["node"] == "extract")
    assert ex["tries"] == 2 and "≠" in ex["rejected"][0]       # rejected, then re-read
    f = s["facts"][0]
    assert (f["value"], f["column"]) == (1.06, "2024年")        # the 2024 value, not 2025's 1.05


@pytest.mark.parametrize("column, period, ok", [
    ("2024年12月31日", "2024年", True),
    ("2025 年 12 月 31 日", "2024年", False),
    ("2025年较2024年增减", "2025年", False),   # a change column, not a value column
    ("上年末", "2024年", True),               # relative words, against the report's year
    ("上年末", "2025年", False),              # "上年末" also contains "年末"
    ("报告期末", "2025年", True),
    ("", "2025年", False),
])
def test_column_matches(column, period, ok):
    assert G.column_matches(column, period, 2025) is ok


def test_units_are_normalized_and_carried_through_calculations():
    assert G.normalize_unit(1501.81, "亿元") == (150181.0, "百万元")
    assert G.normalize_unit(0.94, "％") == (0.94, "%")
    assert G.clean_raw("1.05%", "%") == "1.05"
    u = {"L1": "百万元", "L2": "百万元", "P1": "%", "P2": "%"}
    assert G.calc_unit("L1+L2", u) == "百万元"
    assert G.calc_unit("(L1+L2)/100", u) == "亿元"
    assert G.calc_unit("P1-P2", u) == "个百分点"
    assert G.calc_unit("avg(P1,P2)", u) == "%"
    assert G.calc_unit("(P1+P2)/2", u) == "%"
    assert G.calc_unit("(L1-L2)/L2*100", u) is None          # a growth rate: no unit claimed
    assert G.calc_unit("L1+P1", u) is None                    # mixed units: refuse to guess


def test_sum_of_amounts_is_shown_with_its_unit(world):
    w, r, app = world()
    s = G.run_turn(app, "招商和平安中归母净利润同比增速最快的那家，2025年末不良贷款率是多少？", "un")
    facts = {f["id"]: f for f in s["facts"]}
    assert facts["L1"]["unit"] == "百万元" and facts["L5"]["raw"] == "0.94"   # no "0.94%%"
    ctx = G.evidence_text(s["facts"], [{"id": "C9", "desc": "合计", "value": 192814.0, "unit": "百万元"}], [])
    assert "C9: 合计 = 192,814.00百万元" in ctx and "%%" not in ctx
