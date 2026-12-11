"""Build eval/questions.jsonl from eval/facts.jsonl.

Every question needs evidence from at least two places (two reports, or one fact found
before the next can be looked up), so a single top-k retrieval cannot answer it. Gold
answers are computed here from the verified facts, never typed by hand, so a gold answer
can only be wrong if a fact is.

Run:  python eval/build_questions.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
FACTS = {(f["bank"], f["metric"]): f
         for f in map(json.loads, (HERE / "facts.jsonl").read_text(encoding="utf-8").splitlines())}
BANKS = ["招商银行", "工商银行", "平安银行", "宁波银行"]
Y, P = "2025", "2024"


def v(bank, metric, year=Y):
    return FACTS[(bank, metric)][year]


def ev(*pairs):
    """evidence: one item per fact the answer needs. `page` is where the fact sheet took it
    from; `pages` is every page of that report printing the same 2025/2024 value pair (a
    figure is often repeated in the summary, the MD&A and the statements), any of which
    counts as having seen the evidence."""
    out = []
    for bank, metric in pairs:
        f = FACTS[(bank, metric)]
        e = {"doc": f["doc"], "page": f["page"], "pages": f.get("pages", [f["page"]])}
        if e not in out:
            out.append(e)
    return out


def pct(x):  # a ratio already in %
    return f"{x:.2f}%"


def mn(x):  # 百万元 with thousands separators
    return f"{x:,.0f}百万元"


def yi(x):  # 百万元 -> 亿元
    return f"{x / 100:,.2f}亿元"


def growth(bank, metric):
    a, b = v(bank, metric), v(bank, metric, P)
    return (a - b) / b * 100


Q: list[dict] = []


def add(id, type, split, question, answer, evidence, answerable=True, **extra):
    Q.append({"id": id, "type": type, "split": split, "question": question, "answer": answer,
              "evidence": evidence, "answerable": answerable, **extra})


# --- compare: one metric, two reports --------------------------------------------------
COMPARE = [  # (bank a, bank b, metric, how the question names it, dev/test)
    ("招商银行", "平安银行", "不良贷款率", "2025年末不良贷款率", "dev"),
    ("工商银行", "宁波银行", "拨备覆盖率", "2025年末拨备覆盖率", "dev"),
    ("招商银行", "宁波银行", "净息差", "2025年净息差", "dev"),
    ("平安银行", "工商银行", "成本收入比", "2025年成本收入比", "test"),
    ("招商银行", "工商银行", "加权平均净资产收益率", "2025年加权平均净资产收益率", "dev"),
    ("宁波银行", "平安银行", "核心一级资本充足率", "2025年末核心一级资本充足率", "test"),
    ("工商银行", "招商银行", "资本充足率", "2025年末资本充足率", "dev"),
]
for n, (a, b, m, name, split) in enumerate(COMPARE, 1):
    va, vb = v(a, m), v(b, m)
    hi, lo = (a, b) if va > vb else (b, a)
    add(f"cmp-{n:02d}", "compare", split, f"{a}和{b}的{name}谁更高？高多少个百分点？",
        f"{a}{pct(va)}，{b}{pct(vb)}；{hi}更高，高{abs(va - vb):.2f}个百分点。", ev((a, m), (b, m)))

a, b = "平安银行", "宁波银行"
add("cmp-08", "compare", "test", f"{a}和{b}2025年营业收入分别是多少？{a}比{b}多多少？",
    f"{a}{mn(v(a, '营业收入'))}，{b}{mn(v(b, '营业收入'))}，{a}多{mn(v(a, '营业收入') - v(b, '营业收入'))}。",
    ev((a, "营业收入"), (b, "营业收入")))
a, b = "招商银行", "宁波银行"
add("cmp-09", "compare", "dev", f"2025年末{a}的总资产是{b}的多少倍？",
    f"{a}{mn(v(a, '总资产'))}，{b}{mn(v(b, '总资产'))}，约{v(a, '总资产') / v(b, '总资产'):.2f}倍。",
    ev((a, "总资产"), (b, "总资产")))
a, b = "招商银行", "平安银行"
add("cmp-10", "compare", "test", f"{a}和{b}2025年归属于股东的净利润同比增速分别是多少？哪家更快？",
    f"{a}{growth(a, '归母净利润'):.2f}%（{mn(v(a, '归母净利润'))}，上年{mn(v(a, '归母净利润', P))}），"
    f"{b}{growth(b, '归母净利润'):.2f}%（{mn(v(b, '归母净利润'))}，上年{mn(v(b, '归母净利润', P))}）；{a}更快。",
    ev((a, "归母净利润"), (b, "归母净利润")))

# --- rank: one metric, all four reports ------------------------------------------------
RANK = [("不良贷款率", "2025年末不良贷款率最低", min, "dev"),
        ("拨备覆盖率", "2025年末拨备覆盖率最高", max, "test"),
        ("成本收入比", "2025年成本收入比最低", min, "dev")]
for n, (m, phrase, f, split) in enumerate(RANK, 1):
    vals = {b: v(b, m) for b in BANKS}
    best = f(vals, key=vals.get)
    listing = "，".join(f"{b}{pct(x)}" for b, x in vals.items())
    add(f"rank-{n:02d}", "rank", split, f"招商、工商、平安、宁波四家银行中，{phrase}的是哪家？",
        f"{best}（{pct(vals[best])}）。四家分别为：{listing}。", ev(*[(b, m) for b in BANKS]))
m = "加权平均净资产收益率"
vals = sorted(((v(b, m), b) for b in BANKS), reverse=True)
add("rank-04", "rank", "dev", "把招商、工商、平安、宁波四家银行2025年的加权平均净资产收益率从高到低排序。",
    "＞".join(f"{b}{pct(x)}" for x, b in vals) + "。", ev(*[(b, m) for b in BANKS]))
m = "净息差"
vals = {b: v(b, m) for b in BANKS}
hi, lo = max(vals, key=vals.get), min(vals, key=vals.get)
add("rank-05", "rank", "test", "四家银行（招商、工商、平安、宁波）2025年净息差最高和最低的分别是哪家？相差多少个百分点？",
    f"最高{hi}{pct(vals[hi])}，最低{lo}{pct(vals[lo])}，相差{vals[hi] - vals[lo]:.2f}个百分点。",
    ev(*[(b, m) for b in BANKS]))

# --- dependent: the second lookup depends on the first result ---------------------------
def pick(metric, f, how=v):
    vals = {b: how(b, metric) for b in BANKS}
    return f(vals, key=vals.get), vals

best, g = pick("归母净利润", max, growth)
add("dep-01", "dependent", "dev",
    "招商、工商、平安、宁波四家银行中，2025年归属于股东的净利润同比增速最快的那家，2025年末不良贷款率是多少？",
    f"增速最快的是{best}（{g[best]:.2f}%），其2025年末不良贷款率为{pct(v(best, '不良贷款率'))}。",
    ev(*[(b, "归母净利润") for b in BANKS], (best, "不良贷款率")))
best, _ = pick("总资产", max)
add("dep-02", "dependent", "test", "四家银行（招商、工商、平安、宁波）中2025年末总资产最大的那家，2025年成本收入比是多少？",
    f"总资产最大的是{best}（{mn(v(best, '总资产'))}），其2025年成本收入比为{pct(v(best, '成本收入比'))}。",
    ev(*[(b, "总资产") for b in BANKS], (best, "成本收入比")))
fell = [b for b in BANKS if growth(b, "营业收入") < 0]
assert len(fell) == 1
b = fell[0]
add("dep-03", "dependent", "dev",
    "招商、工商、平安、宁波四家银行里，2025年营业收入同比下降的是哪家？它的拨备覆盖率比上年末变化了多少？",
    f"{b}（营业收入同比{growth(b, '营业收入'):.2f}%），拨备覆盖率从{pct(v(b, '拨备覆盖率', P))}降至"
    f"{pct(v(b, '拨备覆盖率'))}，下降{v(b, '拨备覆盖率', P) - v(b, '拨备覆盖率'):.2f}个百分点。",
    ev(*[(x, "营业收入") for x in BANKS], (b, "拨备覆盖率")))
best, _ = pick("不良贷款率", max)
c25, c24 = v(best, "核心一级资本充足率"), v(best, "核心一级资本充足率", P)
add("dep-04", "dependent", "dev",
    "四家银行（招商、工商、平安、宁波）中2025年末不良贷款率最高的那家，核心一级资本充足率是多少？比上年末变化多少？",
    f"不良贷款率最高的是{best}（{pct(v(best, '不良贷款率'))}），核心一级资本充足率{pct(c25)}，"
    f"比上年末{'下降' if c25 < c24 else '上升'}{abs(c25 - c24):.2f}个百分点。",
    ev(*[(b, "不良贷款率") for b in BANKS], (best, "核心一级资本充足率")))
best, _ = pick("净息差", min)
add("dep-05", "dependent", "test", "四家银行（招商、工商、平安、宁波）中2025年净息差最低的那家，2025年加权平均净资产收益率是多少？",
    f"净息差最低的是{best}（{pct(v(best, '净息差'))}），其加权平均净资产收益率为{pct(v(best, '加权平均净资产收益率'))}。",
    ev(*[(b, "净息差") for b in BANKS], (best, "加权平均净资产收益率")))
best, _ = pick("加权平均净资产收益率", max)
add("dep-06", "dependent", "dev", "四家银行（招商、工商、平安、宁波）中2025年加权平均净资产收益率最高的那家，2025年归属于股东的净利润是多少亿元？",
    f"ROE最高的是{best}（{pct(v(best, '加权平均净资产收益率'))}），归属于股东的净利润为{yi(v(best, '归母净利润'))}"
    f"（{mn(v(best, '归母净利润'))}）。",
    ev(*[(b, "加权平均净资产收益率") for b in BANKS], (best, "归母净利润")))

# --- calc: arithmetic across many numbers (a calculator beats mental math) --------------
tot = sum(v(b, "归母净利润") for b in BANKS)
add("calc-01", "calc", "dev", "招商、工商、平安、宁波四家银行2025年归属于股东的净利润合计是多少亿元？",
    f"合计{yi(tot)}（{mn(tot)}）：" + "+".join(f"{b}{v(b, '归母净利润'):,}" for b in BANKS) + "（百万元）。",
    ev(*[(b, "归母净利润") for b in BANKS]))
add("calc-02", "calc", "test", "招商、工商、平安、宁波四家银行2025年归属于股东的净利润同比增速分别是多少？",
    "；".join(f"{b}{growth(b, '归母净利润'):.2f}%" for b in BANKS) + "。",
    ev(*[(b, "归母净利润") for b in BANKS]))
avg = sum(v(b, "不良贷款率") for b in BANKS) / 4
add("calc-03", "calc", "dev", "招商、工商、平安、宁波四家银行2025年末不良贷款率的简单平均是多少？",
    f"约{avg:.3f}%（四舍五入为{avg:.2f}%），即(" + "+".join(f"{v(b, '不良贷款率'):.2f}" for b in BANKS) + ")÷4。",
    ev(*[(b, "不良贷款率") for b in BANKS]))
a, b = "工商银行", "平安银行"
add("calc-04", "calc", "test", f"2025年末{a}的总资产是{b}的多少倍？",
    f"约{v(a, '总资产') / v(b, '总资产'):.2f}倍（{mn(v(a, '总资产'))}÷{mn(v(b, '总资产'))}）。",
    ev((a, "总资产"), (b, "总资产")))
r25 = sum(v(b, "营业收入") for b in BANKS); r24 = sum(v(b, "营业收入", P) for b in BANKS)
add("calc-05", "calc", "dev", "招商、工商、平安、宁波四家银行2025年营业收入合计比2024年增长了百分之几？",
    f"2025年合计{mn(r25)}，2024年合计{mn(r24)}，增长{(r25 - r24) / r24 * 100:.2f}%。",
    ev(*[(b, "营业收入") for b in BANKS]))
add("calc-06", "calc", "test", "宁波银行2025年归属于股东的净利润占招商、工商、平安、宁波四家合计的比重是多少？",
    f"约{v('宁波银行', '归母净利润') / tot * 100:.2f}%（{mn(v('宁波银行', '归母净利润'))}÷{mn(tot)}）。",
    ev(*[(b, "归母净利润") for b in BANKS]))
m = "核心一级资本充足率"
down = [(b, v(b, m, P) - v(b, m)) for b in BANKS if v(b, m) < v(b, m, P)]
up = [b for b in BANKS if v(b, m) >= v(b, m, P)]
add("calc-07", "calc", "dev", "招商、工商、平安、宁波四家银行中，2025年末核心一级资本充足率比上年末下降的有哪几家？各下降多少个百分点？",
    "；".join(f"{b}下降{d:.2f}个百分点" for b, d in down) + f"。{'、'.join(up)}上升，不在其列。",
    ev(*[(b, m) for b in BANKS]))
ta = sum(v(b, "总资产") for b in BANKS)
add("calc-08", "calc", "test", "招商、工商、平安、宁波四家银行2025年末总资产合计是多少亿元？",
    f"合计{yi(ta)}（{mn(ta)}）。", ev(*[(b, "总资产") for b in BANKS]))

# --- multi-turn: later turns only make sense with the conversation ----------------------
CONV = [
    ("conv-01", "dev", [
        ("招商银行2025年末的不良贷款率是多少？", f"{pct(v('招商银行', '不良贷款率'))}。", [("招商银行", "不良贷款率")]),
        ("那上一年末呢？", f"招商银行2024年末不良贷款率{pct(v('招商银行', '不良贷款率', P))}。", [("招商银行", "不良贷款率")]),
        ("平安银行同期呢？", f"平安银行2024年末不良贷款率{pct(v('平安银行', '不良贷款率', P))}。", [("平安银行", "不良贷款率")]),
    ]),
    ("conv-02", "dev", [
        ("工商银行2025年归属于母公司股东的净利润是多少？", f"{mn(v('工商银行', '归母净利润'))}。", [("工商银行", "归母净利润")]),
        ("同比增长了多少？", f"增长{growth('工商银行', '归母净利润'):.2f}%（上年{mn(v('工商银行', '归母净利润', P))}）。",
         [("工商银行", "归母净利润")]),
        ("和宁波银行比，谁的增速更快？",
         f"宁波银行更快：宁波银行{growth('宁波银行', '归母净利润'):.2f}%，工商银行{growth('工商银行', '归母净利润'):.2f}%。",
         [("工商银行", "归母净利润"), ("宁波银行", "归母净利润")]),
    ]),
    ("conv-03", "test", [
        ("平安银行2025年的净息差是多少？", f"{pct(v('平安银行', '净息差'))}。", [("平安银行", "净息差")]),
        ("比2024年下降了多少？", f"下降{v('平安银行', '净息差', P) - v('平安银行', '净息差'):.2f}个百分点（2024年{pct(v('平安银行', '净息差', P))}）。",
         [("平安银行", "净息差")]),
        ("在招商、工商、平安、宁波四家里它排第几？",
         "第" + str(1 + sorted((v(b, '净息差') for b in BANKS), reverse=True).index(v('平安银行', '净息差'))) + "高：" +
         "＞".join(f"{b}{pct(v(b, '净息差'))}" for b in sorted(BANKS, key=lambda b: -v(b, '净息差'))) + "。",
         [(b, "净息差") for b in BANKS]),
    ]),
    ("conv-04", "dev", [
        ("宁波银行2025年末的资本充足率是多少？", f"{pct(v('宁波银行', '资本充足率'))}。", [("宁波银行", "资本充足率")]),
        ("核心一级呢？", f"核心一级资本充足率{pct(v('宁波银行', '核心一级资本充足率'))}。", [("宁波银行", "核心一级资本充足率")]),
        ("比上年末变化了多少？",
         f"下降{v('宁波银行', '核心一级资本充足率', P) - v('宁波银行', '核心一级资本充足率'):.2f}个百分点（上年末{pct(v('宁波银行', '核心一级资本充足率', P))}）。",
         [("宁波银行", "核心一级资本充足率")]),
    ]),
    ("conv-05", "test", [
        ("招商、工商、平安、宁波四家银行里，2025年成本收入比最高的是哪家？",
         f"{max(BANKS, key=lambda b: v(b, '成本收入比'))}（{pct(max(v(b, '成本收入比') for b in BANKS))}）。",
         [(b, "成本收入比") for b in BANKS]),
        ("它2025年的营业收入是多少？",
         f"{mn(v(max(BANKS, key=lambda b: v(b, '成本收入比')), '营业收入'))}。",
         [(max(BANKS, key=lambda b: v(b, '成本收入比')), "营业收入")]),
    ]),
]
for cid, split, turns in CONV:
    for t, (q, a, facts) in enumerate(turns):
        add(f"{cid}-t{t + 1}", "multiturn", split, q, a, ev(*facts),
            conversation=cid, turn=t + 1, history=[x[0] for x in turns[:t]])

# --- partly or fully unanswerable: the right answer names what is missing ----------------
add("una-01", "unanswerable", "dev", "招商银行和交通银行2025年末不良贷款率谁更高？",
    f"招商银行为{pct(v('招商银行', '不良贷款率'))}；报告中没有交通银行的数据，无法比较。", ev(("招商银行", "不良贷款率")),
    answerable=False)
add("una-02", "unanswerable", "test", "招商、工商、平安、宁波四家银行2026年第一季度归属于股东的净利润合计是多少？",
    "报告为2025年年报，没有2026年第一季度数据，无法回答。", [], answerable=False)
add("una-03", "unanswerable", "dev", "平安银行2025年归属于股东的净利润增速和建设银行比谁更快？",
    f"平安银行为{growth('平安银行', '归母净利润'):.2f}%；报告中没有建设银行的数据，无法比较。", ev(("平安银行", "归母净利润")),
    answerable=False)
add("una-04", "unanswerable", "test", "四家银行（招商、工商、平安、宁波）2025年末的市盈率分别是多少？",
    "年报未披露市盈率（需要股价），无法回答。", [], answerable=False)
add("una-05", "unanswerable", "dev", "那2026年6月末呢？",
    "报告中没有平安银行2026年6月末的不良贷款率，无法回答。", [], answerable=False,
    conversation="una-05", turn=2, history=["平安银行2025年末不良贷款率是多少？"])

out = HERE / "questions.jsonl"
out.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in Q) + "\n", encoding="utf-8")
from collections import Counter
print(f"{len(Q)} questions -> {out}")
print(Counter((q["type"], q["split"]) for q in Q))
