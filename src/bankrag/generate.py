"""Grounded answer generation with numbered citations, and a citation check."""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import llm
from .retrieve import Hit

NOT_FOUND = "报告中未找到相关信息"

SYSTEM = f"""你是银行年报分析助手。只根据给定的【资料】回答问题，不要使用资料以外的知识。
规则：
1. 每个事实或数字后用 [编号] 标注来源，例如 "净利润为 1,234 亿元 [2]"。
2. 数字必须与资料一致；需要计算时写出算式。如果问题要求的单位与资料不同（如问百万元、资料是亿元），
   换算后作答，并注明资料原值，例如"12,345百万元（资料为123.45亿元）"。
3. 读表格时先核对口径：本集团还是本行、哪一年或哪个日期的列、合计还是小计、哪种币种。
   只用与问题口径一致的数字，并在回答中写明所用口径。
4. 如果资料不足以回答，只回答："{NOT_FOUND}"。
5. 回答简洁，先给结论。"""


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for n, h in enumerate(hits, start=1):
        c = h.chunk
        pages = f"p.{c.page_start}" + (f"-{c.page_end}" if c.page_end != c.page_start else "")
        blocks.append(f"[{n}] 来源：{c.doc} {pages}\n{c.display}")
    return "\n\n".join(blocks)


@dataclass
class Answer:
    text: str
    cited: list[int]          # citation numbers used, 1-based
    bad_citations: list[int]  # numbers that point at no context block
    refused: bool


def answer(question: str, hits: list[Hit], feedback: str = "") -> Answer:
    """`feedback` is only used by the corrective loop when its number check fails; with the
    default empty string the prompt is exactly the linear pipeline's."""
    user = f"【资料】\n{format_context(hits)}\n\n【问题】{question}"
    if feedback:
        user += f"\n\n【上一次回答的问题】{feedback}\n请重新核对资料后作答。"
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    text = llm.chat(msgs, kind="generate").strip()
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    bad = [n for n in cited if not 1 <= n <= len(hits)]
    return Answer(text, cited, bad, refused=NOT_FOUND in text)
