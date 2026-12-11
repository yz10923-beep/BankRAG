"""Offline tests: no API keys needed. Everything with math or bookkeeping is covered here."""

import pytest
import json

from bankrag.bm25 import BM25, tokenize
from bankrag.chunking import fixed_chunks, heading_level, section_chunks
from bankrag.evaluate import Question, _json, evidence_recall, load_questions
from bankrag.ingest import Page
from bankrag.retrieve import rrf

PAGES = [
    Page("招商银行_2025", 1, "第二节 公司简介\n一、基本信息\n招商银行成立于1987年。"),
    Page("招商银行_2025", 2, "第三节 管理层讨论与分析\n一、经营情况\n（一）利润\n"
                            "归属于本行股东的净利润1,483.91亿元，同比增长1.22%。\n不良贷款率0.95%。"),
    Page("招商银行_2025", 3, "（二）资产质量\n" + "贷款质量保持稳定。" * 40),
    Page("工商银行_2025", 1, "第三节 管理层讨论与分析\n一、经营情况\n净利润3,658亿元。"),
]


def test_heading_levels():
    assert heading_level("第三节 管理层讨论与分析") == 1
    assert heading_level("一、经营情况") == 2
    assert heading_level("（二）资产质量") == 3
    assert heading_level("一、本行坚持以客户为中心的经营理念，全面推进数字化转型，取得显著成效。") == 0
    assert heading_level("归属于本行股东的净利润") == 0
    assert heading_level("第二章 会计数据和财务指标摘要") == 1
    assert heading_level("2.2 本集团补充财务比率") == 2
    assert heading_level("3.4.1 贷款五级分类") == 3
    assert heading_level("1.86 下降0.08个百分点 2.03") == 0
    assert heading_level("2025年度") == 0


def test_clean_pages_drops_running_headers_keeps_units():
    from bankrag.ingest import clean_pages
    pages = [Page("b", i, f"某银行股份有限公司\n（金额单位均为人民币百万元）\n正文{i}\n|**a**|b<br>c|")
             for i in range(1, 6)]
    text = clean_pages(pages)[0].text
    assert "某银行股份有限公司" not in text and "单位" in text and "正文1" in text
    assert "**" not in text and "<br>" not in text


def test_section_chunks_keep_path_pages_and_doc_boundaries():
    chunks = section_chunks(PAGES, max_size=200)
    profit = next(c for c in chunks if "1,483.91" in c.text)
    assert profit.section == "第三节 管理层讨论与分析 > 一、经营情况 > （一）利润"
    assert profit.text.startswith("【招商银行_2025｜第三节")
    assert profit.page_start == profit.page_end == 2
    quality = [c for c in chunks if c.section.endswith("（二）资产质量")]
    assert quality and all(c.page_start == 3 for c in quality)
    assert all(len(c.text) < 200 + 120 for c in chunks)       # max_size + header + one line
    icbc = [c for c in chunks if c.doc == "工商银行_2025"]
    assert icbc and all("招商" not in c.text for c in icbc)


def test_split_long_respects_limit_and_keeps_text():
    from bankrag.chunking import split_long
    line = "贷款质量保持稳定。" * 40 + "无标点" * 50
    parts = split_long(line, 100)
    assert "".join(parts) == line and all(len(x) <= 100 for x in parts)


def test_fixed_chunks_overlap_and_page_mapping():
    chunks = fixed_chunks(PAGES, size=50, overlap=10)
    cmb = [c for c in chunks if c.doc == "招商银行_2025"]
    assert cmb[0].page_start == 1
    assert cmb[-1].page_end == 3
    assert cmb[0].text[-10:] == cmb[1].text[:10]               # overlap is exact
    assert any(c.page_start < c.page_end for c in cmb)          # some chunk spans a page break


def test_tokenize_chinese_and_numbers():
    toks = tokenize("归属于本行股东的净利润1,483.91亿元，同比增长1.22%")
    assert "净利润" in toks and "1.22%" in "".join(toks)
    assert "的" not in toks and "，" not in toks


def test_bm25_ranks_exact_term_first():
    docs = [tokenize(t) for t in ["不良贷款率0.95%", "净利润同比增长", "资本充足率提升"]]
    s = BM25(docs).scores(tokenize("不良贷款率是多少"))
    assert s.index(max(s)) == 0 and s[1] == 0.0


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert max(fused, key=fused.get) == 1                      # ranks 1 and 2 beat 3 and 1
    assert fused[3] > fused[2] and 4 in fused


def test_evidence_recall_counts_pages_across_reports():
    q = Question("q1", "?", "a", [{"doc": "招商银行_2025", "page": 16}, {"doc": "平安银行_2025", "page": 17}])
    assert evidence_recall([("招商银行_2025", 15, 16)], q) == 0.5          # a range covers p.16
    assert evidence_recall([("招商银行_2025", 16, 16), ("平安银行_2025", 17, 17)], q) == 1.0
    assert evidence_recall([("平安银行_2025", 16, 16)], q) == 0.0          # right doc, wrong page
    assert evidence_recall([], Question("u", "?", "a", [])) is None        # no evidence: n/a
    # a fact printed on several pages counts as seen on any of them
    q2 = Question("q2", "?", "a", [{"doc": "招商银行_2025", "page": 14, "pages": [14, 249]}])
    assert evidence_recall([("招商银行_2025", 249, 249)], q2) == 1.0


def test_load_questions_split_and_extra_fields(tmp_path):
    p = tmp_path / "q.jsonl"
    rows = [{"id": "a", "question": "?", "answer": "x", "evidence": [{"doc": "d", "page": 1}],
             "split": "dev", "verified": True},
            {"id": "b", "question": "?", "answer": "y", "evidence": [], "split": "test",
             "conversation": "c1", "turn": 2, "history": ["上一句"]}]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert [q.id for q in load_questions(p, "dev")] == ["a"]
    assert load_questions(p, "dev")[0].extra == {"verified": True}
    assert len(load_questions(p, "all")) == 2
    b = load_questions(p, "test")[0]
    assert (b.conversation, b.turn, b.history, b.pages) == ("c1", 2, ["上一句"], set())


def test_judge_json_tolerates_fences():
    assert _json('```json\n{"verdict": "correct"}\n```') == {"verdict": "correct"}


def test_parse_ranking_repairs_sloppy_llm_output():
    from bankrag.llm import parse_ranking
    assert parse_ranking('{"ranking": [3, 1, 2]}', 3) == [2, 0, 1]
    # duplicates, out-of-range, junk and missing ids: keep valid order, append the rest
    assert parse_ranking('```json\n{"ranking": [2, 2, 9, "x", 0]}\n```', 4) == [1, 0, 2, 3]
    assert parse_ranking("not json", 3) == [0, 1, 2]


def test_nudge_numbers_changes_only_multi_digit_numbers():
    from bankrag.evaluate import _nudge_numbers
    assert _nudge_numbers("净减少8,070百万元") == "净减少8,635百万元"
    assert _nudge_numbers("1,111.71亿元") == "1,189.53亿元"
    assert _nudge_numbers("0.43个百分点") == "0.43个百分点"


def test_table_skips_not_applicable_values():
    from bankrag.evaluate import _table
    out = _table({"ALL": [{"faithful": 1.0}, {"faithful": None}, {"faithful": 0.0}]}, ["faithful"])
    assert "| ALL | 3 | 0.500 |" in out
    assert "| – |" in _table({"g": [{"faithful": None}]}, ["faithful"])


def test_header_row_detection():
    from bankrag.chunking import is_header_row
    assert is_header_row("|项目|2025年|2024年|")
    assert is_header_row("|---|---|---|")
    assert is_header_row("||||本行||")
    assert is_header_row("||||2025年12月31日|2024年12月31日|")
    assert not is_header_row("||合计||14,959|16,163|")
    assert not is_header_row("|不良贷款率|0.94|0.95|")


def test_heading_rejects_sentence_fragments():
    assert heading_level("22.49 亿元）。") == 0
    assert heading_level("9.其他债权投资中。") == 0
    assert heading_level("2.2 本集团补充财务比率") == 2


def _table_pages(n_rows: int, sub_at: int | None = None) -> list[Page]:
    rows = ["|项目|2025年|2024年|", "|---|---|---|"]
    for i in range(n_rows):
        if sub_at is not None and i == sub_at:
            rows.append("||本行||")
        rows.append(f"|第{i}项贷款余额|{1000 + i:,}|{900 + i:,}|")
    text = "第三节 财务报告\n应付职工薪酬\n人民币百万元\n" + "\n".join(rows) + "\n正文继续。"
    return [Page("某银行_2025", 1, text)]


def test_small_table_stays_whole():
    chunks = section_chunks(_table_pages(3), max_size=400)
    table = [c for c in chunks if "|---|" in c.text]
    assert len(table) == 1 and "第2项贷款余额" in table[0].text


def test_big_table_pieces_repeat_caption_and_header():
    chunks = section_chunks(_table_pages(40), max_size=300)
    pieces = [c for c in chunks if "贷款余额" in c.text]
    assert len(pieces) > 2
    for c in pieces:
        assert "应付职工薪酬" in c.display and "人民币百万元" in c.display  # caption, shown
        assert "|项目|2025年|2024年|" in c.display                        # header row, shown
        assert len(c.display) < 300 + 120                                 # max_size + chunk header
        assert c.display.startswith("【某银行_2025")                      # chunk header stays first
    assert all(not c.context for c in pieces[:1])                         # first piece: no repeat
    assert all("应付职工薪酬" not in c.text for c in pieces[1:])          # repeats aren't indexed
    rows = [ln for c in pieces for ln in c.text.splitlines() if "贷款余额" in ln]
    assert len(rows) == 40 and len(set(rows)) == 40                   # every data row exactly once


def test_sub_header_carried_into_later_pieces():
    chunks = section_chunks(_table_pages(40, sub_at=10), max_size=300)
    after = [c for c in chunks if "第30项贷款余额" in c.text]
    assert after and "||本行||" in after[0].display


def test_scrambled_giant_row_is_split():
    giant = "|" + "数据" * 400 + "|"
    chunks = section_chunks([Page("某银行_2025", 1, giant)], max_size=300)
    assert all(len(c.text) < 300 + 60 for c in chunks)


def test_clean_pages_keeps_repeated_scope_labels():
    from bankrag.ingest import clean_pages
    pages = [Page("b", i, f"{'本集团' if i % 2 else '本行'}\n|项目|{i},000|") for i in range(1, 9)]
    texts = [p.text for p in clean_pages(pages)]
    assert all(t.startswith(("本集团", "本行")) for t in texts)


def _split_table_pages(between="100", second_header=None, next_page=2):
    """工商 p.101-102 in miniature: a capital table whose last rows spill onto the next page,
    where the parser makes a new table with no year header and one column fewer."""
    p1 = ("8.5 资本管理\n资本充足率情况表\n|资本充足率情况表|Col2|人民币百万元，百分比除外|Col4|\n"
          "|---|---|---|---|\n||项目|2025 年 12 月31 日|2024 年 12 月31 日|\n"
          "|核心一级资本净额||3,837,149|3,624,342|\n|一级资本净额||4,222,676|3,949,453|")
    p2 = ((second_header + "\n") if second_header else "") + (
        "|信用风险加权资产|25,927,325|23,386,013|\n|---|---|---|\n"
        "|核心一级资本充足率（%）| 13.57|14.10|\n|资本充足率（%）| 18.76|19.39|")
    if between:
        p1 += "\n" + between
    return [Page("工商银行_2025", 1, p1), Page("工商银行_2025", next_page, p2)]


def _ratio_chunk(pages):
    return next(c for c in section_chunks(pages, max_size=400) if "核心一级资本充足率（%）" in c.text)


def test_table_continued_on_next_page_inherits_the_year_header():
    c = _ratio_chunk(_split_table_pages())
    assert "2024 年 12 月31 日" in c.display         # the extractor can now tell the columns apart
    assert "2024 年 12 月31 日" not in c.text        # display-only: not indexed twice
    assert c.page_start == 2


def test_table_continuation_survives_a_footnote_line():
    c = _ratio_chunk(_split_table_pages(between="1 本行资本充足率、杠杆率均满足监管要求。\n100"))
    assert "2025 年 12 月31 日" in c.display


@pytest.mark.parametrize("kwargs", [
    {"next_page": 3},                                                  # a page in between
    {"between": "8.6 流动性风险管理"},                                 # a new section starts
    {"second_header": "|项目|2023年|2022年|"},                         # it has its own header
    {"between": "这是一段很长的正文。" * 12},                           # real prose in between
])
def test_new_tables_are_not_mistaken_for_continuations(kwargs):
    c = _ratio_chunk(_split_table_pages(**kwargs))
    assert "2024 年 12 月31 日" not in c.context          # nothing inherited


def test_parser_placeholder_columns_do_not_make_a_header_row_look_like_data():
    from bankrag.chunking import is_header_row
    assert is_header_row("|资本充足率情况表|Col2|人民币百万元，百分比除外|Col4|")
    assert not is_header_row("|核心一级资本净额|Col2|3,837,149|3,624,342|")
