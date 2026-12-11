"""Offline tests for the deterministic number checker the graph's verify node uses."""

import pytest

from bankrag.pipeline import unsupported_numbers

CTX = """[1] 来源：平安银行_2025 p.18
|项目|2025年|2024年|
|归属于本行股东的净利润|42,633|44,508|
|营业收入|133,420|146,695|
总负债为49,205,749百万元。"""


@pytest.mark.parametrize("ans", [
    "归属于本行股东的净利润为42,633百万元 [1]。",                       # copied
    "净利润较上年减少1,875百万元（44,508 - 42,633）[1]。",               # difference
    "净利润为426.33亿元 [1]。",                                          # 百万元 -> 亿元
    "净利润同比下降4.21%（(42,633-44,508)/44,508）[1]。",               # % change
    "2025年12月31日，净利润为42,633百万元 [1]，前5年利率不变。",        # dates, small ints
    "净利润42,633与营业收入133,420合计176,053百万元，净利润占比42,633÷176,053≈24.22% [1]。",      # chained: sum, then ratio
])
def test_supported_answers_pass(ans):
    assert unsupported_numbers(ans, CTX) == []


@pytest.mark.parametrize("ans,bad", [
    ("归属于本行股东的净利润为45,617百万元 [1]。", ["45,617"]),          # fabricated
    ("净利润较上年减少2,000百万元（44,508 - 42,633）[1]。", ["2,000"]),  # wrong arithmetic
])
def test_unsupported_numbers_are_caught(ans, bad):
    assert unsupported_numbers(ans, CTX) == bad


# --- a scripted world: no network, deterministic --------------------------------------
