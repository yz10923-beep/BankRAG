"""BM25 (Okapi) written out by hand, with jieba for Chinese word segmentation.

Chinese has no spaces, so the tokenizer decides what a "term" is. lcut_for_search also
emits sub-words (净利润 -> 净利, 利润, 净利润) which helps recall on partial matches.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import jieba

jieba.setLogLevel(60)

_KEEP = re.compile(r"[\w一-鿿%.]")  # drop pure punctuation / whitespace tokens
STOPWORDS = set("的 了 和 与 及 是 在 为 对 年 中 等 其 或 也 并 被 由 于 以 之 各 该 本".split())


def tokenize(text: str) -> list[str]:
    toks = []
    for t in jieba.lcut_for_search(text.lower()):
        t = t.strip()
        if t and t not in STOPWORDS and _KEEP.search(t):
            toks.append(t)
    return toks


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avgdl = sum(self.len) / max(len(docs), 1)
        df: Counter[str] = Counter()
        for d in self.tf:
            df.update(d.keys())
        n = len(docs)
        # +1 inside the log keeps idf positive even for terms in more than half the docs
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tf, self.len, strict=True):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            for t in query:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out
