"""Two chunkers to compare, both page-aware so any chunk maps back to gold pages.

- fixed:   sliding window of N chars with overlap. The baseline everyone starts with.
Sizes stay under bge-small-zh's 512-token window (about 1 token per Chinese character).
- section: split at the report's own headings (第X节 / 一、 / （一）), pack lines up to a
           max size, and prefix each chunk with its doc + section path ("contextual header"),
           so a chunk that only says "较上年增长 8.2%" still carries which bank and section.
           Tables are split only between rows, and each piece repeats the table's caption
           and header rows.
"""

from __future__ import annotations

import bisect
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .ingest import Page


@dataclass
class Chunk:
    id: str
    doc: str
    page_start: int
    page_end: int
    section: str
    text: str          # what gets indexed (BM25 + embedding): this piece's own content
    context: str = ""  # repeated table caption/header for continuation pieces: shown, not indexed

    def pages(self) -> range:
        return range(self.page_start, self.page_end + 1)

    @property
    def display(self) -> str:
        """What the reranker and the answering model read: the piece with its table context.
        Indexing the context too would make every piece of a long table look the same to
        BM25 and the embedder, and they would crowd each other out of the top k."""
        if not self.context:
            return self.text
        first, _, rest = self.text.partition("\n")
        return f"{first}\n{self.context}\n{rest}"


# --- fixed-size ---------------------------------------------------------------------------

def fixed_chunks(pages: list[Page], size: int = 400, overlap: int = 80) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    chunks: list[Chunk] = []
    for doc, doc_pages in _by_doc(pages).items():
        text, starts = "", []
        for p in doc_pages:
            starts.append(len(text))
            text += p.text + "\n"
        page_nos = [p.page for p in doc_pages]

        def page_at(off: int) -> int:
            return page_nos[bisect.bisect_right(starts, off) - 1]

        step = size - overlap
        for n, s in enumerate(range(0, max(len(text) - overlap, 1), step)):
            piece = text[s : s + size]
            if piece.strip():
                chunks.append(Chunk(f"{doc}#f{n}", doc, page_at(s),
                                    page_at(s + len(piece) - 1), "", piece))
    return chunks


def filled_cells(row: str) -> int:
    return sum(1 for c in row.strip().strip("|").split("|") if c.strip())


def continues_table(prev: dict | None, between: list[tuple[int, str]],
                    rows: list[tuple[int, str]]) -> bool:
    """Is this table the rest of the previous one, cut by a page break?

    PDF tables that cross a page come out as two tables, and the second has no column
    header (its first data row becomes the Markdown header row). Signs of a continuation:
    it starts on the page after the previous table ended; only a few short lines sit in
    between (page number, footnote), none of them a heading; its first data row has as
    many filled cells as the previous table's last one; and it has no header of its own.
    The column count itself is not compared: the parser often drops an empty column."""
    if prev is None or not rows or rows[0][0] != prev["page"] + 1:
        return False
    if len(between) > 3 or any(len(t) > 80 or heading_level(t) for _, t in between):
        return False
    if is_header_row(rows[0][1]):
        return False  # it has its own header row: a new table, or one that needs no help
    return filled_cells(rows[0][1]) == prev["cells"]


# --- section-aware ------------------------------------------------------------------------

_CN = "一二三四五六七八九十"
# (level, pattern). Banks mix styles: 第三节 / 第二章, 一、 / 2.2, （一） / 2.2.1.
# Short lines only, so body text starting "一、" isn't a heading; numbered headings must
# have a digit-free title, so a table row like "1.86 下降0.08个百分点" isn't one either.
HEADINGS = [
    (1, re.compile(rf"^第[{_CN}]+[章节]\s*\S.{{0,30}}$")),
    (2, re.compile(rf"^[{_CN}]+、\s*\S.{{0,30}}$")),
    (2, re.compile(r"^\d{1,2}\.\d{1,2}\s*[^\d%|]{4,25}$")),
    (3, re.compile(rf"^[（(][{_CN}]+[）)]\s*\S.{{0,30}}$")),
    (3, re.compile(r"^\d{1,2}\.\d{1,2}\.\d{1,2}\s*[^\d%|]{4,25}$")),
]


_NOT_HEADING = re.compile(r"[。，；：,;）)]$|亿元|万元|百万元|%")


def heading_level(line: str) -> int:
    line = line.strip()
    if _NOT_HEADING.search(line):  # sentence fragments like "22.49 亿元）。" are not headings
        return 0
    for level, pat in HEADINGS:
        if pat.match(line):
            return level
    return 0


def split_long(line: str, limit: int) -> list[str]:
    """PDF blocks can be whole paragraphs; cut lines over `limit` at sentence ends (。；),
    falling back to a hard cut, so no chunk blows past max_size."""
    if len(line) <= limit:
        return [line]
    out, cur = [], ""
    for sent in re.split(r"(?<=[。；;])", line):
        while len(sent) > limit:
            out, cur, sent = out + ([cur] if cur else []) + [sent[:limit]], "", sent[limit:]
        if len(cur) + len(sent) > limit:
            out.append(cur)
            cur = ""
        cur += sent
    return out + ([cur] if cur else [])


# --- tables -------------------------------------------------------------------------------

def is_table_row(line: str) -> bool:
    return line.lstrip().startswith("|")


_DATE_LIKE = re.compile(r"\d{4}\s*年度?|\d{1,2}\s*月|\d{1,2}\s*日|[（(]\d[）)]")


def is_header_row(line: str) -> bool:
    """A table row that labels columns or a block rather than holding data: "|项目|2025年|2024年|",
    "|---|---|", "||||本行||". Test: once dates and footnote marks are removed, no digit is left."""
    # "Col2" is the parser's placeholder for an unnamed column, not data
    cells = [re.sub(r"^Col\d+$", "", c.strip()) for c in line.strip().strip("|").split("|")]
    text = " ".join(c for c in cells if c)
    if not text or set(text) <= set("-: "):
        return True  # separator row
    return not re.search(r"\d", _DATE_LIKE.sub("", text))


def table_context(before: list[str], rows: list[str], max_chars: int) -> tuple[list[str], list[str]]:
    """(caption lines, header rows) for a table. The caption is the short text lines just above
    it (title, unit, column labels that the PDF printed outside the grid); the header is the
    leading run of header-like rows. Both are capped so a piece always has room for data."""
    caption: list[str] = []
    for line in reversed(before):
        if is_table_row(line) or len(line) > 60 or sum(map(len, caption)) + len(line) > max_chars:
            break
        caption.insert(0, line)
        if len(caption) == 6:
            break
    header: list[str] = []
    for row in rows:
        if not is_header_row(row) or sum(map(len, header)) + len(row) > max_chars:
            break
        header.append(row)
    return caption, header


def filled_cells(row: str) -> int:
    return sum(1 for c in row.strip().strip("|").split("|") if c.strip())


def continues_table(prev: dict | None, between: list[tuple[int, str]],
                    rows: list[tuple[int, str]]) -> bool:
    """Is this table the rest of the previous one, cut by a page break?

    PDF tables that cross a page come out as two tables, and the second has no column
    header (its first data row becomes the Markdown header row). Signs of a continuation:
    it starts on the page after the previous table ended; only a few short lines sit in
    between (page number, footnote), none of them a heading; its first data row has as
    many filled cells as the previous table's last one; and it has no header of its own.
    The column count itself is not compared: the parser often drops an empty column."""
    if prev is None or not rows or rows[0][0] != prev["page"] + 1:
        return False
    if len(between) > 3 or any(len(t) > 80 or heading_level(t) for _, t in between):
        return False
    if is_header_row(rows[0][1]):
        return False  # it has its own header row: a new table, or one that needs no help
    return filled_cells(rows[0][1]) == prev["cells"]


# --- section-aware ------------------------------------------------------------------------

def section_chunks(pages: list[Page], max_size: int = 400, overlap_lines: int = 2) -> list[Chunk]:
    """Section-aware packing with table-aware splitting.

    Text lines are packed up to max_size with a small line overlap. A Markdown table is a
    unit: if it fits it stays whole; if not, it is split between rows and every piece starts
    with the table's caption and header rows, plus the latest in-table sub-header such as
    "||||本行||". Without that, a piece is a block of numbers that no longer says which
    entity (本集团/本行), year or unit it belongs to, and the model reads the wrong column."""
    chunks: list[Chunk] = []
    for doc, doc_pages in _by_doc(pages).items():
        path: list[tuple[int, str]] = []     # current heading path: (level, heading)
        buf: list[tuple[int, str]] = []      # (page, line)
        ctx_n = 0                            # leading lines of buf that are repeated context
        n = 0

        def size() -> int:
            return sum(len(t) for _, t in buf)

        def flush(keep_tail: bool) -> None:
            nonlocal buf, n, ctx_n
            body = "\n".join(line for _, line in buf[ctx_n:]).strip()
            if body:
                section = " > ".join(h for _, h in path)
                header = f"【{doc}｜{section}】\n" if section else f"【{doc}】\n"
                context = "\n".join(line for _, line in buf[:ctx_n])
                chunks.append(Chunk(f"{doc}#s{n}", doc, buf[0][0], buf[-1][0],
                                    section, header + body, context))
                n += 1
            ctx_n = 0
            tail = buf[-overlap_lines:] if keep_tail and overlap_lines else []
            buf = tail if sum(len(t) for _, t in tail) < max_size // 2 else []

        # flatten the doc into (page, line). Long prose lines are split; table rows are kept
        # whole unless one row alone exceeds max_size (a merged-cell table the parser scrambled)
        def pieces(raw: str) -> list[str]:
            if is_table_row(raw):
                return [raw] if len(raw) <= max_size else split_long(raw, max_size // 2)
            return split_long(raw, max_size // 2)

        lines = [(p.page, piece) for p in doc_pages for raw in p.text.splitlines() if raw.strip()
                 for piece in pieces(raw)]

        prev_table: dict | None = None  # last table seen: its page, context, last row's cells
        prev_end = 0                    # index in `lines` just after that table
        i = 0
        while i < len(lines):
            page, line = lines[i]
            if is_table_row(line):
                j = i
                while j < len(lines) and is_table_row(lines[j][1]):
                    j += 1
                rows = lines[i:j]
                cont = continues_table(prev_table, lines[prev_end:i], rows)
                i = j
                data = [t for _, t in rows if not is_header_row(t)]
                if not cont and size() + sum(len(t) for _, t in rows) <= max_size:
                    caption, header = table_context([t for _, t in buf], [t for _, t in rows],
                                                    max_size // 3)
                    prev_table = {"page": rows[-1][0], "ctx": caption + header,
                                  "cells": filled_cells(data[-1]) if data else -1}
                    prev_end = i
                    buf.extend(rows)          # small table: it simply fits
                    continue
                if cont:
                    # the rest of a table cut by a page break: no caption or header of its
                    # own, so inherit the previous part's (as display-only context)
                    caption, header = [], []
                    cap = [(rows[0][0], t) for t in prev_table["ctx"]]
                    flush(keep_tail=False)
                else:
                    caption, header = table_context([t for _, t in buf], [t for _, t in rows],
                                                    max_size // 3)
                    cap = buf[len(buf) - len(caption):] if caption else []
                    buf = buf[: len(buf) - len(caption)]
                    flush(keep_tail=False)    # text before the table becomes its own chunk
                head = rows[: len(header)]
                prev_table = {"page": rows[-1][0], "ctx": [t for _, t in cap + head],
                              "cells": filled_cells(data[-1]) if data else -1}
                prev_end = i
                sub: list[tuple[int, str]] = []
                buf = cap + head
                ctx_len = len(cap) + len(head)
                if cont:
                    ctx_n = ctx_len
                for k, (pg, row) in enumerate(rows[len(header):]):
                    if is_header_row(row):    # a sub-header inside the table: 本行 / 2024年
                        prev_is_header = k > 0 and is_header_row(rows[len(header) + k - 1][1])
                        sub = (sub + [(pg, row)]) if prev_is_header else [(pg, row)]
                        if sum(len(t) for _, t in sub) > max_size // 3:
                            sub = sub[-1:]    # a text-only table: don't let "context" grow
                    if size() + len(row) > max_size and len(buf) > ctx_len:
                        flush(keep_tail=False)
                        ctx = cap + head + [x for x in sub if x not in head and x != (pg, row)]
                        buf = [(pg, t) for _, t in ctx]   # context, re-paged to where it's used
                        ctx_len = ctx_n = len(buf)
                    buf.append((pg, row))
                continue

            level = heading_level(line)
            i += 1
            if level and (level, line.strip()) in path:
                continue  # a running chapter header repeating on each page, not a new section
            if level:
                flush(keep_tail=False)
                path = [h for h in path if h[0] < level] + [(level, line.strip())]
            buf.append((page, line))
            if size() >= max_size:
                flush(keep_tail=True)
        flush(keep_tail=False)
    return chunks


CHUNKERS = {"fixed": fixed_chunks, "section": section_chunks}


def _by_doc(pages: list[Page]) -> dict[str, list[Page]]:
    out: dict[str, list[Page]] = {}
    for p in pages:
        out.setdefault(p.doc, []).append(p)
    return out


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]
