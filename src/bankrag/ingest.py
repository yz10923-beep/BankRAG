"""PDF -> pages. Keeps page numbers (they are the gold evidence) and tables as Markdown.

Bank annual reports put most numbers in tables. Plain get_text() flattens a table into a
column of numbers with no row/column labels, which no retriever can match and no LLM can
read reliably. So each table becomes a Markdown table placed where it sits on the page.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf

HEADER_FOOTER_BAND = 0.06
SCOPE_LABEL = re.compile(r"本集团|本行|本公司|本集团及本行|集团|银行")  # drop text in the top/bottom 6% of a page (running headers, page nos)


@dataclass
class Page:
    doc: str      # file stem, e.g. "招商银行_2025年报"
    page: int     # 1-based PDF page number
    text: str


def _rects_overlap(a: tuple, b: tuple) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


FOOTNOTE_MARK = re.compile(r"\s*[\d（）()]{1,4}\s*")


def strip_footnote_marks(page: pymupdf.Page) -> int:
    """Remove superscript footnote markers before extraction. Otherwise "金融债券¹27,399.12"
    is extracted as "金融债券127,399.12", silently turning a number into a different one.
    The redaction only changes the in-memory page, never the PDF on disk; line art is
    kept so table detection still sees the ruling lines."""
    marks = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["flags"] & pymupdf.TEXT_FONT_SUPERSCRIPT and FOOTNOTE_MARK.fullmatch(span["text"]):
                    r = pymupdf.Rect(span["bbox"])
                    # shrink so a neighbouring normal-size digit is never caught
                    marks.append(r + (r.width * 0.2, r.height * 0.2, -r.width * 0.2, -r.height * 0.2))
    for r in marks:
        page.add_redact_annot(r)
    if marks:
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                              graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    return len(marks)


def extract_page(page: pymupdf.Page, tables: bool = True) -> str:
    strip_footnote_marks(page)
    h = page.rect.height
    top, bottom = h * HEADER_FOOTER_BAND, h * (1 - HEADER_FOOTER_BAND)
    items: list[tuple[float, str]] = []
    tables_found: list[tuple[tuple, str]] = []  # (bbox, markdown with whitespace removed)
    if tables:
        try:
            for t in page.find_tables().tables:
                md = t.to_markdown(clean=True).strip()
                if md:
                    tables_found.append((tuple(t.bbox), re.sub(r"\s+", "", md)))
                    items.append((t.bbox[1], md))
        except Exception:  # table detection is best-effort; never lose the page over it
            tables_found, items = [], []
    for x0, y0, x1, y1, text, _no, btype in page.get_text("blocks", sort=True):
        if btype != 0 or y1 < top or y0 > bottom:
            continue
        text = text.strip()
        if not text:
            continue
        inside = [(tb, md) for tb, md in tables_found if _rects_overlap((x0, y0, x1, y1), tb)]
        if inside:
            # Text inside a table's area is normally a cell and already in the Markdown, so it
            # is dropped. The exception is a scope label printed above the columns ("本集团" /
            # "本行") that the grid does not cover: without it, the group and bank-only versions
            # of a table are indistinguishable. Keep such a label, placed just above its table.
            # The label can share a text block with column headers, so check line by line.
            tb, md = inside[0]
            for line in text.splitlines():
                label = re.sub(r"\s+", "", line)
                if SCOPE_LABEL.fullmatch(label) and label not in md:
                    items.append((tb[1] - 0.01, label))
            continue
        items.append((y0, text))
    items.sort(key=lambda it: it[0])
    return "\n".join(t for _, t in items)


def ingest_pdf(path: Path, tables: bool = True) -> list[Page]:
    with pymupdf.open(path) as pdf:
        return [Page(path.stem, i + 1, extract_page(p, tables)) for i, p in enumerate(pdf)]


def ingest_dir(raw_dir: Path, out: Path, tables: bool = True) -> list[Page]:
    pages: list[Page] = []
    pdfs = sorted(raw_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs in {raw_dir}. Put the annual reports there first.")
    for pdf in pdfs:
        got = ingest_pdf(pdf, tables)
        print(f"  {pdf.name}: {len(got)} pages, {sum(len(p.text) for p in got):,} chars")
        pages.extend(got)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
    return pages


def clean_pages(pages: list[Page], min_share: float = 0.3) -> list[Page]:
    """Post-extraction cleanup, cheap enough to run on every load:
    - drop running headers/footers: short lines on >= min_share of a doc's pages
      (but keep unit notes like "金额单位均为人民币百万元": units decide if an answer is right);
    - strip table markup noise ("**" bold, "<br>" inside cells)."""
    by_doc: dict[str, list[Page]] = {}
    for pg in pages:
        by_doc.setdefault(pg.doc, []).append(pg)
    out: list[Page] = []
    for doc_pages in by_doc.values():
        counts = Counter(ln.strip() for pg in doc_pages for ln in set(pg.text.splitlines()))
        cutoff = max(3, min_share * len(doc_pages))
        drop = {ln for ln, n in counts.items()
                if n >= cutoff and len(ln) < 40 and not ln.startswith("|") and "单位" not in ln
                and not SCOPE_LABEL.fullmatch(ln)}  # 本集团/本行 repeat by design; keep them
        for pg in doc_pages:
            lines = [ln.replace("**", "").replace("<br>", " ") for ln in pg.text.splitlines()
                     if ln.strip() not in drop]
            out.append(Page(pg.doc, pg.page, "\n".join(lines)))
    return out


def load_pages(path: Path, clean: bool = True) -> list[Page]:
    with path.open(encoding="utf-8") as f:
        pages = [Page(**json.loads(line)) for line in f]
    return clean_pages(pages) if clean else pages
