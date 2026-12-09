"""Column-aware page text for the ingest agent.

pdfplumber's extract_text reads each printed line across the whole page. On a two-column page with
two tables side by side, one printed line then holds a row of each table, and the numbers of the
right table end up under the row label of the left one. Here each page is cut into horizontal bands:
a band whose lines cross the middle of the page is read as full width, and a band whose lines leave
the middle empty is read as two columns, the left column first. Wide gaps inside a line become " | "
so table cells stay apart.
"""

from __future__ import annotations

import re
from pathlib import Path

import pdfplumber

GUTTER = 6.0  # half-width, in points, of the strip around the middle of the page that a column page leaves empty
CELL_GAP = 9.0  # a gap between words wider than this, in points, separates two table cells


def _lines(words: list[dict]) -> list[list[dict]]:
    """Words grouped into printed lines, top to bottom."""
    out: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if out and abs(out[-1][0]["top"] - w["top"]) <= 2.5:
            out[-1].append(w)
        else:
            out.append([w])
    return [sorted(line, key=lambda w: w["x0"]) for line in out]


def _render(line: list[dict]) -> str:
    parts = [line[0]["text"]]
    for prev, w in zip(line, line[1:]):
        parts.append((" | " if w["x0"] - prev["x1"] > CELL_GAP else " ") + w["text"])
    return "".join(parts)


def page_text(page) -> str:
    words = page.extract_words(use_text_flow=False, keep_blank_chars=False, x_tolerance=1)  # tight: some PDFs have no space glyphs
    if not words:
        return ""
    mid = page.width / 2
    lo, hi = mid - GUTTER, mid + GUTTER

    def crosses(line):
        return any(w["x0"] < hi and w["x1"] > lo for w in line)

    out: list[str] = []
    band: list[list[dict]] = []  # consecutive lines that leave the middle empty

    def flush():
        if not band:
            return
        left = [[w for w in line if w["x1"] <= mid] for line in band]
        right = [[w for w in line if w["x0"] >= mid] for line in band]
        two_sided = sum(1 for line in right if line) and sum(1 for line in left if line)
        if two_sided and len(band) > 1:
            out.extend(_render(line) for line in left if line)
            out.append("--- right column ---")
            out.extend(_render(line) for line in right if line)
        else:
            out.extend(_render(line) for line in band)
        band.clear()

    for line in _lines(words):
        if crosses(line):
            flush()
            out.append(_render(line))
        else:
            band.append(line)
    flush()
    return "\n".join(out)


CITATION = re.compile(r"^\s*\[\d+\]|arXiv preprint|In Proceedings|Conference on|\bet al\.|pp\. \d|\b(19|20)\d\d\.\s*$")


def is_references(text: str) -> bool:
    """A page that is mostly bibliography: its entries name papers, not facts, so the agent skips it."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if lines and lines[0].strip().lower() in {"references", "bibliography"}:
        return True
    return len(lines) > 8 and sum(bool(CITATION.search(ln)) for ln in lines) / len(lines) > 0.35


def page_texts(pdf: Path) -> list[str]:
    """Each page's text; a bibliography page becomes an empty string."""
    with pdfplumber.open(pdf) as doc:
        texts = [page_text(p) for p in doc.pages]
    return ["" if is_references(t) else t for t in texts]


def chunks(texts: list[str], pages_per_chunk: int = 2) -> list[list[int]]:
    """Runs of page numbers, counted from 1, leaving out empty and bibliography pages."""
    pages = [n + 1 for n, t in enumerate(texts) if t.strip()]
    return [pages[i:i + pages_per_chunk] for i in range(0, len(pages), pages_per_chunk)]


def prompt_for(texts: list[str], pages: list[int]) -> str:
    return "\n".join(f"=== page {p} ===\n{texts[p - 1]}" for p in pages)
