"""Read-only check of every results row: is its model named on the same printed line as its table value?

A model that swaps two rows' numbers cites values that are on the page, but on another row's line. For each
result this prints OK, or SUSPECT with the text of the line the value sits on, so a person can judge. A
table that names models in its header instead of its rows shows up as SUSPECT too; those are false alarms.
Nothing is written to the lake, the kDB or git.
"""
import json
import re
from collections import Counter
from pathlib import Path

import pdfplumber
from kdb_tools.lake import Lake, load_config

from kdbagent.terms import norm

lake = Lake.open(load_config())
con = lake.con
pdfs: dict[str, pdfplumber.PDF] = {}


def line_text(pdf, page: int, bbox) -> str:
    """The words printed on the same line as bbox, left to right."""
    p = pdf.pages[page - 1]
    mid = p.height - (bbox[1] + bbox[3]) / 2  # evidence boxes count y from the bottom of the page
    words = [w for w in p.extract_words(x_tolerance=1) if abs((w["top"] + w["bottom"]) / 2 - mid) < 3]
    return " ".join(w["text"] for w in sorted(words, key=lambda w: w["x0"]))


try:
    papers = dict(con.execute("SELECT media, arxiv_id FROM papers").fetchall())
    names = {iri: [t, *(a or [])] for iri, t, a in con.execute("SELECT iri, title, aliases FROM models").fetchall()}
    rows = con.execute("SELECT iri, model, value, evidence FROM results ORDER BY iri").fetchall()
    verdicts = Counter()
    suspects = []
    for iri, model, value, evidence in rows:
        if isinstance(evidence, str):
            evidence = json.loads(evidence)
        cell = next((e for e in (evidence or []) if e.get("value")), None)
        arxiv = papers.get(cell.get("sha256")) if cell else None
        if not cell or not arxiv or not cell.get("bbox"):
            verdicts["no table cell"] += 1
            continue
        if arxiv not in pdfs:
            pdfs[arxiv] = pdfplumber.open(Path("kdb/papers") / f"{arxiv}.pdf")
        line = line_text(pdfs[arxiv], cell["page"], cell["bbox"])
        keys = {norm(re.sub(r"\(.*?\)", "", n)) for n in names.get(model, [])} | {norm(n) for n in names.get(model, [])}
        if any(k and k in norm(line) for k in keys):
            verdicts["OK"] += 1
        else:
            verdicts["SUSPECT"] += 1
            suspects.append((arxiv, cell["page"], iri.split("/results/")[-1], names.get(model, ["?"])[0], cell["value"], line))
    print(f"{len(rows)} results: " + ", ".join(f"{k} {v}" for k, v in verdicts.most_common()))
    print("\nSUSPECT: the model's name is not on the value's line (paper p.page | row | model | value | the line)")
    for a, pg, r, m, v, line in suspects:
        print(f"  {a} p.{pg} | {r} | {m} | {v} | {line[:140]}")
finally:
    for pdf in pdfs.values():
        pdf.close()
    lake.close()
