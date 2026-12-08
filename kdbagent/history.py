"""The question history (SQLite next to the kDB), `ask --show` and `ask --save`.

Every answer is stored with its citations, the model, the token counts, the git commit of the kDB and
the lake snapshot at the time, and the full conversation, so a later ingest that changes a row shows
which earlier answers relied on the old version.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from kdb_tools.actions import Context, Failed
from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.tools import KdbTools

ANALYSIS = "https://kdb.aegean.ai/vla/classes/analysis"

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
  id INTEGER PRIMARY KEY, at TEXT, question TEXT, answer TEXT, answerable INTEGER, citations TEXT,
  model TEXT, input_tokens INTEGER, output_tokens INTEGER, kdb_commit TEXT, lake_snapshot INTEGER,
  conversation TEXT, saved_iri TEXT)
"""


def db(root: Path) -> sqlite3.Connection:
    con = sqlite3.connect(root.parent / "history.sqlite")
    con.execute(SCHEMA)
    return con


def git_commit(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def record(ctx: Context, question: str, text: str, ans, cites: list[dict], model: str, run, saved: str | None) -> int:
    usage = run.usage() if callable(run.usage) else run.usage
    try:
        conversation = run.all_messages_json().decode()
    except Exception:
        conversation = "[]"
    with db(ctx.root) as con:
        cur = con.execute(
            "INSERT INTO questions (at, question, answer, answerable, citations, model, input_tokens, output_tokens, "
            "kdb_commit, lake_snapshot, conversation, saved_iri) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), question, text, int(ans.answerable),
             json.dumps(cites), model, usage.input_tokens, usage.output_tokens, git_commit(ctx.root),
             ctx.lake.snapshot(), conversation, saved))
        return cur.lastrowid


def show_history(root: Path, paper: str | None = None) -> str:
    with db(root) as con:
        rows = con.execute("SELECT id, at, question, answer, citations, model, input_tokens, output_tokens, "
                           "kdb_commit, lake_snapshot, saved_iri FROM questions ORDER BY id").fetchall()
    out = []
    for i, at, q, a, cites, model, tin, tout, commit, snap, saved in rows:
        cites = json.loads(cites or "[]")
        if paper and not any(c.get("paper") == paper for c in cites):
            continue
        out.append(f"#{i}  {at}  model={model}  tokens={tin}/{tout}  kdb={str(commit)[:8]}  snapshot={snap}"
                   + (f"  saved={saved}" if saved else ""))
        out.append(f"Q: {q}")
        out.append("A: " + a.replace("\n", "\n   "))
        out.append("")
    return "\n".join(out) if out else "no questions yet" + (f" citing {paper}" if paper else "")


def show(ctx: Context, cites: list[dict], outdir: Path) -> list[Path]:
    """A PNG of each cited region, cut from the highlighted copy of the page; inline in iTerm2 and similar."""
    import pypdfium2 as pdfium

    outdir.mkdir(parents=True, exist_ok=True)
    made = []
    for n, c in enumerate(cites):
        if not c.get("paper") or not c.get("bbox"):
            continue
        pdf = ctx.root / "annotated" / f"{c['paper']}.pdf"
        if not pdf.exists():
            pdf = ctx.root / "papers" / f"{c['paper']}.pdf"
        doc = pdfium.PdfDocument(str(pdf))
        page = doc[c["page"] - 1]
        h = page.get_height()
        scale = 2.5
        img = page.render(scale=scale, draw_annots=True).to_pil()
        x0, y0, x1, y1 = c["bbox"]
        m = 30
        box = (max(0, (x0 - m) * scale), max(0, (h - y1 - m) * scale), min(img.width, (x1 + m) * scale),
               min(img.height, (h - y0 + m) * scale))
        path = outdir / f"cite-{n + 1}-{c['paper']}-p{c['page']}.png"
        img.crop(box).save(path)
        doc.close()
        made.append(path)
        if os.environ.get("TERM_PROGRAM") in {"iTerm.app", "WezTerm"}:  # inline image protocol
            import base64
            data = base64.b64encode(path.read_bytes()).decode()
            sys.stdout.write(f"\033]1337;File=inline=1;width=80%:{data}\a\n")
        print(f"  [{n + 1}] {c['paper']} p.{c['page']} -> {path}")
    return made


def save(ctx: Context, question: str, ans, cites: list[dict]) -> str | None:
    """The answer as an analyses row. It is checked with okf-validate and okf-ground; if it fails, it is undone."""
    if not ans.answerable or not cites:
        print("not saved: the answer has no citations")
        return None
    iri = f"{ctx.iri_base}analyses/{hashlib.sha1(question.strip().lower().encode()).hexdigest()[:12]}"
    evidence, seen = [], set()
    for c in cites:
        key = (c["sha256"], c["page"], tuple(c["bbox"] or []), c.get("quote"), c.get("value"))
        if key in seen:
            continue
        seen.add(key)
        e = {"sha256": c["sha256"], "page": c["page"], "bbox": c["bbox"]}
        e.update({"quote": c["quote"]} if c.get("quote") else {"value": c["value"]})
        evidence.append(e)
    row = {"iri": iri, "title": question.strip()[:120], "question": question.strip(),
           "answer": " ".join(cl.text for cl in ans.claims), "drew_on": sorted({c["row"] for c in cites}),
           "evidence": evidence}
    params = {"class_iri": ANALYSIS, "rows": [row]}
    try:
        action = UpsertObjects().submit(ctx, params, UpsertObjects().dry_run(ctx, params))
    except Failed as e:
        print("not saved: " + "; ".join(e.messages))
        return None
    checked = KdbTools(ctx.root, ctx=ctx).check_pages([f"analyses/{iri}"])
    if checked.errors:
        from kdb_tools.actions.types import RevertAction
        if action:
            RevertAction().submit(ctx, {"action_id": action})
        print("not saved: " + "; ".join(f"{p.rule}: {p.message}" for p in checked.errors))
        return None
    print(f"saved as {iri}")
    return iri
