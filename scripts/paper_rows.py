"""Read-only: every row that cites one paper, with its fields and evidence, for the findings report.

Usage: uv run python scripts/paper_rows.py <arxiv-id>
"""
import json
import sys

from kdb_tools.lake import Lake, load_config

arxiv = sys.argv[1]
lake = Lake.open(load_config())
con = lake.con
short = lambda v: v.rsplit("/", 1)[-1] if isinstance(v, str) and v.startswith("https://") else v
try:
    sha = con.execute("SELECT media FROM papers WHERE arxiv_id = ?", [arxiv]).fetchone()
    sha = sha[0] if sha else None
    for table in ("papers", "models", "datasets", "trained_on", "results", "contested", "analyses"):
        cur = con.execute(f"SELECT * FROM {table}")
        cols = [c[0] for c in cur.description]
        for r in cur.fetchall():
            row = dict(zip(cols, r))
            ev = row.get("evidence")
            if isinstance(ev, str):
                ev = json.loads(ev)
            ours = [e for e in (ev or []) if e.get("sha256") == sha]
            if not ours and arxiv not in str(row.get("iri", "")):
                continue
            fields = {k: short(v) for k, v in row.items() if k not in ("evidence", "iri") and v not in (None, [], "")}
            print(f"{table}: {row['iri'].split('/def-himani/')[-1]}")
            print(f"    {fields}")
            for e in ours:
                what = f"value {e['value']}" if e.get("value") else f'"{(e.get("quote") or "")[:200]}"'
                print(f"    p.{e.get('page')}: {what}")
finally:
    lake.close()
