"""Print a short summary of the lake: rows per table and a sample of each, for checking an ingest."""
from kdb_tools.lake import Lake, load_config

lake = Lake.open(load_config())
con = lake.con
try:
    for t in ("papers", "models", "datasets", "trained_on", "results", "contested"):
        print(f"{t}: {con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]} rows")
    short = lambda v: (v or "").rsplit("/", 1)[-1]
    print("\nmodels:", ", ".join(f"{a}{' ' + str(list(b)) if b else ''}" for a, b in con.execute("SELECT title, aliases FROM models ORDER BY title").fetchall()))
    print("\ndatasets:", ", ".join(r[0] for r in con.execute("SELECT title FROM datasets").fetchall()))
    print("\ntrained_on:", ", ".join(f"{short(m)}->{short(d)} ({short(r)})" for m, d, r in con.execute("SELECT model, dataset, role FROM trained_on").fetchall()))
    print("\nresults (first 40):")
    for row in con.execute("SELECT model, benchmark, suite, task, embodiment, perturbation, value, metric, trials, iri FROM results ORDER BY iri LIMIT 40").fetchall():
        m, b, s, t, e, p, v, met, n, iri = row
        print(f"  {short(m)} | {short(b)}/{short(s)} | {short(t)} | {short(e)} | {short(p) or '-'} | {v} {met} | trials={n} | {iri.split('/results/')[-1]}")
    print(f"\nlake snapshot: {lake.snapshot()}")
finally:
    lake.close()
