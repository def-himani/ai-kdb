"""write_rows: the facts of one paper become rows of the VLA tables. Plain code, no model.

- One row per paper, model and dataset across the whole lake. Names are matched after normalizing
  (pi-0, π0, pi_0 are one model), and a new name becomes an alias of the existing row.
- Row IRIs come from what the row is, so ingesting a paper again finds the same rows.
- Every quote and table value is located with kdb_tools.locate, highlighted in annotated/<id>.pdf,
  and cited as a MediaRef with its bbox. Evidence that cannot be located is dropped, with a reason.
- An existing row is only written when this paper adds something to it (an alias), so an
  incremental ingest touches only the rows the paper affects.
- A result that differs from another paper's result under the same conditions gets a contested row.
"""

from __future__ import annotations

import hashlib
import re

import pdfplumber
from kdb_tools.actions import Context, Failed
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.annotate import highlight
from kdb_tools.locate import find_quote

from .terms import Terms, norm

VLA = "https://kdb.aegean.ai/vla/classes/"
CLASS = {"papers": VLA + "paper", "models": VLA + "model", "datasets": VLA + "dataset",
         "trained_on": VLA + "trained-on", "results": VLA + "result", "contested": VLA + "contested"}
OURS = re.compile(r"\bour (best )?(model|method)\b|\(?\bours\b\)?", re.I)


def slug(text: str) -> str:
    s = text.lower().replace("π", "pi")
    return re.sub(r"[^a-z0-9.]+", "-", s).strip("-.") or "x"


FOREIGN = re.compile(r"[^\x00-\u024F\u0370-\u03FF\u2010-\u2015]")  # not Latin, Greek or a dash


def _clean_name(name: str, method: str | None) -> str:
    # A word in another script is noise the model added ("OpenVLA පුද්ගيه"), not part of the name.
    name = " ".join(w for w in name.split() if not FOREIGN.search(w)) or name
    if not OURS.search(name):
        return name.strip()
    stripped = OURS.sub("", name).strip(" -,")
    stripped = re.sub(r"\(\s*\)", "", stripped).strip()
    if re.fullmatch(r"\(.*\)", stripped):  # "Ours (best)": only a note is left
        stripped = ""
    return stripped or method or name


SIZE = re.compile(r"\s*\(\s*\d+(?:\.\d+)?\s*[BM]\s*\)", re.I)  # "(7B)", "(55B)": a size note, not a variant


def canon(name: str) -> str:
    """The key two names of one entity share: π0 = pi0 = pi_0 = pi-zero, RT-2-X (55B) = RT-2-X."""
    s = SIZE.sub("", name).replace("zero", "0").replace("Zero", "0")
    s = re.sub(r"\s*\((OXE|OpenX)\)", "", s)
    s = re.sub(r"\s+(datasets?|data)\s*$", "", s.strip(), flags=re.I)  # "Open X-Embodiment dataset" = "Open X-Embodiment"
    # "Octo fine-tuned" = "Octo"; a whole word only, so "OpenVLA-OFT" keeps its "FT"
    s = re.sub(r"[\s-]*\(?\b(fine-?tuned|finetuned|ft)\b\)?\s*$", "", s.strip(), flags=re.I)
    return norm(s)


def initials(name: str) -> str:
    """'Open X-Embodiment' -> 'oxe': an all-caps acronym of a name names the same thing."""
    words = [w for w in re.split(r"[\s\-_/]+", re.sub(r"\(.*?\)", "", name)) if w]
    return "".join(w[0] for w in words).lower() if len(words) >= 2 else ""


GENERIC_DATA = re.compile(r"\b(dataset|datasets|data|mixture|demonstrations?|trajectories|split|splits|assets|tasks?)\b", re.I)


def junk_entity(table: str, name: str) -> str | None:
    """Why a name the model offered is not a model or dataset of its own, or None when it is fine."""
    n = name.strip()
    if len(norm(n)) < 2 or re.fullmatch(r"π|pi|ours|baseline|model|setting \d+|vision-language-action models?", n, re.I):
        return "not a name"
    if table == "models" and re.search(r"\bhead$|^\d+-layer|\bencoder$|\bbackbone$", n, re.I):
        return "a model component, not a model"
    if table == "datasets":
        if re.fullmatch(r"[A-Z]{1,3}", n):
            return "an abbreviation from a table, not a dataset name"
        if n == n.lower() and GENERIC_DATA.search(n):
            return "a description, not a dataset name"
        if re.search(r"<[^>]*>", n):
            return "a template with a placeholder, not a dataset name"
        if re.search(r"\band\b|,", n) and GENERIC_DATA.search(n):
            return "a list of datasets, not one dataset name"
    return None


class Registry:
    """Existing papers, models and datasets, by every normalized title and alias."""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.rows: dict[str, dict] = {}  # iri -> {"table", "title", "aliases"}
        self.by_name: dict[str, str] = {}
        for table in ("papers", "models", "datasets"):
            cols = "iri, title, NULL" if table == "papers" else "iri, title, aliases"
            try:
                found = ctx.lake.con.execute(f"SELECT {cols} FROM {table}").fetchall()
            except Exception:
                found = []
            for iri, title, aliases in found:
                self._index(iri, table, title, list(aliases or []), new=False)

    def _index(self, iri, table, title, aliases, new):
        self.rows[iri] = {"table": table, "title": title, "aliases": aliases, "new": new, "added": []}
        for n in [title, *aliases]:
            self.by_name.setdefault(canon(n), iri)

    def find(self, name: str) -> str | None:
        return self.by_name.get(canon(name))

    def entity(self, table: str, name: str, aliases: list[str]) -> str:
        """The IRI of the one row for this entity, made if new; new names become aliases."""
        # Look up by the name only: an alias the model offers (such as "OpenVLA" for OpenVLA-OFT) could merge two
        # different models. Aliases are added to the row below, unless another row already has them.
        iri = self.find(name) if self.find(name) and self.rows[self.find(name)]["table"] == table else None
        base = re.sub(r"\s+(datasets?|data)$", "", name.strip(), flags=re.I)
        if iri is None and re.fullmatch(r"[A-Z0-9]{2,6}", base):  # an acronym of an existing entity
            iri = next((i for i, r in self.rows.items() if r["table"] == table and initials(r["title"]) == base.lower()), None)
        if iri is None:
            iri = next((i for i, r in self.rows.items() if r["table"] == table and re.fullmatch(r"[A-Z0-9]{2,6}", r["title"])
                        and initials(name) == r["title"].lower()), None)  # the acronym came first
        if iri is None:
            iri = f"{self.ctx.iri_base}{table}/{slug(name)}"
            if iri in self.rows:  # the slug is taken by another entity
                iri += "-" + hashlib.sha1(name.encode()).hexdigest()[:6]
            self._index(iri, table, name, [], new=True)
        row = self.rows[iri]
        for n in [name, *aliases]:
            key = canon(n)
            if key and self.by_name.get(key) in (None, iri) and key not in {canon(row["title"]), *map(canon, row["aliases"])}:
                row["aliases"].append(n)
                row["added"].append(n)
                self.by_name[key] = iri
        return iri


class Evidence:
    """Finds quotes and values on their pages and collects the highlights to write."""

    def __init__(self, paper):
        self.paper = paper
        self.doc = pdfplumber.open(paper.pdf)
        self.marks: list[tuple] = []

    def close(self):
        self.doc.close()

    def _page(self, n):
        return self.doc.pages[n - 1] if 1 <= n <= len(self.doc.pages) else None

    def quote(self, page: int, text: str, comment: str) -> dict | None:
        p = self._page(page)
        boxes = find_quote(p, text) if p else []
        if not boxes:
            return None
        self.marks.append((page, text, comment, boxes[0]))
        return {"sha256": self.paper.sha256, "page": page, "quote": text, "bbox": boxes[0]}

    def value(self, page: int, value: str, row_label: str, col_label: str, comment: str) -> dict | None:
        """The cell that holds value, at the height of its row label and closest to its column header."""
        p = self._page(page)
        boxes = find_quote(p, value) if p else []
        if not boxes:
            return None
        # The value must sit on its row's line when the row label is printed on the page: a model that swaps
        # two rows' numbers cites values that are on the page, but on the wrong row.
        rows = find_quote(p, row_label) if row_label else []
        if rows:
            boxes = [b for b in boxes if any(abs((b[1] + b[3]) / 2 - (r[1] + r[3]) / 2) < max(4, (r[3] - r[1]) / 2 + 2)
                                             for r in rows)]
            if not boxes:
                return None
        if len(boxes) > 1:
            cols = find_quote(p, col_label) if col_label else []
            if cols and len(boxes) > 1:
                boxes.sort(key=lambda b: min(abs((b[0] + b[2]) / 2 - (c[0] + c[2]) / 2) for c in cols))
        self.marks.append((page, value, comment, boxes[0]))
        return {"sha256": self.paper.sha256, "page": page, "value": value, "bbox": boxes[0]}


def _number(text: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(m.group()) if m else None


def _upsert(ctx: Context, table: str, rows: list[dict], dropped: list[str]) -> list[str]:
    """Write rows of one class; if the batch is refused, write them one by one and drop the bad ones."""
    if not rows:
        return []
    params = {"class_iri": CLASS[table], "rows": rows}
    try:
        UpsertObjects().submit(ctx, params, UpsertObjects().dry_run(ctx, params))
        return [f"{table}/{r['iri']}" for r in rows]
    except Failed:
        pass
    done = []
    for r in rows:
        one = {"class_iri": CLASS[table], "rows": [r]}
        try:
            UpsertObjects().submit(ctx, one, UpsertObjects().dry_run(ctx, one))
            done.append(f"{table}/{r['iri']}")
        except Failed as e:
            dropped.append(f"{table}/{r['iri']}: {'; '.join(e.messages)}")
    return done


def write_rows(ctx: Context, paper, facts) -> tuple[list[str], list[str]]:
    from .ingest import VERSIONS

    terms = Terms.load(ctx.root)
    reg = Registry(ctx)
    ev = Evidence(paper)
    dropped: list[str] = []
    method = facts.method_name
    base = ctx.iri_base
    try:
        # papers
        paper_iri = f"{base}papers/{paper.arxiv_id}"
        papers = []
        if paper_iri not in reg.rows:
            title = facts.paper_title or paper.arxiv_id
            papers.append({"iri": paper_iri, "title": title, "arxiv_id": paper.arxiv_id,
                           "version": VERSIONS.get(paper.arxiv_id), "media": paper.sha256})
            reg._index(paper_iri, "papers", title, [], new=True)

        # models: the ones with a quote, then the ones that appear only in results
        model_ev: dict[str, list] = {}
        model_desc: dict[str, str] = {}
        model_vla: set[str] = set()
        for m in facts.models:
            why = junk_entity("models", _clean_name(m.name, method))
            if why:
                dropped.append(f"model {m.name!r}: {why}")
                continue
            iri = reg.entity("models", _clean_name(m.name, method), m.aliases)
            ref = ev.quote(m.page, m.quote, iri)
            if ref and len(model_ev.setdefault(iri, [])) < 3:
                model_ev[iri].append(ref)
                model_desc.setdefault(iri, m.description)
            if m.is_vla:
                model_vla.add(iri)
        for r in facts.results:
            if not junk_entity("models", _clean_name(r.model, method)):
                reg.entity("models", _clean_name(r.model, method), [])
        for t in facts.trained_on:
            if not junk_entity("models", _clean_name(t.model, method)):
                reg.entity("models", _clean_name(t.model, method), [])

        vla_term = terms.resolve("vision-language-action model", "models")
        models = []
        for iri, row in reg.rows.items():
            if row["table"] != "models":
                continue
            if row["new"]:
                r = {"iri": iri, "title": row["title"]}
                if row["aliases"]:
                    r["aliases"] = row["aliases"]
                if iri in model_ev:
                    r["evidence"] = model_ev[iri]
                    r["description"] = model_desc[iri]
                if iri in model_vla and vla_term:
                    r["model_class"] = vla_term
                models.append(r)
            elif row["added"]:
                models.append({"iri": iri, "aliases": row["aliases"]})  # a patch: only the new aliases

        # datasets
        datasets = []
        for d in facts.datasets:
            why = junk_entity("datasets", d.name)
            if why and why.startswith("an abbreviation") and any(  # "OXE" for an existing Open X-Embodiment
                    r["table"] == "datasets" and initials(r["title"]) == d.name.strip().lower() for r in reg.rows.values()):
                why = None
            if why:
                dropped.append(f"dataset {d.name!r}: {why}")
                continue
            collection = [i for i in (terms.resolve(c, "collection") for c in d.collection) if i]
            ref = ev.quote(d.page, d.quote, d.name)
            known = reg.find(d.name)
            iri = reg.entity("datasets", d.name, d.aliases)
            row = reg.rows[iri]
            if known is None and row["new"] and not any(x["iri"] == iri for x in datasets):
                if not collection or not ref:
                    dropped.append(f"datasets/{d.name}: {'no collection term' if not collection else 'quote not found'}")
                    continue
                r = {"iri": iri, "title": row["title"], "description": d.description, "collection": collection,
                     "evidence": [ref]}
                if row["aliases"]:
                    r["aliases"] = row["aliases"]
                for col, labels, kind in (("embodiments", d.embodiments, "embodiments"), ("tasks", d.tasks, "tasks")):
                    found = [i for i in (terms.resolve(x, kind) for x in labels) if i]
                    if found:
                        r[col] = found
                datasets.append(r)
            elif not row["new"] and row["added"] and not any(x["iri"] == iri for x in datasets):
                datasets.append({"iri": iri, "aliases": row["aliases"]})

        # trained_on
        trained = {}
        dataset_iris = {r["iri"] for r in datasets} | {i for i, x in reg.rows.items() if x["table"] == "datasets" and not x["new"]}
        for t in facts.trained_on:
            m_iri = reg.find(_clean_name(t.model, method))
            d_iri = reg.find(t.dataset)
            role = terms.resolve(t.role, "roles")
            if not (m_iri and d_iri in dataset_iris and role):
                dropped.append(f"trained_on {t.model}/{t.dataset}: unknown dataset or role")
                continue
            iri = f"{base}trained-on/{m_iri.rsplit('/', 1)[-1]}/{d_iri.rsplit('/', 1)[-1]}"
            ref = ev.quote(t.page, t.quote, iri)
            if ref and iri not in trained:
                trained[iri] = {"iri": iri, "model": m_iri, "dataset": d_iri, "role": role, "evidence": [ref]}

        # results
        results = {}
        trials_refs = {}
        for r in facts.results:
            conds = {"task": terms.resolve(r.task, "tasks"), "benchmark": terms.resolve(r.benchmark, "benchmarks"),
                     "embodiment": terms.resolve(r.embodiment, "embodiments")}
            suite = terms.resolve(r.suite, "benchmarks")
            if (not suite or suite == conds["benchmark"]) and conds["benchmark"]:
                suite = terms.suite_in(f"{r.column} {r.row}", conds["benchmark"])  # "LIBERO-Long SR" names the suite
            if r.suite and not suite and norm(r.suite) != norm(r.benchmark):
                dropped.append(f"result {r.model}/{r.row}/{r.column}: waiting for suite {r.suite!r} (a proposed new "
                               f"term is added by the terms step; the second pass then writes it)")
                continue
            conds["suite"] = suite or conds["benchmark"]
            pert = terms.resolve(r.perturbation, "perturbations")
            value = _number(r.value)
            m_iri = reg.find(_clean_name(r.model, method))
            if not all(conds.values()) or value is None or not m_iri:
                missing = [f"{k} {getattr(r, k)!r}" for k, v in conds.items() if k != "suite" and not v]
                missing += [] if value is not None else [f"value {r.value!r}"]
                missing += [] if m_iri else [f"model {r.model!r}"]
                dropped.append(f"result {r.model}/{r.row}/{r.column}: waiting for {', '.join(missing)} "
                               f"(a proposed new term is added by the terms step; the second pass then writes it)")
                continue
            iri = f"{base}results/{paper.arxiv_id}/{slug(r.table)}/{slug(r.row)}/{slug(r.column)}"
            if iri in results:
                continue
            cell = ev.value(r.page, r.value, r.row, r.column, iri)
            if not cell:
                dropped.append(f"{iri}: value not found on page {r.page} in the row {r.row!r}")
                continue
            evidence = [cell]
            cap = ev.quote(r.caption.page, r.caption.quote, f"caption {r.table}") if r.caption else None
            if cap:
                evidence.append(cap)
            if r.trials and r.trials_quote:
                key = (r.trials_quote.page, r.trials_quote.quote)
                if key not in trials_refs:
                    trials_refs[key] = ev.quote(*key, f"trials {r.table}")
                if trials_refs[key] and trials_refs[key] not in evidence:
                    evidence.append(trials_refs[key])
            reported = bool(r.trials and r.trials_quote and trials_refs.get((r.trials_quote.page, r.trials_quote.quote)))
            row = {"iri": iri, "title": f"{reg.rows[m_iri]['title']} on {r.column} ({r.table}, {r.row})",
                   "model": m_iri, **conds, "value": value, "metric": r.metric,
                   "trials_reported": reported, "evidence": evidence}
            if reported:
                row["trials"] = r.trials
            if pert:
                row["perturbation"] = pert
            results[iri] = row

        contested = _contested(ctx, paper, list(results.values()))

        # highlights, then the annotated copy, then the rows
        if ev.marks:
            marked = ctx.root / "annotated" / paper.pdf.name
            highlight(paper.pdf, marked, ev.marks)
            RegisterMedia().submit(ctx, {"path": str(marked), "origin": "highlights by kdb ingest",
                                         "annotates": paper.sha256})
    finally:
        ev.close()

    written = []
    written += _upsert(ctx, "papers", papers, dropped)
    written += _upsert(ctx, "models", models, dropped)
    written += _upsert(ctx, "datasets", datasets, dropped)
    written += _upsert(ctx, "trained_on", list(trained.values()), dropped)
    written += _upsert(ctx, "results", list(results.values()), dropped)
    written += _upsert(ctx, "contested", contested, dropped)
    return written, dropped


def metric_key(metric: str | None) -> str:
    """'success rate (%)', 'Success Rate (SR)' and 'avg. success' are one metric; others compare as written."""
    m = (metric or "").lower()
    if "success" in m:
        return "success"
    if "len" in m:
        return "length"
    return norm(m)


def _contested(ctx: Context, paper, new: list[dict]) -> list[dict]:
    """A contested row for each new result that another paper reports differently under the same conditions."""
    out = []
    own = f"{ctx.iri_base}results/{paper.arxiv_id}/"
    for r in new:
        try:
            older = ctx.lake.con.execute(
                "SELECT iri, value FROM results WHERE model = ? AND task = ? AND benchmark = ? AND suite = ? "
                "AND embodiment = ? AND coalesce(perturbation, '') = ? AND iri NOT LIKE ?",
                [r["model"], r["task"], r["benchmark"], r["suite"], r["embodiment"], r.get("perturbation") or "",
                 own + "%"]).fetchall()
        except Exception:
            older = []
        older = [(i, v) for i, v, m in ((i, v, ctx.lake.con.execute("SELECT metric FROM results WHERE iri = ?", [i]).fetchone()[0])
                                       for i, v in older) if metric_key(m) == metric_key(r["metric"])]
        for old_iri, old_value in older:
            if old_value is None or abs(float(old_value) - r["value"]) < 1e-9:
                continue
            h = hashlib.sha1(f"{old_iri}|{r['iri']}".encode()).hexdigest()[:10]
            out.append({"iri": f"{ctx.iri_base}contested/{paper.arxiv_id}/{h}", "claim": f"{old_iri}#evidence/0",
                        "disputed_by": [f"{r['iri']}#evidence/0"], "evidence": [r["evidence"][0]]})
    return out
