"""ask "<question>": answer from the lake alone, citing evidence for every sentence.

The agent reads rows through read-only search tools. Every tool result is small: rows without their
quotes unless asked, and long lists cut with a note saying how many were left out, so a request
never outgrows the context (a server cuts an oversized prompt without an error). Each claim of the
answer names a row and the entries of its evidence; the validator sends back a claim whose row or
evidence entry does not exist. When the rows hold no answer, the agent says so (answerable=false).
The agent has no action tools, so it cannot change the lake.
"""

from __future__ import annotations

import functools
import json
import re
import threading

from kdb_tools.actions import Context
from kdb_tools.tools import KdbTools, ToolInputError
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, ModelRetry, PromptedOutput, RunContext

from .terms import Terms, norm

INSTRUCTIONS = """\
You answer questions about vision-language-action (VLA) robot models using ONLY the rows of a knowledge base:
papers, models, datasets, trained_on links (which model was trained on which dataset, and in what role),
results (a number for a model under conditions: task, benchmark, suite, robot, perturbation), contested
claims (two papers disagree) and saved analyses.

How to work (be brief: a few tool calls are enough for most questions):
- Search rows with search_results, trained_on or contested. Their rows already carry their evidence entries
  (index, paper, page, value or quote), so you can cite them directly. Use find_entities only when a name is
  not found, and get_row only for a row whose evidence you have not seen.
- Once the rows you found answer the question, stop searching and give the answer.
- If two or three searches find nothing relevant, set answerable to false. Do not keep searching.
- Compare results only when their conditions (benchmark, suite, task, robot, perturbation, metric) match.
  Say which paper each number comes from. When several papers report a number for the same thing, give each
  one as its own claim. If a contested row exists, report both numbers. Keep iris out of the claim text.
- Every sentence of your answer is a claim naming ONE row by its full iri (row_iri) and the indexes of that row's evidence entries
  that support it. Do not state anything that no row supports.
- If the rows do not contain the answer, set answerable to false and say what is missing in note. Do not
  answer from your own knowledge. A partial answer is fine when the rows support part of it.
"""


class Claim(BaseModel):
    # The model sees "row_iri": named "object", it was filled with words such as "claim" instead of an iri.
    model_config = ConfigDict(populate_by_name=True)
    text: str = Field(description="one sentence of the answer, in your own words")
    object: str = Field(alias="row_iri", description="the iri of the row the evidence is on, exactly as a tool showed "
                        "it (it starts with https://)")
    evidence: list[int] = Field(min_length=1, description="indexes into that row's evidence list, counted from 0")


class Answer(BaseModel):
    answerable: bool = Field(description="false when the rows do not contain the answer")
    claims: list[Claim] = Field(default_factory=list)
    note: str = Field(default="", description="when not answerable, what is missing")


class Lookup:
    """What the tools read: the lake through KdbTools, the terms, and plain SQL over the tables."""

    TABLES = ("papers", "models", "datasets", "trained_on", "results", "contested", "analyses")

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.kt = KdbTools(ctx.root, ctx=ctx)
        self.terms = Terms.load(ctx.root)
        self.con = ctx.lake.con
        self.papers = {sha: arxiv for sha, arxiv in self._q("SELECT media, arxiv_id FROM papers")}

    def _q(self, sql: str, args: list | None = None) -> list[tuple]:
        try:
            return self.con.execute(sql, args or []).fetchall()
        except Exception:
            return []

    def short(self, iri: str | None) -> str | None:
        return (self.terms.label(iri) or iri.rsplit("/", 1)[-1]) if iri else None

    def entity_iris(self, name: str, table: str) -> list[str]:
        """Rows named name: exactly, then without qualifiers ("fine-tuned OpenVLA" = OpenVLA), then by substring."""
        rows = self._q(f"SELECT iri, title, aliases FROM {table}")
        if name.strip().startswith("https://"):  # the model often passes the iri a tool showed it
            return [i for i, _, _ in rows if i == name.strip()]
        for key in (norm(name), norm(QUALIFIERS.sub(" ", name))):
            exact = [i for i, t, a in rows if key and key in {norm(t), *map(norm, a or [])}]
            if exact:
                return exact
        key = norm(QUALIFIERS.sub(" ", name)) or norm(name)
        return [i for i, t, a in rows if key and any(key in norm(n) for n in [t, *(a or [])])]

    def evidence(self, iri: str) -> list[dict]:
        """A row's evidence entries, short: what a claim cites by index."""
        ev = (self.kt.get_object(iri) or {}).get("evidence") or []
        return [{"index": n, "paper": self.papers.get(e.get("sha256"), (e.get("sha256") or "")[:12]),
                 "page": e.get("page"), **({"value": e["value"]} if e.get("value") else {}),
                 **({"quote": e["quote"][:160]} if e.get("quote") and not e.get("value") else {})}
                for n, e in enumerate(ev)]

    def term_set(self, label: str | None, *kinds: str) -> set[str] | None:
        if not label:
            return None
        iri = self.terms.resolve(label, *kinds)
        if not iri:
            raise ToolInputError(f"{label!r} is not a term; known {'/'.join(kinds)} terms: "
                                 + "; ".join(t.label for t in self.terms.of_kind(*kinds))[:1500])
        return self.terms.narrower(iri)


QUALIFIERS = re.compile(r"\b(fine-?tuned|finetuned|pre-?trained|base|original|model|policy)\b", re.I)


def cap(rows: list, limit: int, what: str) -> dict:
    out = {"count": len(rows), what: rows[:limit]}
    if len(rows) > limit:
        out["note"] = f"{len(rows) - limit} more not shown; narrow the search"
    return out


# The model can ask for several tools at once, and they run in parallel threads; one DuckDB connection takes
# one call at a time ("connection is busy"), so the tools take turns.
_LAKE = threading.Lock()


def _retry(fn):
    @functools.wraps(fn)
    def wrapped(ctx, *args, **kwargs):
        try:
            with _LAKE:
                out = fn(ctx, *args, **kwargs)
        except ToolInputError as e:  # a call the model should correct: it gets the message
            raise ModelRetry(str(e)) from e
        key = (fn.__name__, repr(args), repr(sorted(kwargs.items())))
        seen = ctx.deps.__dict__.setdefault("seen", set())
        if key in seen and isinstance(out, dict):  # a model can repeat one call until it runs out of requests
            out = {**out, "note": "You made this exact call before and got this same result. Do not repeat it: "
                                  "use another tool (trained_on, search_results, contested) or give your answer now."}
        seen.add(key)
        return out
    return wrapped


def make_agent(model, settings: dict | None = None, retries: int = 5) -> Agent[Lookup, Answer]:
    agent = Agent(model, deps_type=Lookup, output_type=Answer, instructions=INSTRUCTIONS, retries=retries,
                  model_settings=settings or None)

    @agent.tool
    @_retry
    def find_entities(ctx: RunContext[Lookup], name: str) -> dict:
        """Papers, models and datasets whose title or alias matches name (pi0, π0 and pi_0 match each other).
        Models and datasets come with their training links (with evidence) and how many results a model has."""
        out = []
        key = norm(QUALIFIERS.sub(" ", name)) or norm(name)
        for table in ("models", "datasets", "papers"):
            cols = "iri, title, NULL, NULL" if table == "papers" else "iri, title, aliases, description"
            for iri, title, aliases, desc in ctx.deps._q(f"SELECT {cols} FROM {table}"):
                names = [title, *(aliases or [])]
                if any(key and key in norm(n) for n in names):
                    out.append({"iri": iri, "table": table, "title": title, "aliases": list(aliases or []),
                                "description": desc})
        out = cap(out, 20, "entities")
        d = ctx.deps
        for e in out["entities"][:5]:  # the training links of the best matches, ready to cite
            if e["table"] in ("models", "datasets"):
                col = "model" if e["table"] == "models" else "dataset"
                links = d._q(f"SELECT iri, model, dataset, role FROM trained_on WHERE {col} = ?", [e["iri"]])[:10]
                e["trained_on"] = [{"iri": i, "model": d.short(m), "dataset": d.short(x), "role": d.short(r),
                                    "evidence": d.evidence(i)} for i, m, x, r in links]
            if e["table"] == "models":
                e["results"] = len(d._q("SELECT iri FROM results WHERE model = ?", [e["iri"]]))
        return out

    @agent.tool
    @_retry
    def list_terms(ctx: RunContext[Lookup], kind: str) -> list[str]:
        """The labels of the ontology terms of one kind: tasks, benchmarks, embodiments, perturbations, models,
        collection or roles."""
        return [t.label for t in ctx.deps.terms.of_kind(kind)][:80]

    @agent.tool
    @_retry
    def search_results(ctx: RunContext[Lookup], model: str | None = None, benchmark: str | None = None,
                       suite: str | None = None, task: str | None = None, embodiment: str | None = None,
                       perturbation: str | None = None, paper: str | None = None) -> dict:
        """Result rows matching every filter given, each with its evidence entries to cite. Terms include their
        narrower terms (task 'manipulation' also finds pick-and-place). A label that is not a term ('Push-T') is
        matched against every condition of the row. model is a model name or iri; paper an arXiv id."""
        d = ctx.deps
        models = set(d.entity_iris(model, "models")) if model else None
        if model and not models:
            raise ToolInputError(f"no model is named {model!r}; try find_entities")
        given = {"benchmark": (benchmark, "benchmarks"), "suite": (suite, "benchmarks"), "task": (task, "tasks"),
                 "embodiment": (embodiment, "embodiments"), "perturbation": (perturbation, "perturbations")}
        filt, loose = {}, []
        for k, (label, kind) in given.items():
            try:
                filt[k] = d.term_set(label, kind)
            except ToolInputError:  # not a term of that kind ("Push-T" as a task): match it in any condition
                filt[k], key = None, norm(label)
                loose.append(key)
        rows = d._q("SELECT iri, title, model, task, benchmark, suite, embodiment, perturbation, value, metric, "
                    "trials FROM results")
        out = []
        for iri, title, m, t, b, s, e, p, v, met, n in rows:
            if models is not None and m not in models:
                continue
            if paper and f"/results/{paper}/" not in iri:
                continue
            vals = {"benchmark": b, "suite": s, "task": t, "embodiment": e, "perturbation": p}
            if filt["benchmark"] and not ({b, s} & filt["benchmark"]):
                continue
            if any(filt[k] is not None and vals[k] not in filt[k] for k in ("suite", "task", "embodiment", "perturbation")):
                continue
            if loose and not all(any(key and key in norm(f"{x or ''} {d.short(x) or ''}") for x in (*vals.values(), title))
                                 for key in loose):
                continue
            out.append({"iri": iri, "model": d.short(m), "value": v, "metric": met, "benchmark": d.short(b),
                        "suite": d.short(s), "task": d.short(t), "embodiment": d.short(e),
                        "perturbation": d.short(p), "trials": n, "paper": iri.split("/results/")[1].split("/")[0]})
        out = cap(out, 20, "results")  # fixed: a model once filled a limit argument with a 4,000-digit number
        for r in out["results"]:
            r["evidence"] = d.evidence(r["iri"])
        return out

    @agent.tool
    @_retry
    def trained_on(ctx: RunContext[Lookup], model: str | None = None, dataset: str | None = None,
                   role: str | None = None) -> dict:
        """Training links: which model was trained on which dataset, and the role (pretraining, fine-tuning...).
        model and dataset are names or iris.
        role includes narrower roles (pretraining also finds cross-embodiment pretraining)."""
        d = ctx.deps
        ms = set(d.entity_iris(model, "models")) if model else None
        ds = set(d.entity_iris(dataset, "datasets")) if dataset else None
        roles = d.term_set(role, "roles")
        out = []
        for iri, m, ds_iri, r in d._q("SELECT iri, model, dataset, role FROM trained_on"):
            if (ms is None or m in ms) and (ds is None or ds_iri in ds) and (roles is None or r in roles):
                out.append({"iri": iri, "model": d.short(m), "dataset": d.short(ds_iri), "role": d.short(r)})
        out = cap(out, 30, "links")
        for r in out["links"]:
            r["evidence"] = d.evidence(r["iri"])
        return out

    @agent.tool
    @_retry
    def contested(ctx: RunContext[Lookup], row_iri: str | None = None) -> dict:
        """Contested claims: a row's evidence that a later paper disputes. Give row_iri to see only its disputes."""
        out = [{"iri": i, "claim": c, "disputed_by": list(b or [])}
               for i, c, b in ctx.deps._q("SELECT iri, claim, disputed_by FROM contested")
               if not row_iri or row_iri in c or any(row_iri in x for x in b or [])]
        out = cap(out, 15, "contested")
        for r in out["contested"]:
            r["evidence"] = ctx.deps.evidence(r["iri"])
        return out

    @agent.tool
    @_retry
    def get_row(ctx: RunContext[Lookup], iri: str) -> dict:
        """One row with its evidence entries numbered from 0: the paper, page and quoted sentence or table value."""
        row = ctx.deps.kt.get_object(iri)
        if row is None:
            raise ToolInputError(f"there is no row {iri}")
        ev = row.pop("evidence", None) or []
        row = {k: (ctx.deps.short(v) if isinstance(v, str) and v.startswith("https://kdb.aegean.ai/") else v)
               for k, v in row.items() if v not in (None, [], "")}
        row["evidence"] = [{"index": n, "paper": ctx.deps.papers.get(e.get("sha256"), e.get("sha256", "")[:12]),
                            "page": e.get("page"), **({"quote": e["quote"][:400]} if e.get("quote") else {}),
                            **({"value": e["value"]} if e.get("value") else {})} for n, e in enumerate(ev)]
        return row

    @agent.tool
    @_retry
    def sql(ctx: RunContext[Lookup], query: str) -> dict:
        """A read-only SQL SELECT over the tables papers, models, datasets, trained_on, results, contested and
        analyses (DuckDB syntax; use ILIKE, since LIKE is case-sensitive and iris are lowercase). At most 50 rows
        come back. Select a row's iri column (as iri) to get the evidence
        entries you need to cite it."""
        q = query.strip().rstrip(";")
        if not re.match(r"(?is)^\s*(select|with)\b", q) or re.search(r"(?i)\b(insert|update|delete|drop|alter|create|attach|copy|install|load|pragma|call|set)\b", q):
            raise ToolInputError("only a single SELECT query is allowed")
        try:
            cur = ctx.deps.con.execute(q)
            cols = [c[0] for c in cur.description]
            rows = cur.fetchmany(51)
        except Exception as e:
            raise ToolInputError(f"the query failed: {e}") from e
        out = [{c: (str(v)[:200] if v is not None else None) for c, v in zip(cols, r)} for r in rows[:50]]
        if "iri" in cols:  # rows that can be cited carry their evidence, as in the other tools
            for r in out[:15]:
                r["evidence"] = ctx.deps.evidence(r["iri"])
        return {"rows": out, **({"note": "more than 50 rows; narrow the query"} if len(rows) > 50 else {})}

    agent.output_validator(claims_cite_real_evidence)
    return agent


def claims_cite_real_evidence(ctx: RunContext[Lookup], answer: Answer) -> Answer:
    """Keep the claims whose row and evidence entries exist; send the answer back only when none is left.

    A claim citing a row or entry that does not exist is dropped rather than retried, so one wrong index
    does not cost the whole answer. Nothing unsupported is printed either way.
    """
    if not answer.answerable:
        return answer.model_copy(update={"claims": []})
    kept, problems = [], []
    for c in answer.claims:
        row = ctx.deps.kt.get_object(c.object)
        if row is None:
            problems.append(f"the row {c.object} does not exist")
            continue
        n = len(row.get("evidence") or [])
        good = [i for i in c.evidence if 0 <= i < n]
        if not good:
            problems.append(f"{c.object} has {n} evidence entries (indexes 0 to {n - 1}), not {c.evidence}")
            continue
        kept.append(c.model_copy(update={"evidence": good}))
    if not kept:
        raise ModelRetry("no claim cites a real row and evidence entry: " + "; ".join(problems)[:1500]
                         + ". Cite the iri and evidence indexes exactly as the tools showed them, or set answerable to false.")
    return answer.model_copy(update={"claims": kept})


FINISH = """\
The search budget for this question is used up. Below are the question and every tool result found so far.
Answer now from these rows only, citing each claim's row iri and evidence indexes as shown in the results.
If they do not contain the answer, set answerable to false and say what is missing.
"""


def _tool_results(messages) -> str:
    """Every tool call and its result from a run, as text for the finishing step."""
    from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
    calls, parts = {}, []
    for m in messages:
        for p in m.parts:
            if isinstance(m, ModelResponse) and isinstance(p, ToolCallPart):
                calls[p.tool_call_id] = f"{p.tool_name}({p.args_as_json_str()})"
            elif isinstance(m, ModelRequest) and isinstance(p, ToolReturnPart):
                parts.append(f"## {calls.get(p.tool_call_id, p.tool_name)}\n{p.model_response_str()}")
    return "\n\n".join(parts)


def _retry_reasons(messages) -> list[str]:
    """Why the model's answers were sent back, for the log."""
    from pydantic_ai.messages import RetryPromptPart
    return [str(p.content)[:300].replace("\n", " ") for m in messages for p in m.parts if isinstance(p, RetryPromptPart)]


def run(agent: Agent[Lookup, Answer], ctx: Context, question: str, settings: dict | None = None):
    """The whole agent run, so the caller can keep its usage and messages for the history.

    A model that keeps searching runs into the request limit. Then a second agent, without tools, answers
    from every tool result the first one found, so the question still gets an answer or a refusal.
    """
    import sys

    from pydantic_ai import capture_run_messages
    from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
    from pydantic_ai.usage import UsageLimits
    lookup = Lookup(ctx)
    model_settings = {"max_tokens": 8192, "timeout": 180, **(settings or {})}
    with capture_run_messages() as messages:
        try:
            return agent.run_sync(question, deps=lookup, model_settings=model_settings,
                                  usage_limits=UsageLimits(request_limit=25, output_tokens_limit=40000))
        except (UsageLimitExceeded, UnexpectedModelBehavior) as e:
            print(f"  ({e}; answering from the rows found so far)", file=sys.stderr)
            for why in _retry_reasons(messages)[-3:]:
                print(f"  sent back: {why}", file=sys.stderr)
    found = _tool_results(messages)[-60000:]  # the latest results, well inside the context
    prompt = f"{FINISH}\nQuestion: {question}\n\n{found}"
    # The answer as a tool call first; a model that will not make one writes it as JSON text instead.
    for output in (Answer, PromptedOutput(Answer)):
        finisher = Agent(agent.model, deps_type=Lookup, output_type=output, retries=5, model_settings=agent.model_settings)
        finisher.output_validator(claims_cite_real_evidence)
        with capture_run_messages() as messages:
            try:
                return finisher.run_sync(prompt, deps=lookup, model_settings=model_settings,
                                         usage_limits=UsageLimits(request_limit=8, output_tokens_limit=16000))
            except (UsageLimitExceeded, UnexpectedModelBehavior) as e:
                print(f"  (the answer step failed: {e})", file=sys.stderr)
                for why in _retry_reasons(messages)[-3:]:
                    print(f"  sent back: {why}", file=sys.stderr)
                last = e
    raise last


def answer(agent: Agent[Lookup, Answer], ctx: Context, question: str) -> Answer:
    return run(agent, ctx, question).output


def citations(ctx: Context, ans: Answer) -> list[dict]:
    """Each claim's evidence entries in full: row, paper, page, bbox, quote or value."""
    lk = KdbTools(ctx.root, ctx=ctx)
    papers = {sha: arxiv for sha, arxiv in ctx.lake.con.execute("SELECT media, arxiv_id FROM papers").fetchall()}
    out = []
    for n, c in enumerate(ans.claims):
        ev = (lk.get_object(c.object) or {}).get("evidence") or []
        for i in c.evidence:
            if 0 <= i < len(ev):
                e = ev[i]
                out.append({"claim": n, "row": c.object, "index": i, "paper": papers.get(e.get("sha256")),
                            "sha256": e.get("sha256"), "page": e.get("page"), "bbox": e.get("bbox"),
                            "quote": e.get("quote"), "value": e.get("value")})
    return out


def render(ans: Answer, cites: list[dict]) -> str:
    if not ans.answerable:
        return "The kDB does not contain the answer." + (f" {ans.note}" if ans.note else "")
    lines = []
    for n, c in enumerate(ans.claims):
        lines.append(f"[{n + 1}] {c.text}")
        for x in (x for x in cites if x["claim"] == n):
            what = f'"{x["quote"]}"' if x.get("quote") else f'table value {x["value"]}'
            lines.append(f"      {x['paper'] or x['sha256'][:12]} p.{x['page']}: {what}")
    if ans.note:
        lines.append(f"Note: {ans.note}")
    return "\n".join(lines)


def to_json(ans: Answer) -> str:
    return json.dumps(ans.model_dump())
