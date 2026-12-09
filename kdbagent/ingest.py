"""ingest <pdf>: read one paper and add what it says to the lake.

1. Register the PDF with RegisterMedia, so every row can cite it by its sha256.
2. Read it with reader.py, column by column, so side-by-side tables are not merged.
3. Send it to the ingest agent a few pages at a time. Each prompt carries the ontology labels, the
   entities the lake already has, and a short memo of the paper so far (the name of the paper's own
   method, which "Ours" means). Every prompt is measured with kdb_tools.guard before it is sent.
4. The agent returns typed facts. Its validators send back every quote that is not on its page,
   every table value that is not on its page, and every condition label that is not an ontology term.
5. rows.write_rows, plain code with no model, merges the facts into rows, highlights the evidence,
   registers the annotated copy and writes the rows with UpsertObjects.
6. okf-validate and okf-ground run on the rows just written.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pdfplumber
from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia
from kdb_tools.agent import Chunk, Quote, extraction_agent
from kdb_tools.locate import find_quote
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.exceptions import AgentRunError
from pydantic_ai.usage import UsageLimits

from . import reader
from .terms import Terms, norm

INGEST_LAST = "2510.13626"  # LIBERO-Plus: no row may cite it before Submission 2

# The arXiv version of each library paper, as the project page links it.
VERSIONS = {
    "2112.03227": "v4", "2212.06817": "v2", "2304.13705": "v1", "2308.12952": "v3", "2303.04137": "v5",
    "2306.03310": "v2", "2310.08864": "v9", "2307.15818": "v1", "2411.19650": "v1", "2403.12945": "v2",
    "2405.12213": "v2", "2406.09246": "v3", "2410.07864": "v2", "2412.14058": "v4", "2405.05941": "v1",
    "2409.12514": "v5", "2412.10345": "v3", "2410.24164": "v4", "2503.22020": "v1", "2503.19757": "v2",
    "2501.09747": "v1", "2503.14734": "v2", "2504.19854": "v1", "2502.19645": "v2", "2505.19789": "v4",
    "2509.09674": "v1", "2506.01844": "v1", "2501.15830": "v5", "2505.06111": "v3", "2504.16054": "v1",
    "2510.13626": "v3",
}


# --- what the agent returns ---

class ModelFact(Quote):
    name: str = Field(description="the model's name as the paper writes it; never 'Ours': use the method's name")
    aliases: list[str] = Field(default_factory=list, description="other names the paper uses for this model")
    description: str = Field(description="one sentence in your own words that the quote supports")
    is_vla: bool = Field(default=False, description="true if the paper presents it as a vision-language-action model")


class DatasetFact(Quote):
    name: str = Field(description="the dataset's name as the paper writes it")
    aliases: list[str] = Field(default_factory=list)
    description: str = Field(description="one sentence in your own words that the quote supports")
    collection: list[str] = Field(min_length=1, description="how the data was collected, at least one label from the 'collection' terms")
    embodiments: list[str] = Field(default_factory=list, description="robots, as labels from the 'embodiments' terms")
    tasks: list[str] = Field(default_factory=list, description="tasks, as labels from the 'tasks' terms")


class TrainedOnFact(Quote):
    model: str = Field(description="the model's name")
    dataset: str = Field(description="the dataset's name")
    role: str = Field(description="what the model used the dataset for, as a label from the 'roles' terms")


class ResultFact(BaseModel):
    model: str = Field(description="the model the number belongs to; resolve 'Ours' to the method's name")
    table: str = Field(description="the table's label, such as 'Table 1'")
    row: str = Field(description="the row label of the cell, as printed")
    column: str = Field(description="the column header of the cell, as printed")
    value: str = Field(description="the number exactly as printed in the cell, such as 94.5")
    page: int = Field(description="the page the table is on, counted from 1")
    metric: str = Field(description="what the number measures, such as 'success rate (%)'")
    task: str = Field(description="label from the 'tasks' terms")
    benchmark: str = Field(description="label from the 'benchmarks' terms, such as LIBERO, SIMPLER, CALVIN")
    suite: str | None = Field(default=None, description="label of the suite term, such as LIBERO-Long; omit if none")
    embodiment: str = Field(description="label from the 'embodiments' terms")
    perturbation: str | None = Field(default=None, description="label from the 'perturbations' terms, if any")
    trials: int | None = Field(default=None, description="number of trials behind the number, only if stated")
    trials_quote: Quote | None = Field(default=None, description="the sentence that states the number of trials")
    caption: Quote = Field(description="one sentence of the table's caption or of the text that says what the table "
                                       "measures and on which benchmark or robot, copied word for word")


class NewTerm(Quote):
    """A condition the term list lacks, defined by a sentence of the paper (the quote)."""
    kind: Literal["tasks", "benchmarks", "embodiments", "perturbations", "collection", "roles"]
    label: str = Field(description="the name, as the paper writes it")
    alt_labels: list[str] = Field(default_factory=list, description="other ways the paper writes it")
    broader: str | None = Field(default=None, description="label of the existing, more general term, if any")
    definition: str = Field(description="one sentence in your own words that the quote supports")


class ChunkFacts(BaseModel):
    paper_title: str | None = Field(default=None, description="the paper's full title, if it is on these pages")
    method_name: str | None = Field(default=None, description="the name of the model this paper presents, if seen")
    models: list[ModelFact] = Field(default_factory=list)
    datasets: list[DatasetFact] = Field(default_factory=list)
    trained_on: list[TrainedOnFact] = Field(default_factory=list)
    results: list[ResultFact] = Field(default_factory=list)
    new_terms: list[NewTerm] = Field(default_factory=list)


@dataclass
class Facts:
    """Everything the agent found in one paper."""
    paper_title: str | None = None
    method_name: str | None = None
    models: list[ModelFact] = field(default_factory=list)
    datasets: list[DatasetFact] = field(default_factory=list)
    trained_on: list[TrainedOnFact] = field(default_factory=list)
    results: list[ResultFact] = field(default_factory=list)
    new_terms: list[NewTerm] = field(default_factory=list)

    def add(self, c: ChunkFacts) -> None:
        self.paper_title = self.paper_title or c.paper_title
        self.method_name = self.method_name or c.method_name
        self.models += c.models
        self.datasets += c.datasets
        self.trained_on += c.trained_on
        self.results += c.results
        self.new_terms += c.new_terms

    def __len__(self) -> int:
        return len(self.models) + len(self.datasets) + len(self.trained_on) + len(self.results)


INSTRUCTIONS = """\
You read pages of a research paper about vision-language-action (VLA) robot models and return typed facts.
Precision matters more than recall: a wrong fact costs more than a missing one.

Rules:
- Every quote is ONE sentence copied word for word from the page you name, from one column only.
- models: each model the pages describe or evaluate, with a quote that says what it is. If the paper calls
  its own method "Ours", "Our model" or "Ours (best)", use the method's real name, and set method_name.
  Variants with their own name (such as "OpenVLA-OFT") are their own models.
- datasets: only collections of training data (robot trajectories, demonstrations, web data), with how they
  were collected (collection labels). A task ("put carrot in bowl"), an evaluation suite or a benchmark
  (LIBERO, SIMPLER, CALVIN) is NOT a dataset. A pretrained vision-language model (Prismatic, Llama 2) is not
  a dataset.
- trained_on: each sentence saying a model was trained, pretrained or fine-tuned on a dataset. The dataset
  must also be listed under datasets (once per paper is enough).
- results: only numbers in a results TABLE (never in a figure or plot) that measure task performance, such as
  a success rate, a score, or an average task length. Skip ranks, counts of rollouts or trials, latency,
  memory, parameter counts and hyperparameters. One entry per cell. Copy the value exactly as printed.
  Give its table, row label and column header as printed, and a caption sentence that says what the table
  measures. The benchmark, suite and robot must be the ones the caption or text states for that table:
  never guess them, and never pick the nearest listed term. A real-robot evaluation is not LIBERO or SIMPLER.
  Write the metric as the paper does, for example "success rate (%)".
- Give trials only when the paper states the number, with the sentence that states it as trials_quote.
- Conditions are general categories, not instances. task: the kind of skill (a specific task such as
  "Put Carrot on Plate" is pick-and-place; put the specific task name in the result's row or column label).
  embodiment: a physical robot (a language model such as Llama 2 is never an embodiment). perturbation: only a
  deliberate change to the test conditions in a robustness study (camera, lighting, layout, language...);
  model settings such as quantization are not perturbations. Never use "N/A" or "unknown" as a label.
- A dataset's collection says HOW its data was gathered (teleoperation, scripted policy, simulation, pooling
  existing datasets...), never a dataset's or paper's name. Skip datasets you only see cited in a reference.
- A benchmark's suite (LIBERO-Spatial, LIBERO-Long...) goes in suite, not task. "Average" is a column, not a term.
- If a condition (task, benchmark, suite, robot, perturbation), a dataset's collection or a role is not in the
  term list, use the paper's own name for it AND add it to new_terms once, with a sentence from the page that
  says what it is, and the label of the broader existing term if any (for example a real-robot evaluation
  suite such as "BridgeData V2 WidowX evaluation", or a robot such as "UR5").
- Text between "--- right column ---" and the next full-width line is the right column of the page.
  Tables that sit side by side are separate tables.
- Return empty lists when the pages hold nothing of a kind. Never invent a fact.
"""


@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str  # its key in kdb.media; every MediaRef that cites the paper names it

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem  # the library keeps each paper as papers/<arxiv-id>.pdf


@dataclass
class Ingested:
    paper: Paper
    facts: Facts
    rows: list[str]  # what write_rows wrote, each as <table>/<iri>
    checked: Checked = field(default_factory=Checked)
    dropped: list[str] = field(default_factory=list)  # what write_rows left out, and why


def make_agent(model, root: Path | None = None, settings: dict | None = None) -> Agent[Chunk, ChunkFacts]:
    agent = extraction_agent(model, ChunkFacts, INSTRUCTIONS, root=root, settings=settings, retries=4)
    terms = Terms.load(root) if root is not None else None

    @agent.output_validator
    def values_and_terms_are_real(ctx: RunContext[Chunk], out: ChunkFacts) -> ChunkFacts:
        problems = []
        with pdfplumber.open(ctx.deps.document) as doc:
            for r in out.results:
                if r.page not in ctx.deps.pages:
                    problems.append(f"result {r.model}/{r.column}: page {r.page} is not one of {ctx.deps.pages}")
                elif not find_quote(doc.pages[r.page - 1], r.value):
                    problems.append(f"result {r.model}/{r.column}: the value {r.value!r} is not on page {r.page}")
        if terms is not None and terms.terms:
            proposed = {norm(t.label) for t in out.new_terms} | {norm(a) for t in out.new_terms for a in t.alt_labels}

            def need(label, kinds, what):
                if label and not terms.resolve(label, *kinds) and norm(label) not in proposed:
                    problems.append(f"{what}: {label!r} is not a label of a {'/'.join(kinds)} term; use a listed "
                                    f"label, or add it to new_terms with a defining quote")
            with pdfplumber.open(ctx.deps.document) as doc:
                for r in out.results:
                    b = terms.resolve(r.benchmark, "benchmarks")
                    if not b or r.page not in ctx.deps.pages:
                        continue
                    t = next(t for t in terms.terms if t.iri == b)
                    pages = {r.page, r.caption.page} if r.caption else {r.page}
                    text = norm(" ".join(doc.pages[p - 1].extract_text() or "" for p in pages if 1 <= p <= len(doc.pages)))
                    if not any(norm(x) and norm(x) in text for x in [t.label, *t.alt, r.benchmark]):
                        problems.append(f"result {r.model}/{r.column}: the benchmark {r.benchmark!r} is not named on page "
                                        f"{sorted(pages)}; use the benchmark this table's caption or text names, or add "
                                        f"it to new_terms")
            for r in out.results:
                need(r.task, ["tasks"], "task")
                need(r.benchmark, ["benchmarks"], "benchmark")
                need(r.suite, ["benchmarks"], "suite")
                need(r.embodiment, ["embodiments"], "embodiment")
                need(r.perturbation, ["perturbations"], "perturbation")
            for d in out.datasets:
                if not d.collection:
                    problems.append(f"dataset {d.name}: give at least one collection label")
                for c in d.collection:
                    need(c, ["collection"], f"dataset {d.name} collection")
            for t in out.trained_on:
                need(t.role, ["roles"], f"trained_on {t.model}/{t.dataset} role")
        if problems:
            raise ModelRetry("Fix or drop these and return everything again:\n" + "\n".join(problems[:30]))
        return out

    return agent


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    """The PDF in kdb.media. Registering the same file again changes nothing."""
    pdf = Path(pdf).absolute()
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def known_entities(ctx: Context, limit: int = 200) -> list[str]:
    names = []
    for table in ("models", "datasets"):
        try:
            for title, aliases in ctx.lake.con.execute(f"SELECT title, aliases FROM {table}").fetchall():
                names.append(title + (f" ({', '.join(aliases)})" if aliases else ""))
        except Exception:  # the table is empty or not bound yet
            pass
    return names[:limit]


def build_prompt(root: Path | None, memo: Facts, entities: list[str], page_prompt: str) -> str:
    terms = Terms.load(root).menu() if root is not None else ""
    parts = [f"Ontology term labels you may use:\n{terms}" if terms else "",
             f"Entities already in the kDB (reuse these names): {'; '.join(entities)}" if entities else "",
             f"So far in this paper: method_name={memo.method_name!r}, models seen: "
             f"{', '.join(sorted({m.name for m in memo.models})) or 'none'}",
             page_prompt]
    return "\n\n".join(p for p in parts if p)


def ingest(ctx: Context, pdf: Path, agent: Agent[Chunk, ChunkFacts], context: int, pages_per_chunk: int = 2,
           origin: str | None = None, allow_last: bool = False, progress: bool = False,
           workers: int = 4, openrouter: bool = False, model_name: str = "") -> Ingested:
    from . import rows as R

    if Path(pdf).stem == INGEST_LAST and not allow_last:
        raise ValueError(f"{INGEST_LAST} is the paper to ingest last; pass --final for Submission 2")
    paper = register(ctx, pdf, origin)
    texts = reader.page_texts(paper.pdf)
    entities = known_entities(ctx)
    facts = Facts()
    groups: list[list[int]] = []
    for pages in reader.chunks(texts, pages_per_chunk):
        try:
            guard.check(build_prompt(ctx.root, facts, entities, reader.prompt_for(texts, pages)), int(context * 0.6))
            groups.append(pages)
        except guard.PromptTooLong:
            groups += [[p] for p in pages]  # one page at a time instead
    extra = {"extra_body": {"provider": {"sort": "throughput"}}} if openrouter else {}

    cache = ctx.root.parent / ".cache" / "chunks" / paper.arxiv_id

    async def one(group: list[int], gate: asyncio.Semaphore) -> ChunkFacts | None:
        prompt = build_prompt(ctx.root, facts, entities, reader.prompt_for(texts, group))
        guard.check(prompt, context)
        # The cache key leaves out the entity list, the memo and the term list, which change from run to run, so
        # that after new terms are seeded a re-run reuses every answer and only the row writing changes.
        key = hashlib.sha256("\x00".join([model_name, INSTRUCTIONS, json.dumps(ChunkFacts.model_json_schema()),
                                           reader.prompt_for(texts, group)]).encode()).hexdigest()[:20]
        hit = cache / f"p{group[0]}-{group[-1]}-{key}.json"
        if hit.exists():
            print(f"  pages {group[0]}-{group[-1]} of {len(texts)}: from cache", file=sys.stderr, flush=True)
            return ChunkFacts.model_validate_json(hit.read_text())
        split = False
        async with gate:
            try:
                run = await agent.run(prompt, deps=Chunk(paper.pdf, group),
                                      event_stream_handler=_progress if progress and workers == 1 else None,
                                      model_settings={"timeout": 180, "max_tokens": 8192, **extra},
                                      usage_limits=UsageLimits(request_limit=16, output_tokens_limit=24000))
            except AgentRunError as e:
                if len(group) > 1:  # try its pages one at a time, a smaller task for the model
                    print(f"  pages {group[0]}-{group[-1]}: retrying page by page ({e})", file=sys.stderr, flush=True)
                    split = True
                else:
                    print(f"  page {group[0]}: skipped: {e}", file=sys.stderr, flush=True)
                    return None
        if split:
            parts = [await one([p], gate) for p in group]
            merged = ChunkFacts()
            for part in parts:
                if part:
                    for name in ("models", "datasets", "trained_on", "results", "new_terms"):
                        getattr(merged, name).extend(getattr(part, name))
                    merged.paper_title = merged.paper_title or part.paper_title
                    merged.method_name = merged.method_name or part.method_name
            return merged
        u = run.usage() if callable(run.usage) else run.usage
        print(f"  pages {group[0]}-{group[-1]} of {len(texts)}: {u.requests} requests, "
              f"{u.input_tokens} in / {u.output_tokens} out tokens", file=sys.stderr, flush=True)
        cache.mkdir(parents=True, exist_ok=True)
        hit.write_text(run.output.model_dump_json())
        return run.output

    async def all_chunks() -> None:
        # The first chunk alone, so the others know the paper's own method name ("Ours"); then the rest in parallel,
        # all in one event loop (the HTTP client cannot be shared across threads).
        gate = asyncio.Semaphore(max(1, workers))
        first = await one(groups[0], gate) if groups else None
        if first:
            facts.add(first)
        for out in await asyncio.gather(*(one(g, gate) for g in groups[1:])):
            if out:
                facts.add(out)

    asyncio.run(all_chunks())
    print(f"  read all pages: {len(facts)} facts; writing rows...", file=sys.stderr, flush=True)
    written, dropped = R.write_rows(ctx, paper, facts)
    print(f"  {len(written)} rows written; checking them with okf-validate and okf-ground...", file=sys.stderr, flush=True)
    save_proposals(ctx, paper, facts)
    return Ingested(paper, facts, written, check(ctx, written), dropped)


def save_proposals(ctx: Context, paper: Paper, facts: Facts) -> Path | None:
    """The terms this paper needs and the ontology lacks, in proposals/<arxiv-id>.yaml next to kdb/.

    Nothing in kdb/ changes: scripts/make_spec.py turns the proposals into a seed spec, and okf-seed
    writes the Term pages through a logged action."""
    import yaml

    terms = Terms.load(ctx.root)
    kinds = {"collection": "collection", "roles": "roles"}
    # Only terms that a fact of this paper actually needs: a result's condition, a dataset's collection or a
    # training link's role. A proposal nothing uses would only add noise to the ontology.
    used = {norm(x) for r in facts.results for x in (r.task, r.benchmark, r.suite, r.embodiment, r.perturbation) if x}
    used |= {norm(c) for d in facts.datasets for c in d.collection} | {norm(t.role) for t in facts.trained_on}
    seen, out = set(), []
    for t in facts.new_terms:
        names = {norm(t.label), *map(norm, t.alt_labels)}
        if norm(t.label) in seen or terms.resolve(t.label, kinds.get(t.kind, t.kind)) or not names & used:
            continue
        seen.add(norm(t.label))
        out.append({"kind": t.kind, "label": t.label, "alt_labels": t.alt_labels, "broader": t.broader,
                    "definition": t.definition, "arxiv": paper.arxiv_id, "page": t.page, "quote": t.quote})
    path = ctx.root.parent / "proposals" / f"{paper.arxiv_id}.yaml"
    if not out:
        return None
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"  {len(out)} new terms proposed in {path.name}; run scripts/make_spec.py", file=sys.stderr)
    return path


async def _progress(ctx, events) -> None:
    """Print each model request and tool call as it happens, so a slow run is visibly alive."""
    async for event in events:
        kind = type(event).__name__
        if kind == "FunctionToolCallEvent":
            print(f"    tool {event.part.tool_name}", file=sys.stderr, flush=True)
        elif kind == "PartStartEvent" and getattr(event, "index", 1) == 0:
            print("    model answering...", file=sys.stderr, flush=True)


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()
