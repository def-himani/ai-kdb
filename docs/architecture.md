# Architecture: Physical AI kDB

This document describes how our system meets the project requirements (Physical AI kDB, aegean.ai,
course repository [pantelis/physical-ai-kdb](https://github.com/pantelis/physical-ai-kdb)). It
covers the components, the data flow, the ingestion and chunking pipeline, storage, the ask
pipeline, and the development rules.

## 1. What we are building, in one paragraph

A Python command-line program, `kdb`, built on **Pydantic AI**, that reads 30 VLA papers one at a
time and compiles them into a **Knowledge DB (kDB)**. Types (classes, properties, ontology terms)
live as markdown pages in `kdb/` (an OKF v0.2 bundle in git). Instances (papers, models, datasets,
training links, results, contested claims, computations, analyses) live as rows in a **DuckLake**
lake on our machine. Every row carries evidence (sha256 of the PDF, page, bbox, exact quote or
table value) that the course tools `okf-validate` and `okf-ground` can check, and every quote is
highlighted in an annotated copy of the PDF. `ask` answers questions only from the lake, cites
every sentence, and refuses when the lake has no answer. A 31st paper (LIBERO-Plus, 2510.13626) is
ingested last as an incremental update.

## 2. Hard constraints that shape the design

| Constraint | Consequence for the design |
|---|---|
| The agent must be our own Pydantic AI program | No other agent, app or hosted agent service does the work. Only our agent writes rows and answers questions (section 9). |
| Model: local OpenAI-compatible server, or OpenRouter (`:free`, or paid with a credit limit) | All model settings live in `kdb.toml` (`base_url`, `model`, `context`, `api_key_env`). Graders swap this file to point at their server, so nothing model-specific may be hard-coded. |
| Servers silently truncate prompts longer than the context | Every prompt goes through `kdb_tools.guard.check` before sending, and we compare `usage.prompt_tokens` with our estimate after. Tool results are capped. |
| Every page change must be a logged action | We never edit files in `kdb/` by hand (not even `index.md`/`log.md`). Only actions (`SeedOntology`, `RegisterMedia`, `UpsertObjects`, ...) write. |
| Original PDFs unmodified | `kdb/papers/` is read-only; highlights go to `kdb/annotated/`. |
| Exact arXiv versions | `scripts/get_papers.sh` downloads the pinned versions. |
| No row cites 2510.13626 before Submission 2 | Ingest loop skips it until the final step. |

## 3. Components

```mermaid
graph TB
    cfg["kdb.toml<br/>model server + [lake]"]
    papers["kdb/papers/&lt;id&gt;.pdf<br/>31 originals, read-only"]
    reader["PDF reader (ours)<br/>pdfplumber words + bboxes<br/>column split, table cells"]
    chunker["Chunker (ours)<br/>2-3 pages, token budget"]
    ingestA["Ingest agent (Pydantic AI)<br/>typed Facts + Results<br/>output validator: find_quote/find_value"]
    merge["write_rows (ours, deterministic)<br/>entity resolution, IRIs, ontology terms,<br/>contested detection"]
    actions["kdb_tools.actions<br/>RegisterMedia / UpsertObjects"]
    annot["kdb_tools.annotate.highlight<br/>kdb/annotated/&lt;id&gt;.pdf"]
    kdb["kdb/ (OKF bundle, git)<br/>ontology pages, index.md, log.md"]
    lake["lake/ (DuckLake)<br/>tables, media, action log, snapshots"]
    askA["Ask agent (Pydantic AI)<br/>read-only search tools"]
    hist["history.sqlite<br/>Q, A, citations, tokens,<br/>git commit, lake snapshot"]
    checks["okf-validate / okf-ground / okf-diff"]
    llm["Model server<br/>Ollama / OpenRouter"]

    cfg --> ingestA & askA
    papers --> reader --> chunker --> ingestA
    ingestA <--> llm
    askA <--> llm
    ingestA --> merge --> actions
    merge --> annot --> actions
    actions --> kdb & lake
    lake --> askA --> hist
    kdb & lake --> checks --> merge
```

Course-provided (we install, do not modify): `kdb-tools` (actions, locate, annotate, guard,
agent toolset, checks), `physical-ai-kdb` (VLA rules + seed ontology), and the starter
(`kdbagent/`), copied into this repo.

Ours to write: the PDF reader/chunker improvements, the ingest instructions and output types,
`write_rows`, entity resolution, contested detection, the ask search tools, citation printing,
`--show`, `--save`, and `history`.

## 4. Repository layout

```text
ai-kdb/
  README.md              what the project is, how to run it, submission links
  pyproject.toml uv.lock from the starter (pins kdb-tools v0.5.1, physical-ai-kdb v0.3.1)
  kdb.toml               model server + [lake]; committed, no secrets
  kdb.toml.example       the starter's example configuration
  kdbagent/              our program (starter + our code)
    cli.py               kdb lake init | ingest | ask | export | history
    reader.py            column-aware page text, bibliography pages skipped
    ingest.py            ingest agent, output types, validators, chunk loop, cache
    rows.py              facts -> rows: entity resolution, evidence, highlights, contested
    terms.py             ontology term lookup (labels, alt labels, narrower terms)
    ask.py               ask agent + read-only search tools, citations
    history.py           SQLite history, --show crops, --save analyses rows
    lake.py              lake helpers from the starter
  tests/                 offline tests (scripted model)
  scripts/
    get_papers.sh        downloads the pinned arXiv versions
    run.sh               runs one step, logs it to logs/, commits and pushes
    make_spec.py         turns term proposals into ontology specs
    peek.py              row counts and a sample of the lake
  proposals/             new terms the agent proposed, per paper
  ontology-specs/        our ontology extensions, written by make_spec.py
  logs/                  output of each run.sh step
  docs/                  this file, runbook, findings report (Submission 2)
  kdb/                   the OKF bundle (written only by actions)
    papers/ annotated/ ontology/ index.md log.md
  lake/                  DuckLake catalog + data (gitignored; submitted via `kdb export`)
  history.sqlite         question history (committed so graders can see it)
```

## 5. Ingestion and chunking pipeline (`kdb ingest <pdf>`), as built

1. **Register** the PDF with `RegisterMedia` (idempotent).
2. **Read** each page with `kdbagent/reader.py`: words with positions, cut into full-width bands and
   two-column bands so side-by-side tables stay apart; wide gaps become ` | ` table-cell separators;
   **bibliography pages are skipped**.
3. **Chunk** 2 pages at a time (one page if a prompt is too large for 60% of `context`). Every prompt
   passes `kdb_tools.guard.check`. The first chunk runs alone (it names the paper's own method, which
   resolves "Ours"); the rest run 4 at a time. Each answer is capped (8,192 tokens, 24,000 per chunk,
   16 requests, 3-minute timeout); a failing chunk is retried page by page, then skipped with a note.
4. **Cache**: each chunk's answer is saved in `.cache/chunks/<arxiv>/`, keyed on the pages, the
   instructions, the output schema and the model. Re-runs reuse it for free.
5. **Extract** (`kdbagent/ingest.py`, Pydantic AI): typed `ModelFact`, `DatasetFact`, `TrainedOnFact`,
   `ResultFact` (with the table caption as a quote) and `NewTerm`. Validators send back: a quote not on
   its page, a table value not on its page, a label that is neither a term nor a proposed new term,
   and a result whose benchmark is not named on its page or caption.
6. **Write rows** (`kdbagent/rows.py`, plain code): entity resolution (one row per model/dataset;
   π0 = pi0 = pi-zero, size notes ignored, "X dataset" = "X", matched by name only so aliases never merge
   two models); IRIs derived from content; suites read from column labels (LIBERO-Long SR); trials only
   when stated; highlights in `kdb/annotated/<id>.pdf`, registered with `annotates`; `UpsertObjects`
   dry run then submit per class, falling back to row by row so one bad row is dropped with a reason;
   `contested` rows when another paper reports a different number under the same conditions. Existing rows
   are only patched when this paper adds an alias, so an incremental ingest touches only affected rows.
7. **Check** `okf-validate` + `okf-ground` on the rows written.
8. **New terms**: proposals go to `proposals/<arxiv>.yaml`; `scripts/make_spec.py` filters them
   (no models, datasets, training methods or model settings as terms; near-duplicates merged) into
   `ontology-specs/<team>-robotics.yaml` / `<team>-vla-datasets.yaml`, which extend the seed
   ontologies; `okf-seed kdb --spec` writes the Term pages through a logged action. A second ingest
   pass (from the cache) then writes the results that were waiting for those terms.

## 6. Storage

| Store | What | Where | Submitted how |
|---|---|---|---|
| OKF bundle | class/property/term pages, index, log | `kdb/` | git (this repo) |
| Papers + annotated copies | PDFs | `kdb/papers`, `kdb/annotated` | git |
| Lake | all rows, media bytes, action log, snapshots | `lake/` (local DuckLake; RustFS optional) | `uv run kdb export "<Drive folder>"` |
| History | questions, answers, citations, model, tokens, git commit, lake snapshot, full conversation | `history.sqlite` next to `kdb/` | git |

We use the **local lake** (no Docker). Decide before the first `lake init`.

## 7. Ask pipeline (`kdb ask "<q>" [--show] [--save]`, `kdb history [--paper id]`), as built

- Ask agent (`kdbagent/ask.py`) with read-only tools, every result capped with a "N more" note:
  `find_entities` (alias-aware), `search_results` (model, benchmark, suite, task, embodiment,
  perturbation, paper; terms include narrower terms), `trained_on` (role includes narrower roles),
  `contested`, `get_row` (evidence entries numbered, with paper, page, quote or value), `list_terms`,
  and a read-only `sql` (SELECT only, 50 rows).
- Output: claims, each naming a row and its evidence indexes, or `answerable: false` with a note (a
  refusal). The validator rejects claims whose row or evidence entry does not exist.
- Printed: each claim, then for each citation the paper, page and quote or table value. A refusal prints
  "The kDB does not contain the answer."
- `--show`: crops the cited box from the highlighted page to `show/cite-N-<paper>-p<page>.png`
  (inline in iTerm2/WezTerm).
- `--save`: an `analyses` row (question, answer, `drew_on`, copied evidence) via `UpsertObjects`;
  checked with `check_pages`; reverted with `RevertAction` if it fails, so nothing bad is saved.
- `history.sqlite` (next to `kdb/`, committed): question, answer, citations, model, tokens, git commit
  of the kDB, lake snapshot, full conversation.

## 8. Build and submission flow

1. Setup, download papers, `kdb lake init --team <id>`, `okf-seed kdb`, `okf-validate kdb`, `okf-ground kdb`.
2. Develop `write_rows` on 2-3 papers; check; iterate.
3. Ingest the 30 papers one at a time, check and commit after each (excluding 2510.13626).
4. Test the incremental update: hold one paper out, ingest it, `okf-diff --snapshots`.
5. Build ask, `--show`, `--save`, history. Compare against a PaperQA2 baseline on our own questions.
6. **Submission 1:** commit + `kdb export` to Drive, links in README.
7. `kdb ingest kdb/papers/2510.13626.pdf` once, `okf-diff`, findings report (max 2 pages).
8. **Submission 2:** commit + new export + report. Record the demo video, link it in README.

## 9. Development rules

- Only our Pydantic AI agent writes rows, pages, highlights and answers. Nothing in `kdb/` or
  `lake/` is edited by hand (hand edits fail `action.unlogged`).
- Paper text goes only to the model server configured in `kdb.toml`.
- No API key in any file: `kdb.toml` names the environment variable (`api_key_env`).
- `kdb/papers/*.pdf` are never modified.
- No row cites 2510.13626 (LIBERO-Plus) before Submission 2.
- Tests run offline with a scripted model: `uv run pytest`.

## 10. Known traps (from the reference agent) and our fix

| Trap | Fix |
|---|---|
| Prompt silently truncated | `guard.check` before send; compare `usage.prompt_tokens`; cap tool results |
| Side-by-side tables merged | column split before table extraction |
| "Ours" as a model name | paper memo holds the paper's method name; resolver maps "ours" to it |
| Model only in a results table | `write_rows` creates its `models` row |
| Same model under many names | alias normalization + one row per entity across papers/models/datasets |
| Same value appearing several times on a page | cite the exact cell bbox, not the first match |
