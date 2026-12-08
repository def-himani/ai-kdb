# Architecture: Physical AI kDB

This document describes how our system meets the project requirements (Physical AI kDB, aegean.ai,
course repository [pantelis/physical-ai-kdb](https://github.com/pantelis/physical-ai-kdb)). It
covers the components, the data flow, the ingestion and chunking pipeline, storage, the ask
pipeline, and where Claude Code fits.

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
| The agent must be our own Pydantic AI program | No LangChain agents, OpenWiki, NotebookLM, ChatGPT/Claude apps doing the work. Claude Code may help **write our code**, never write rows or answer questions (section 9). |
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
  README.md              setup + links (Drive export folders, demo video)
  CLAUDE.md              rules for Claude Code when it helps develop this repo
  pyproject.toml uv.lock from the starter (pins kdb-tools v0.5.1, physical-ai-kdb v0.3.1)
  kdb.toml               model server + [lake]; committed, no secrets
  kdbagent/              our program (starter + our code)
    cli.py               kdb lake init | ingest | ask | export | history
    ingest.py            ingest agent, chunk loop, write_rows
    reader.py            (new) column-aware page text + table cells with bboxes
    resolve.py           (new) entity resolution, aliases, IRIs, ontology term lookup
    rows.py              (new) facts -> rows, evidence, highlights, contested
    ask.py               ask agent + search tools
    history.py           (new) SQLite history, --save as an analyses row
    show.py              (new) crop + render highlighted region to PNG
  tests/                 offline tests (scripted model)
  scripts/get_papers.sh  downloads the pinned arXiv versions
  docs/                  this file, findings report (Submission 2)
  kdb/                   the OKF bundle (written only by actions)
    papers/ annotated/ ontology/ index.md log.md
  lake/                  DuckLake catalog + data (gitignored; submitted via `kdb export`)
  history.sqlite         question history (committed so graders can see it)
```

## 5. Ingestion and chunking pipeline (`kdb ingest <pdf>`)

One paper per call. Runs on our machine; on a local 12-31B model expect ~20 min per paper.

1. **Register.** `RegisterMedia` the original PDF (idempotent; gives the paper's sha256).
2. **Read the PDF (ours, `reader.py`).** pdfplumber gives every word with its bbox.
   - **Column split:** find the vertical gutter of two-column pages from the x-histogram of words
     and read each column separately. This fixes the known trap of two side-by-side tables whose
     rows share a printed line.
   - **Tables:** extract cells per column region, keeping each cell's bbox, row label and
     column header. Emit tables as compact rows: `T1 | row="OpenVLA-OFT (ours)" | col="LIBERO-Long" | 94.5 @ p6 [bbox]`.
   - Note captions and footnotes such as "averaged over 500 trials", needed for `trials`.
3. **Chunk.** 2-3 pages per chunk (starter default 3), sized so that
   `instructions + ontology hints + known entities + chunk text` fits in about 60% of `context`,
   checked with `guard.check`. Large tables become their own chunk.
4. **Carry state between chunks (paper memo).** A small structured memo, not raw text:
   the paper's own method name (to resolve "Ours"/"Our best model"), entities seen so far with
   aliases, benchmark/suite context, trial counts found. It is passed to each next chunk. This is
   also the stretch write-up "reading a paper longer than the context window".
5. **Extract (ingest agent).** Pydantic AI agent with typed output: `ModelFact`, `DatasetFact`,
   `TrainedOnFact`, `ResultFact` (model, task/benchmark/suite/embodiment/perturbation labels,
   value, metric, trials, table cell ref). Each fact has a verbatim quote or table value.
   Tools: `find_quote`, `find_value`, `find_cell`, `check_pages` from `kdb_tools.agent.toolset`,
   plus `lookup_term(label)` (ontology alt_labels) and `known_entities()`.
   **Output validator:** looks up every quote/value with `kdb_tools.locate.find_quote` on the named
   page; misses go back to the model with the reason; after 2-3 retries we drop what is still wrong.
6. **Merge into rows (ours, deterministic, no model).** `write_rows`:
   - Entity resolution: normalize names (π0 / pi-zero / pi_0), match against existing
     `models`/`datasets` titles and aliases; one entity = one row, new names go into `aliases`
     (full list, since list columns are replaced).
   - IRIs derived from content: `papers/<arxiv>`, `models/<slug>`, `datasets/<slug>`,
     `trained-on/<model>/<dataset>`, `results/<arxiv>/table-<n>/<row>/<col>`. Re-ingesting
     finds the same rows.
   - Conditions mapped to Term IRIs from the seed ontology (robotics, datasets, vla-datasets);
     a missing term goes into our own ontology spec (`team-x-robotics`, extends robotics) run via
     `okf-seed kdb --spec`.
   - Every model seen only in a results table still gets a `models` row.
   - `trials` only when the paper states it; else `trials_reported: false`.
   - **Contested detection:** for each new result, query existing results with the same
     model + task + benchmark + suite + embodiment + perturbation + metric. A different value from
     another paper means a `contested` row (`claim` = older `<row>#evidence/<i>`,
     `disputed_by` = new). Never overwrite.
   - Highlight every quote/value with `kdb_tools.annotate.highlight` into
     `kdb/annotated/<id>.pdf`, then `RegisterMedia` the annotated copy with `annotates=<sha256>`.
   - `UpsertObjects().dry_run(...)` then `.submit(...)`, per class (papers, models, datasets,
     trained_on, results, contested). Only rows this paper affects are sent (patches).
7. **Check.** `check_pages` (okf-validate + okf-ground) on the rows just written; feed findings
   back for a fix pass. Then commit `kdb/` to git.

## 6. Storage

| Store | What | Where | Submitted how |
|---|---|---|---|
| OKF bundle | class/property/term pages, index, log | `kdb/` | git (this repo) |
| Papers + annotated copies | PDFs | `kdb/papers`, `kdb/annotated` | git |
| Lake | all rows, media bytes, action log, snapshots | `lake/` (local DuckLake; RustFS optional) | `uv run kdb export "<Drive folder>"` |
| History | questions, answers, citations, model, tokens, git commit, lake snapshot, full conversation | `history.sqlite` next to `kdb/` | git |

We use the **local lake** (no Docker). Decide before the first `lake init`.

## 7. Ask pipeline (`kdb ask "<q>" [--show] [--save]`, `kdb history [--paper id]`)

- Ask agent (Pydantic AI) has **read-only** tools, each capped (about 30 rows, with a "N more"
  note) to protect the context:
  `search_results(term, benchmark, suite, model)` with narrower ontology terms included,
  `find_entity(name)` alias-aware, `trained_on(model|dataset)`, `get_object(iri, with_evidence)`,
  `list_contested(iri)`, and a read-only `sql(query)` over the tables.
- Output type: list of claims, each `{sentence, row_iri, evidence_indexes}`; or
  `{refusal: "the kDB does not contain ..."}`. The validator rejects claims whose row or evidence
  index does not exist.
- Results are only compared within the same conditions (never clean vs perturbed).
- Printing: for every citation, the paper, page and quote/value. `--show` crops the bbox region of
  the annotated page to a PNG (inline image in capable terminals).
- `--save`: writes an `analyses` row (question, answer, `drew_on`, copied evidence) via
  `UpsertObjects`, only if `check_pages` passes.
- Every ask writes to `history.sqlite` with the git commit of `kdb/` and the lake snapshot.

## 8. Build and submission flow

1. Setup, download papers, `kdb lake init --team <id>`, `okf-seed kdb`, `okf-validate kdb`, `okf-ground kdb`.
2. Develop `write_rows` on 2-3 papers; check; iterate.
3. Ingest the 30 papers one at a time, check and commit after each (excluding 2510.13626).
4. Test the incremental update: hold one paper out, ingest it, `okf-diff --snapshots`.
5. Build ask, `--show`, `--save`, history. Compare against a PaperQA2 baseline on our own questions.
6. **Submission 1:** commit + `kdb export` to Drive, links in README.
7. `kdb ingest kdb/papers/2510.13626.pdf` once, `okf-diff`, findings report (max 2 pages).
8. **Submission 2:** commit + new export + report. Record the demo video, link it in README.

## 9. How Claude Code fits

Claude Code is a **development tool**, the same as an IDE: it helps write and debug the Python
code of `kdbagent/`, write tests, read check output and explain errors. It is not part of the
running system:

- It must not write rows, pages, highlights or answers, and must not edit anything in `kdb/` or
  `lake/` (that is the Pydantic AI agent's job, and hand edits fail `action.unlogged`).
- It must not read papers for the kDB or send paper text to Anthropic's API; only our agent,
  through the configured model server, reads papers.
- Long jobs (uv sync, ingest, full checks) are run by us in our own terminal; Claude Code reads the
  pasted output and fixes the code.

`CLAUDE.md` in the repo root states these rules so every Claude Code session follows them.

## 10. Known traps (from the reference agent) and our fix

| Trap | Fix |
|---|---|
| Prompt silently truncated | `guard.check` before send; compare `usage.prompt_tokens`; cap tool results |
| Side-by-side tables merged | column split before table extraction |
| "Ours" as a model name | paper memo holds the paper's method name; resolver maps "ours" to it |
| Model only in a results table | `write_rows` creates its `models` row |
| Same model under many names | alias normalization + one row per entity across papers/models/datasets |
| Same value appearing several times on a page | cite the exact cell bbox, not the first match |
