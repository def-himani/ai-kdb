# Physical AI kDB

A knowledge database (kDB) of 30 papers on vision-language-action (VLA) models, built by our own
Pydantic AI agent. The agent reads each paper, extracts the models, datasets, training links and
benchmark results it reports, and writes them as rows that carry their evidence: the page, the
position on the page and the exact quote or table value. Every quote is highlighted in an annotated
copy of the PDF. A question asked with `kdb ask` is answered only from the kDB, with a citation for
every claim, and the program says so when the kDB does not contain the answer.

The kDB has two parts:

- **Types**, in `kdb/`: an OKF v0.2 bundle of markdown pages for the classes, properties and
  ontology terms (tasks, benchmarks and suites, robots, perturbations, dataset roles). It holds the
  papers and their annotated copies too.
- **Instances**, in a DuckLake lake: papers, models, datasets, `trained_on` links, results,
  contested results and saved analyses. The lake is submitted as an export (links below).

Every change to either part is a logged action, checked with `okf-validate` and `okf-ground`.

## How it works

1. **Ingest** (`kdb ingest kdb/papers/<arxiv-id>.pdf`): a column-aware reader turns each page into
   text and skips the bibliography. The agent reads two pages at a time and returns typed facts.
   Validators send back any quote or value that is not on its page, any condition that is not an
   ontology term, and any result whose benchmark the page does not name. Plain code then resolves
   names to one row per model or dataset (π0 = pi0 = pi-zero), writes the rows with their evidence,
   highlights the PDF, and records a contested row when two papers report different numbers under
   the same conditions.
2. **New terms**: conditions that the seed ontology lacks are proposed by the agent, filtered by
   `scripts/make_spec.py` into `ontology-specs/`, and written as Term pages by `okf-seed --spec`.
3. **Ask** (`kdb ask "<question>" [--show] [--save]`): an agent with read-only search tools over the
   lake answers with claims that each cite a row and its evidence. `--show` renders the highlighted
   region of each cited page. `--save` stores the answer as an `analyses` row.
4. **History** (`kdb history [--paper <arxiv-id>]`): every question, answer, citation, model, token
   count, kDB commit and lake snapshot, from `history.sqlite`.

The design is described in [docs/architecture.md](docs/architecture.md). The commands, in order, are
in [docs/runbook.md](docs/runbook.md).

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and an OpenRouter API key in the environment variable
named in `kdb.toml` (`OPENROUTER_API_KEY`). The key is never written to a file.

```bash
uv sync
bash scripts/get_papers.sh
uv run pytest
uv run kdb ask "Which models were evaluated on LIBERO-Long, and what success rates did they report?" --show
uv run kdb history
```

The model server is configured in `kdb.toml`. Any OpenAI-compatible server works.

## Repository layout

| Path | Contents |
|---|---|
| `kdbagent/` | the `kdb` program: reader, ingest agent, row writer, ask agent, history |
| `kdb/` | the OKF bundle: papers, annotated papers, ontology pages, action log |
| `proposals/`, `ontology-specs/` | new terms proposed by the agent, and our ontology extensions |
| `scripts/` | paper download, the step runner, the term spec builder, a lake summary |
| `logs/` | the output of each recorded run |
| `history.sqlite` | the question history |
| `tests/` | offline tests with a scripted model |

## Submission links

All links must open without requesting access.

- Shared Google Drive folder: https://drive.google.com/drive/folders/16bnj1qChPJf0whuIiyn9WZVOGOH__hem?usp=sharing
- Submission 1 export: `def-himani-201` in the shared folder (lake snapshot 201, git tag `submission-1`)
- Submission 2 export: `def-himani-208` in the shared folder (lake snapshot 208)
- Submission 2 findings report: [docs/findings-report.md](docs/findings-report.md)
- Demo video: `Demo.mov` in the shared folder
- Slides: https://docs.google.com/presentation/d/1YRr8UasN6bvu68Lk1-8psfEDDWIlkG-RRaYFkr1MFTc/edit?usp=sharing (PDF copy: `Cortex kDB.pdf` in the shared folder)
