# Runbook: commands to run, in order

Run everything from the repository root in a terminal (VS Code: `` Ctrl+` ``). After each step,
paste the last ~20 lines of output back to Claude so it can check them.

You work alone, so the team id is your own id: `def-himani`. It goes into every row IRI, so keep it.

## 0. One-time tools

- Git, VS Code (see README).
- **uv** (Python package manager): `curl -LsSf https://astral.sh/uv/install.sh | sh`
  (Windows PowerShell: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`). Restart the terminal.
  Check: `uv --version`.
- **OpenRouter** (our model server). Make a key at https://openrouter.ai/keys. If you ever add
  credit, set a credit limit on the key first. Put the key in your shell profile, never in a repo file:
  `echo 'export OPENROUTER_API_KEY=sk-or-...' >> ~/.zshrc` (or `~/.bashrc`), then open a new terminal.

## 1. Get the branch and install (2-5 min)

```bash
git fetch origin
git checkout setup-architecture-and-starter
uv sync
uv run pytest
```

Expect: `uv sync` downloads packages (kdb-tools and physical-ai-kdb from GitHub). The first test
run downloads the DuckLake extension. Expect all tests to pass, or one marked as not implemented.

## 2. Download the 31 papers (~3 min)

```bash
bash scripts/get_papers.sh
```

Expect: `done: 31 PDFs (expect 31)`.

## 3. Pick the model

```bash
bash scripts/list_free_models.sh
```

Paste the list to Claude. Claude picks one and sets `model` in `kdb.toml` (it reads `CHANGE-ME:free` until then).

## 4. Make the lake and seed the ontology (1-5 min)

```bash
uv run kdb lake init --team def-himani
uv run okf-seed kdb
uv run okf-validate kdb
uv run okf-ground kdb
```

Expect: `lake init` adds a `[lake]` table to `kdb.toml` and writes pages under `kdb/ontology/`.
`okf-validate` and `okf-ground` report no errors.

Then commit the seeded kDB and papers:

```bash
git add -A && git commit -m "Lake init and seed ontology" && git push
```

## 5. Later steps (Claude will give exact commands when the code is ready)

- Try one paper: `uv run kdb ingest kdb/papers/2406.09246.pdf` (about 20 min on a local model).
- Build all 30, one at a time, checking and committing after each.
- Never ingest `kdb/papers/2510.13626.pdf` before Submission 1.
- Export: `uv run kdb export "<your shared Drive folder>"`.
