# Runbook: commands to run, in order

Run everything from the repository root in a terminal (VS Code: `` Ctrl+` ``). After each step,
paste the last ~20 lines of output back to Claude so it can check them.

Replace `<team>` with your team id, or your own id if you work alone (lowercase, digits, hyphens,
for example `team-7` or `hmishra`). It goes into every row IRI, so pick it once and keep it.

## 0. One-time tools

- Git, VS Code (see README).
- **uv** (Python package manager): `curl -LsSf https://astral.sh/uv/install.sh | sh`
  (Windows PowerShell: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`). Restart the terminal.
  Check: `uv --version`.
- A model server, one of:
  - **Ollama** (local GPU, 16-24 GB VRAM): install from https://ollama.com, then
    `ollama pull gemma4:12b-it-qat` (16 GB) or `ollama pull gemma4:31b-it-qat` (24 GB).
    Set its context to 32K: `OLLAMA_CONTEXT_LENGTH=32768 ollama serve`.
  - **OpenRouter** (no GPU): make a key at https://openrouter.ai, set a credit limit on it, then
    `export OPENROUTER_API_KEY=...` in your shell profile (never in a file in this repo).

## 1. Get the branch and install (2-5 min)

```bash
git fetch origin
git checkout claude/project-thread-4gz5y3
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

## 3. Point kdb.toml at your model

Edit the top of `kdb.toml`: keep the Ollama lines, or comment them and uncomment the OpenRouter
lines with a model id. Tell Claude which one you chose.

## 4. Make the lake and seed the ontology (1-5 min)

```bash
uv run kdb lake init --team <team>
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
