# Runbook: commands to run, in order

Run everything from the repository root. `scripts/run.sh` runs one step, saves its output to
`logs/<step>.log`, commits the kDB with the log, and pushes. The team id is `def-himani`.

## 0. One-time tools

- **uv**: `curl -LsSf https://astral.sh/uv/install.sh | sh`, then restart the terminal.
- **OpenRouter key**: make one at https://openrouter.ai/keys and set a credit limit on it. Put it in
  your shell profile, never in a repository file:
  `echo "export OPENROUTER_API_KEY='sk-or-...'" >> ~/.zshrc`, then open a new terminal.

## 1. Install and test

```bash
uv sync
bash scripts/run.sh test
```

## 2. Download the 31 papers

```bash
bash scripts/get_papers.sh
```

Expect `done: 31 PDFs (expect 31)`.

## 3. Make the lake and seed the ontology

```bash
bash scripts/run.sh setup
```

`bash scripts/run.sh reset` starts the kDB over from the papers. The model's answers stay cached
in `.cache/`, so a rebuild does not pay for them again.

## 4. Build the kDB (Submission 1)

```bash
bash scripts/run.sh ingest 2406.09246
bash scripts/run.sh all
bash scripts/run.sh terms
bash scripts/run.sh again
bash scripts/run.sh peek
```

`ingest` builds one paper. `all` builds every paper except 2510.13626. `terms` adds the new
ontology terms the agent proposed, and `again` re-ingests only the papers whose results were
waiting for them. `peek` summarizes the lake. `check` runs `okf-validate` and `okf-ground` alone.

## 5. Ask

```bash
bash scripts/run.sh ask "<question>" --show
bash scripts/run.sh ask "<question>" --save
bash scripts/run.sh history
```

## 6. Export

```bash
bash scripts/run.sh export "<shared Google Drive folder>"
```

## 7. Submission 2

```bash
bash scripts/run.sh final
bash scripts/run.sh diff <snapshot before> <snapshot after>
bash scripts/run.sh diffgit submission-1
bash scripts/run.sh export "<shared Google Drive folder>"
```

`final` prints the lake snapshots before and after the ingest of 2510.13626, for `diff` and the
findings report.
