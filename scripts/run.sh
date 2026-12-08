#!/usr/bin/env bash
# Runs one step, saves its output to logs/<step>.log, commits the kDB and the log, and pushes,
# so Claude can read the result from GitHub instead of you pasting it.
# Usage: bash scripts/run.sh setup | ingest <arxiv-id> | check | test
set -uo pipefail
step="${1:?usage: bash scripts/run.sh setup|ingest <arxiv-id>|all|terms|peek|reset|check|test}"
mkdir -p logs
log="logs/${step}${2:+-$2}.log"
run() { echo "\$ $*"; "$@" 2>&1; echo "[exit $?]"; }
{
  echo "# $(date)  branch $(git rev-parse --abbrev-ref HEAD)  commit $(git rev-parse --short HEAD)"
  case "$step" in
    test)   run uv run pytest -q ;;
    setup)  run uv run pytest -q
            grep -q '^\[lake\]' kdb.toml || run uv run kdb lake init --team def-himani
            run uv run okf-seed kdb
            run uv run okf-validate kdb
            run uv run okf-ground kdb ;;
    ingest) run uv run kdb ingest "kdb/papers/${2:?arxiv id}.pdf"
            run uv run okf-validate kdb
            run uv run okf-ground kdb ;;
    all)    # every library paper except the one to ingest last, committing the kDB after each
            for pdf in kdb/papers/*.pdf; do
              id="$(basename "$pdf" .pdf)"
              [ "$id" = "2510.13626" ] && continue
              run uv run kdb ingest "$pdf"
              for p in kdb kdb.toml proposals; do [ -e "$p" ] && git add -A "$p"; done
              git commit -qm "Ingest $id" || true
            done
            run uv run okf-validate kdb
            run uv run okf-ground kdb ;;
    terms)  run uv run python scripts/make_spec.py
            for f in ontology-specs/*.yaml; do [ -f "$f" ] && run uv run okf-seed kdb --spec "$f"; done
            run uv run okf-validate kdb
            run uv run okf-ground kdb ;;
    reset)  # start the kDB over from the papers: deletes the lake, every row, every highlight and page
            rm -rf lake proposals ontology-specs
            find kdb -mindepth 1 -maxdepth 1 ! -name papers -exec rm -rf {} +
            run uv run kdb lake init --team def-himani
            run uv run okf-seed kdb
            run uv run okf-validate kdb
            run uv run okf-ground kdb ;;
    peek)   run uv run python scripts/peek.py ;;
    check)  run uv run okf-validate kdb
            run uv run okf-ground kdb ;;
    *) echo "unknown step $step"; exit 2 ;;
  esac
} 2>&1 | tee "$log"
for p in kdb kdb.toml logs proposals ontology-specs; do [ -e "$p" ] && git add -A "$p"; done
git commit -qm "Run $step${2:+ $2}"; git pull -q --no-rebase --no-edit && git push -q && echo "pushed $log"
