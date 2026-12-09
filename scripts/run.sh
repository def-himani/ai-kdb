#!/usr/bin/env bash
# Runs one step, saves its output to logs/<step>.log, commits the kDB and the log, and pushes,
# so every run is recorded in the repository.
# Usage: see the step list below, or docs/runbook.md.
set -uo pipefail
step="${1:?usage: bash scripts/run.sh setup|ingest <arxiv-id>|all|terms|again|peek|checkrows|paperrows <id>|reset|ask "<q>" [--show|--save]|history|final|diff <a> <b>|diffgit <old> [new]|export <folder>|check|test}"
mkdir -p logs
case "$step" in ingest) log="logs/ingest-$2.log" ;; *) log="logs/${step}.log" ;; esac
run() { echo "\$ $*"; "$@" 2>&1; echo "[exit $?]"; }
{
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
    final)  # Submission 2 only: the paper to ingest last, with the lake snapshots before and after for the report
            run uv run python -c "from kdb_tools.lake import Lake, load_config; l=Lake.open(load_config()); print('snapshot before:', l.snapshot()); l.close()"
            run uv run kdb ingest kdb/papers/2510.13626.pdf --final
            run uv run python -c "from kdb_tools.lake import Lake, load_config; l=Lake.open(load_config()); print('snapshot after:', l.snapshot()); l.close()"
            run uv run okf-validate kdb
            run uv run okf-ground kdb ;;
    diff)   run uv run okf-diff kdb --lake-config kdb.toml --snapshots "${2:?first snapshot}" "${3:?second snapshot}" ;;
    diffgit) run uv run okf-diff kdb --git "${2:?old commit or tag}" "${3:-HEAD}" ;;
    export) run uv run kdb export "${2:?the shared Google Drive folder}" ;;
    ask)    run uv run kdb ask "${2:?question}" ${3:-} ;;
    history) run uv run kdb history ;;
    all)    # every library paper except the one to ingest last, committing the kDB after each
            for pdf in kdb/papers/*.pdf; do
              id="$(basename "$pdf" .pdf)"
              [ "$id" = "2510.13626" ] && continue
              run uv run kdb ingest "$pdf"
              for p in kdb kdb.toml proposals; do git add -A -- "$p" 2>/dev/null; done
              git commit -qm "Ingest $id" || true
            done
            run uv run okf-validate kdb
            run uv run okf-ground kdb ;;
    again)  # after terms: only the papers that proposed terms have results waiting for them
            for f in proposals/*.yaml; do
              [ -f "$f" ] || continue
              id="$(basename "$f" .yaml)"
              run uv run kdb ingest "kdb/papers/$id.pdf"
              for p in kdb kdb.toml proposals; do git add -A -- "$p" 2>/dev/null; done
              git commit -qm "Ingest $id again" || true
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
    checkrows) run uv run python scripts/check_rows.py ;;
    paperrows) run uv run python scripts/paper_rows.py "${2:?arxiv id}" ;;
    check)  run uv run okf-validate kdb
            run uv run okf-ground kdb ;;
    *) echo "unknown step $step"; exit 2 ;;
  esac
} 2>&1 | tee "$log"
for p in kdb kdb.toml logs proposals ontology-specs history.sqlite; do git add -A -- "$p" 2>/dev/null; done  # also stages deletions
git commit -qm "Run $step${2:+ $2}"; git pull -q --no-rebase --no-edit && git push -q && echo "pushed $log"
