# Rules for Claude Code in this repository

Read `docs/architecture.md` first. This is the Physical AI kDB course project.

- Claude Code helps write and debug the code in `kdbagent/` and `tests/`. It is a development
  tool only. The kDB must be built by our own Pydantic AI agent (`uv run kdb ...`).
- Never edit, create or delete files in `kdb/` or `lake/` by hand. Every change there must come
  from a logged action, or `okf-validate` fails with `action.unlogged`.
- Never modify `kdb/papers/*.pdf`. Never send paper text to any hosted model other than the one
  configured in `kdb.toml`.
- Never put an API key in a file. `kdb.toml` names the environment variable (`api_key_env`).
- Do not run long jobs (ingest of many papers, full rebuilds). Give the exact command and let the
  user run it and paste the output.
- No row may cite 2510.13626 (LIBERO-Plus) before Submission 2.
- Tests: `uv run pytest` (offline, scripted model).
