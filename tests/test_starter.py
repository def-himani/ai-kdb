"""The starter's plumbing works offline.

A scripted model stands in for the server, and the lake is a local DuckLake catalog with a data
folder, no RustFS. The long test walks the whole flow a student follows: lake init, the term seed,
ingest with a write_rows of the student's kind, the checks, export and restore.
"""

import dataclasses
import shutil
from pathlib import Path

import pytest
from fpdf import FPDF
from pydantic_ai.messages import ModelResponse, RetryPromptPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kdb_tools import config, guard
from kdb_tools import ground as G
from kdb_tools import media as M
from kdb_tools import validate as V
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.annotate import highlight
from kdb_tools.export import restore
from kdb_tools.lake import COMPOSE, Lake, load_config, store_for
from kdb_tools.report import Report
from kdb_tools.seed import seed_action
from kdb_tools.tools import KdbTools
from kdb_tools.agent import Chunk
from kdbagent import ask, cli, ingest
from kdbagent import lake as KL

STARTER = Path(__file__).resolve().parents[1]
QUOTE = "OpenVLA is trained on 970k robot episodes."
RESULT_QUOTE = "OpenVLA reaches 53.7 percent success on LIBERO-Long."
TERM_QUOTES = {  # (kind, slug, label): a sentence of the paper that defines the term
    ("tasks", "pick-and-place", "Pick and place"): "The robot picks up an object and places it in a basket.",
    ("benchmarks", "libero", "LIBERO"): "LIBERO is a benchmark for lifelong robot learning.",
    ("benchmarks", "libero-long", "LIBERO-Long"): "LIBERO-Long holds the long-horizon tasks of LIBERO.",
    ("embodiments", "franka-panda", "Franka Panda"): "All experiments use a Franka Panda arm.",
}
ROBOTICS = "https://kdb.aegean.ai/robotics/"
RESULT = "https://kdb.aegean.ai/vla/classes/result"
MODEL = "https://kdb.aegean.ai/vla/classes/model"
TEAM = "team-7"


def scripted(*outputs):
    """A model that returns each output in turn as its final answer, and records the retry prompts it saw."""
    seen = []

    def respond(messages, info: AgentInfo) -> ModelResponse:
        seen.extend(p.content for m in messages for p in m.parts if isinstance(p, RetryPromptPart))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, outputs[min(respond.calls, len(outputs) - 1)])])

    respond.calls = 0

    def counted(messages, info):
        out = respond(messages, info)
        respond.calls += 1
        return out

    return FunctionModel(counted), seen


@pytest.fixture
def paper(tmp_path):
    """kdb/papers/2406.09246.pdf: one page with the evidence sentences and the term definitions."""
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for n, line in enumerate([QUOTE, RESULT_QUOTE, *TERM_QUOTES.values()]):
        pdf.text(72, 100 + 20 * n, line)
    path = tmp_path / "project" / "kdb" / "papers" / "2406.09246.pdf"
    path.parent.mkdir(parents=True)
    pdf.output(str(path))
    return path


@pytest.fixture
def project(paper):
    """A student's project folder: kdb.toml copied from the example, and the kDB with one paper."""
    root = paper.parents[2]
    shutil.copyfile(STARTER / "kdb.toml.example", root / "kdb.toml")
    return root


def kdb(project, *args):
    return cli.main(["--config", str(project / "kdb.toml"), "--kdb", str(project / "kdb"), *args])


@pytest.fixture
def initialized(project, tmp_path, monkeypatch):
    """lake init, run from another folder, as a student might."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert kdb(project, "lake", "init", "--team", TEAM) == 0
    return project


@pytest.fixture
def ctx(initialized):
    c = KL.open_context(initialized / "kdb.toml", initialized / "kdb", model="scripted")
    yield c
    c.lake.close()


def action_count(project):
    c = KL.open_context(project / "kdb.toml", project / "kdb")
    try:
        return c.lake.con.execute("SELECT count(*) FROM kdb.action_log").fetchone()[0]
    finally:
        c.lake.close()


# --- the model server ---

def test_config_names_any_openai_compatible_server(tmp_path):
    (tmp_path / "kdb.toml").write_text('base_url = "http://localhost:8000/v1"\nmodel = "qwen3-32b"\ncontext = 32768\n')
    cfg = config.load(tmp_path / "kdb.toml")
    assert cfg.base_url == "http://localhost:8000/v1" and cfg.model == "qwen3-32b" and cfg.context == 32768
    assert config.model_from(cfg).model_name == "qwen3-32b"


def test_the_guard_refuses_a_prompt_the_server_would_cut():
    guard.check("short", context=32768)
    with pytest.raises(guard.PromptTooLong):
        guard.check("word " * 100_000, context=32768)


def test_openrouter_takes_its_key_from_the_environment(tmp_path, monkeypatch):
    (tmp_path / "kdb.toml").write_text('base_url = "https://openrouter.ai/api/v1"\nmodel = "qwen/qwen3-32b:free"\n'
                                       'api_key_env = "OPENROUTER_API_KEY"\n')
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    cfg = config.load(tmp_path / "kdb.toml")
    assert cfg.api_key == "sk-or-test" and config.model_from(cfg).model_name == "qwen/qwen3-32b:free"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(config.ConfigError, match="OPENROUTER_API_KEY"):
        config.load(tmp_path / "kdb.toml")


def test_a_key_written_into_the_config_file_is_refused(tmp_path):
    (tmp_path / "kdb.toml").write_text('base_url = "https://openrouter.ai/api/v1"\nmodel = "x"\napi_key = "sk-or-secret"\n')
    with pytest.raises(config.ConfigError, match="api_key_env"):
        config.load(tmp_path / "kdb.toml")


def test_reasoning_effort_reaches_both_agents(tmp_path):
    (tmp_path / "kdb.toml").write_text('base_url = "http://localhost:11434/v1"\nmodel = "gemma4:31b-it-qat"\nreasoning_effort = "none"\n')
    cfg = config.load(tmp_path / "kdb.toml")
    assert config.settings_from(cfg) == {"openai_reasoning_effort": "none"}
    model = scripted({"facts": []})[0]
    assert ingest.make_agent(model, settings=config.settings_from(cfg)).model_settings == {"openai_reasoning_effort": "none"}
    assert ask.make_agent(model, settings=config.settings_from(cfg)).model_settings == {"openai_reasoning_effort": "none"}


def test_without_reasoning_effort_nothing_is_sent(tmp_path):
    (tmp_path / "kdb.toml").write_text('base_url = "http://localhost:11434/v1"\nmodel = "m"\n')
    assert config.settings_from(config.load(tmp_path / "kdb.toml")) == {}


# --- lake init ---

def test_lake_init_leaves_a_lake_you_can_use_at_once(initialized):
    assert config.load(initialized / "kdb.toml").model  # the model settings are still there
    cfg = load_config(initialized / "kdb.toml")
    assert cfg.team == TEAM and cfg.iri_base == f"https://data.aegean.ai/vla/{TEAM}/"
    assert not cfg.data_path.startswith("s3://") and cfg.catalog == initialized / "lake" / "catalog.ducklake"
    assert 'catalog = "lake/catalog.ducklake"' in (initialized / "kdb.toml").read_text()  # relative: the folder can move
    assert (initialized / "compose.yml").read_text() == COMPOSE.read_text()
    lake = Lake.open(cfg)
    try:
        tables = {t for (t,) in lake.con.execute("SELECT table_name FROM information_schema.tables "
                                                 "WHERE table_catalog = 'lake' AND table_schema = 'main'").fetchall()}
        report = V.validate(initialized / "kdb", lake=lake)
    finally:
        lake.close()
    assert {"papers", "models", "datasets", "trained_on", "results", "contested", "computations", "analyses"} <= tables
    assert report.findings == []


def test_lake_init_is_safe_to_run_again(initialized):
    log = (initialized / "kdb" / "log.md").read_text()
    before = action_count(initialized)
    assert kdb(initialized, "lake", "init", "--team", TEAM) == 0
    assert action_count(initialized) == before and (initialized / "kdb" / "log.md").read_text() == log


def test_lake_init_seeds_the_vla_classes_active_and_only_a_person_changes_them(initialized):
    """lake init runs as you, so it may create active classes and bind them. After that an agent may
    write rows but not change a class: adding a column to a table is for a person."""
    import physical_ai_kdb
    from kdb_tools.actions import Failed
    from kdb_tools.tools import NEEDS_A_PERSON

    person = KL.open_context(initialized / "kdb.toml", initialized / "kdb")
    try:
        mine = KdbTools(person.root, [], person)
        assert {c["iri"]: c["status"] for c in mine.list_classes()
                if c["iri"] in physical_ai_kdb.bindings()} == dict.fromkeys(physical_ai_kdb.bindings(), "active")
        binding = physical_ai_kdb.bindings()[MODEL]
        wider = dict(binding, columns=dict(binding["columns"], notes="https://kdb.aegean.ai/core/properties/description"))
        agent = KdbTools(person.root, [], dataclasses.replace(person, model="scripted"))
        with pytest.raises(Failed) as e:
            agent.submit("BindTable", {"class_iri": MODEL, "binding": wider})
        assert e.value.messages == [NEEDS_A_PERSON]
        assert mine.submit("BindTable", {"class_iri": MODEL, "binding": wider})["action_id"]
        assert "notes" in mine.get_class(MODEL)["binding"]["columns"]
    finally:
        person.lake.close()


def test_rerunning_lake_init_keeps_a_binding_a_person_extended(initialized):
    import physical_ai_kdb

    person = KL.open_context(initialized / "kdb.toml", initialized / "kdb")
    try:
        binding = physical_ai_kdb.bindings()[MODEL]
        wider = dict(binding, columns=dict(binding["columns"], notes="https://kdb.aegean.ai/core/properties/description"))
        KdbTools(person.root, [], person).submit("BindTable", {"class_iri": MODEL, "binding": wider})
    finally:
        person.lake.close()
    before = action_count(initialized)
    assert kdb(initialized, "lake", "init", "--team", TEAM) == 0
    assert action_count(initialized) == before
    person = KL.open_context(initialized / "kdb.toml", initialized / "kdb")
    try:
        assert "notes" in KdbTools(person.root, [], person).get_class(MODEL)["binding"]["columns"]
    finally:
        person.lake.close()


def test_lake_init_refuses_another_team_for_the_same_lake(initialized, capsys):
    assert kdb(initialized, "lake", "init", "--team", "team-8") == 1
    assert TEAM in capsys.readouterr().err


def test_lake_init_refuses_a_team_that_cannot_be_part_of_an_iri(project, capsys):
    assert kdb(project, "lake", "init", "--team", "Team 7") == 1
    assert "team" in capsys.readouterr().err


def test_the_example_config_holds_no_secret_and_nothing_reads_cloud_keys():
    live = [ln.split("#", 1)[0].strip() for ln in (STARTER / "kdb.toml.example").read_text().splitlines()]
    assert not any(ln.startswith(("key =", "secret =", "api_key =")) for ln in live)
    code = "".join(p.read_text() for p in (STARTER / "kdbagent").glob("*.py"))
    assert not any(word in code for word in ("R2_", "AWS_", "CLOUDFLARE"))


def test_commands_need_a_lake_first(project, capsys):
    assert kdb(project, "export", str(project / "out")) == 1
    assert "kdb lake init" in capsys.readouterr().err


# --- ingest ---

MODEL_FACT = {"name": "OpenVLA", "aliases": [], "description": "OpenVLA was trained on 970k episodes.",
              "quote": QUOTE, "page": 1, "is_vla": True}
RESULT_FACT = {"model": "Ours", "table": "Table 1", "row": "OpenVLA", "column": "LIBERO-Long", "value": "53.7",
               "page": 1, "metric": "success rate (%)", "task": "pick-place", "benchmark": "LIBERO",
               "suite": "LIBERO-Long", "embodiment": "Franka Panda",
               "caption": {"quote": RESULT_QUOTE, "page": 1}}
CHUNK = {"paper_title": "OpenVLA: An Open-Source Vision-Language-Action Model", "method_name": "OpenVLA",
         "models": [MODEL_FACT], "results": [RESULT_FACT]}


def test_the_ingest_agent_sends_back_a_quote_that_is_not_on_the_page(paper):
    bad = dict(MODEL_FACT, quote="OpenVLA is trained on one million episodes.")
    model, seen = scripted({"models": [MODEL_FACT, bad]}, {"models": [MODEL_FACT]})
    out = ingest.make_agent(model).run_sync("PAPER text", deps=Chunk(paper, [1])).output
    assert [m.quote for m in out.models] == [QUOTE]
    assert any("one million" in str(s) for s in seen)


def test_the_ingest_agent_sends_back_a_value_or_term_that_is_not_real(ctx, paper):
    seed_robotics_terms(ctx)
    model, seen = scripted({"results": [dict(RESULT_FACT, value="99.9")]},
                           {"results": [dict(RESULT_FACT, benchmark="Atari")]}, {"results": [RESULT_FACT]})
    out = ingest.make_agent(model, root=ctx.root).run_sync("PAPER", deps=Chunk(paper, [1])).output
    assert [r.value for r in out.results] == ["53.7"]
    assert any("99.9" in str(s) for s in seen) and any("Atari" in str(s) for s in seen)


def test_the_ingest_agent_can_look_quotes_up_itself(paper):
    agent = ingest.make_agent(scripted({})[0], root=paper.parents[1])
    names = {name for ts in agent.toolsets for name in getattr(ts, "tools", {})}
    assert {"find_quote", "find_value", "find_cell", "check_pages"} <= names


def seed_robotics_terms(ctx):
    """What okf-seed does with the papers of the library, here for four terms of this test's paper."""
    spec = {"domain": "robotics", "base_iri": ROBOTICS, "title": "Robotics", "description": "Test terms.",
            "papers": {"kim": "2406.09246"},
            "terms": [{"slug": slug, "kind": kind, "pref_label": label,
                       **({"alt_labels": ["pick-place"]} if slug == "pick-and-place" else {}),
                       "scope": [{"text": f"{label} is a term.", "quote": {"paper": "kim", "page": 1, "text": quote}}]}
                      for (kind, slug, label), quote in TERM_QUOTES.items()]}
    report = Report("test", extra={"written": [], "terms": 0, "types": 0})
    seed_action(ctx, "robotics", spec, report)
    assert report.findings == []


def test_ingest_writes_grounded_rows_then_the_checks_then_export_and_restore(ctx, paper, initialized, tmp_path):
    seed_robotics_terms(ctx)
    done = ingest.ingest(ctx, paper, ingest.make_agent(scripted(CHUNK)[0], root=ctx.root), context=32768)
    base = ctx.iri_base
    assert done.dropped == []
    assert sorted(done.rows) == sorted([f"papers/{base}papers/2406.09246", f"models/{base}models/openvla",
                                        f"results/{base}results/2406.09246/table-1/openvla/libero-long"])
    assert done.checked.errors == [], done.checked.errors
    row = ctx.lake.con.execute("SELECT model, value, trials_reported FROM results").fetchone()
    assert row == (base + "models/openvla", 53.7, False)  # "Ours" resolved to the paper's method

    again = ingest.ingest(ctx, paper, ingest.make_agent(scripted(CHUNK)[0], root=ctx.root), context=32768)
    assert ctx.lake.con.execute("SELECT count(*) FROM models").fetchone()[0] == 1  # no duplicate on re-ingest
    assert again.checked.errors == []

    root = initialized / "kdb"
    assert V.validate(root, lake=ctx.lake).findings == []
    grounded = G.ground(root, lake=ctx.lake, store=ctx.store)
    assert grounded.findings == []
    ctx.lake.close()
    assert V.main([str(root)]) == 0
    assert G.main([str(root)]) == 0

    out = tmp_path / "drive"
    assert kdb(initialized, "export", str(out)) == 0
    [export] = list(out.iterdir())
    cfg = restore(export, tmp_path / "restored")
    lake = Lake.open(cfg)
    try:
        assert lake.con.execute("SELECT value FROM results").fetchall() == [(53.7,)]
    finally:
        lake.close()
    ctx.lake = Lake.open(load_config(initialized / "kdb.toml"))  # for the fixture to close


def test_the_paper_to_ingest_last_is_refused_without_final(ctx, tmp_path):
    last = tmp_path / "2510.13626.pdf"
    last.write_bytes(b"%PDF-1.4")
    with pytest.raises(ValueError, match="--final"):
        ingest.ingest(ctx, last, ingest.make_agent(scripted({})[0]), context=32768)


# --- ask ---

def test_the_ask_agent_reads_rows_not_pages():
    agent = ask.make_agent(scripted({"answerable": False})[0])
    names = {name for ts in agent.toolsets for name in getattr(ts, "tools", {})}
    assert {"find_entities", "search_results", "trained_on", "get_row", "sql"} <= names
    assert not {"list_pages", "read_page", "submit", "dry_run"} & names  # it cannot change the lake


def test_the_ask_agent_sends_back_evidence_that_is_not_on_the_row(ctx, paper):
    RegisterMedia().submit(ctx, {"path": "papers/2406.09246.pdf", "origin": "https://arxiv.org/abs/2406.09246"})
    sha = M.sha256_of(paper.read_bytes())
    iri = ctx.iri_base + "models/openvla"
    UpsertObjects().submit(ctx, {"class_iri": MODEL, "rows": [{"iri": iri, "title": "OpenVLA", "evidence": [
        {"sha256": sha, "page": 1, "bbox": [72, 680, 300, 694], "quote": QUOTE}]}]})
    claim = {"text": "OpenVLA was trained on 970k episodes.", "object": iri, "evidence": [0]}
    model, seen = scripted({"answerable": True, "claims": [dict(claim, evidence=[3])]},
                           {"answerable": True, "claims": [dict(claim, object=ctx.iri_base + "models/made-up")]},
                           {"answerable": True, "claims": [claim]})
    answer = ask.answer(ask.make_agent(model, retries=3), ctx, "What was OpenVLA trained on?")
    assert answer.claims[0].evidence == [0]
    assert any("evidence[3]" in str(s) for s in seen) and any("made-up" in str(s) for s in seen)


def test_history_starts_empty(initialized, capsys):
    assert kdb(initialized, "history") == 0
    assert "no questions yet" in capsys.readouterr().out


def test_ask_cites_searches_saves_and_keeps_history(ctx, paper, initialized, tmp_path):
    from kdbagent import history
    seed_robotics_terms(ctx)
    ingest.ingest(ctx, paper, ingest.make_agent(scripted(CHUNK)[0], root=ctx.root), context=32768)
    lk = ask.Lookup(ctx)
    agent = ask.make_agent(scripted({})[0])
    tool = {n: t for ts in agent.toolsets for n, t in getattr(ts, "tools", {}).items()}
    rctx = type("R", (), {"deps": lk})()
    found = tool["search_results"].function(rctx, model="openvla", task="Robot manipulation")  # narrower terms too
    assert found["count"] == 1 and found["results"][0]["value"] == 53.7
    assert tool["get_row"].function(rctx, found["results"][0]["iri"])["evidence"][0]["paper"] == "2406.09246"
    with pytest.raises(Exception):
        tool["sql"].function(rctx, "DELETE FROM results")
    iri = found["results"][0]["iri"]
    claim = {"text": "OpenVLA reaches 53.7% on LIBERO-Long.", "object": iri, "evidence": [0]}
    run = ask.run(ask.make_agent(scripted({"answerable": True, "claims": [claim]})[0]), ctx, "How good is OpenVLA?")
    cites = ask.citations(ctx, run.output)
    assert cites[0]["paper"] == "2406.09246" and cites[0]["value"] == "53.7"
    assert "2406.09246 p.1" in ask.render(run.output, cites)
    saved = history.save(ctx, "How good is OpenVLA?", run.output, cites)
    assert saved and V.validate(initialized / "kdb", lake=ctx.lake).findings == []
    assert G.ground(initialized / "kdb", lake=ctx.lake, store=ctx.store).findings == []
    history.record(ctx, "How good is OpenVLA?", "text", run.output, cites, "scripted", run, saved)
    assert "How good is OpenVLA?" in history.show_history(initialized / "kdb", "2406.09246")
    assert "no questions" in history.show_history(initialized / "kdb", "9999.99999")
    assert history.show(ctx, cites, tmp_path / "show")[0].exists()
    refused = ask.render(ask.Answer(answerable=False, note="no CALVIN rows"), [])
    assert refused.startswith("The kDB does not contain the answer")


def test_a_missing_kdb_toml_says_to_copy_the_example(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["--config", str(empty / "kdb.toml"), "ask", "What is OpenVLA?"]) == 1
    assert "copy kdb.toml.example to kdb.toml" in capsys.readouterr().err


def test_a_model_run_that_fails_is_a_clear_message(initialized, monkeypatch, capsys):
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    def fails(*args, **kwargs):
        raise UnexpectedModelBehavior("Exceeded maximum retries (1) for output validation")

    monkeypatch.setattr(ask, "answer", fails)
    assert kdb(initialized, "ask", "What is OpenVLA?") == 1
    assert capsys.readouterr().err == ("kdb ask: the model run failed: Exceeded maximum retries (1) for output "
                                       "validation\n")
