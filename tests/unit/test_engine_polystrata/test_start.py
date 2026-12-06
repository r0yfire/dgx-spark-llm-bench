"""PolyStrata's start (spark-llm.sh check_options 1359-1363, start_model 1521-1566 with ps_config and its two writers
490-522, ps_strata_json 436-479, ps_start 524-542), against the oracle's own functions on the same tree."""

import json
import secrets
from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core import serving
from spark_llm.core.engine import Launch, Prepared
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.ports import Quiet
from spark_llm.schema import Build
from tests.unit.machine import Machine, registry
from tests.unit.oracle_shell import definitions, run_bash
from tests.unit.test_engine_polystrata.helpers import (
    BUILDS,
    IDS,
    POLY,
    PRELUDE,
    PREVIEW,
    STRATA,
    base,
    config_path,
    data,
    engine,
    first_shard,
    home_machine,
    installed,
    interpreter_call,
    oracle,
    oracle_calls_made,
    oracle_env,
    oracle_heredoc,
    outcome,
    pack_dir,
    ps_py,
    put,
    rendered,
    strata_json_args,
    terminal,
)

ALL = registry().builds()
SCRIPT = oracle_heredoc("ps_strata_json")
KEY = f"sk-local-{secrets.token_hex(16)}"


def key_file(m: Machine, tmp_path: Path) -> None:
    put(m, base(tmp_path) / ".api_key", f"{KEY}\n", 0o600)


# ---------------------------------------------------------------- the settings check


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize("build", ALL, ids=[f"{b.model}-{b.engine}" for b in ALL])
def test_projection_only_for_stock_flashnext(build: Build, dry_run: bool, tmp_path: Path) -> None:
    # check_options 1362-1363, on every start whatever the engine: PS_REFUSAL_PROJECTION=on refuses every build but the
    # one the projection was made for, before anything is stopped (a TensorFold server keeps running); the message
    # names that build, which the engine finds by its option refusal_projection_file
    env = {"PS_REFUSAL_PROJECTION": "on"}
    m = home_machine(tmp_path, env, dry_run=dry_run, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "info"], repeat=True)
    tensorfold = base(tmp_path) / ".tensorfold.pid"
    pid = m.processes.running(tensorfold, [f"{base(tmp_path)}/tensorfold/tensorfold-native", "serve"])
    [(status, said)] = oracle(tmp_path, [f"check_options {build.model} {build.engine}"], env)
    carriers = [b for b in registry().builds() if "refusal_projection_file" in b.options]

    assert [(b.model, b.engine) for b in carriers] == [("flashnext", "polystrata")]
    if status == 0:
        assert build == carriers[0]
        for each in app.engines(m.ctx):
            each.check_settings(build)
        return
    with pytest.raises(SparkLlmError) as raised:
        app.lifecycle(m.ctx).start(build.model, build.engine)
    assert f"error: {raised.value}" == said
    assert said == ("error: PS_REFUSAL_PROJECTION=on is for flashnext on polystrata only (the projection was made "
                    "for the stock model)")  # fmt: skip
    assert (m.processes.stops, m.processes.launches, m.commands.runs, m.console.lines) == ([], [], [], [])
    assert m.processes.alive(pid)


@pytest.mark.parametrize("value", ["", "off", "On", "maybe"])
def test_the_projection_setting_is_on_or_off(value: str, tmp_path: Path) -> None:
    # check_options 1359-1361 (`${PS_REFUSAL_PROJECTION:-off}`: empty is off)
    env = {"PS_REFUSAL_PROJECTION": value}
    m = home_machine(tmp_path, env)
    [(status, said)] = oracle(tmp_path, ["check_options cybertiel llamacpp"], env)

    assert outcome(m, lambda: engine(m).check_settings(registry().resolve("cybertiel", "llamacpp"))) == (status, said)


# ---------------------------------------------------------------- the dry run


def preview_argv(
    tmp_path: Path, build: Build, *, ctx: str = "262144", on: bool = False, weights: bool = True
) -> list[str]:
    args = strata_json_args(tmp_path, build, ctx=ctx, projection_on=on)
    if not weights:
        args[3] = args[4] = "<first GGUF shard>"
    return [str(ps_py(tmp_path)), "-B", "-", "preview", "-", *args]


DRY_STATES = {"installed": (), "empty": "*", "no weights": ("weights", "pack"), "no engine": ("engine",)}
DRY_ENVS = {
    "default": {},
    "ctx": {"CTX": "131072"},
    "bind-port": {"BIND": "127.0.0.1", "PORT": "8100"},
    "projection": {"PS_REFUSAL_PROJECTION": "on"},
}


# PS_REFUSAL_PROJECTION=on refuses every build but flashnext's (test_projection_only_for_stock_flashnext)
DRY_CASES = [(build, state, env) for build in BUILDS for state in DRY_STATES for env in DRY_ENVS
             if env != "projection" or build.model == "flashnext"]  # fmt: skip


@pytest.mark.parametrize(("build", "state", "env"), DRY_CASES, ids=[f"{b.model}-{s}-{e}" for b, s, e in DRY_CASES])
def test_dry_run_start_is_the_oracles(build: Build, state: str, env: str, tmp_path: Path) -> None:
    # ps_start's dry branch (527-536): the start it would make; the Strata engine's builds also say the program and
    # print the run config PolyStrata's interpreter would write (`ps_strata_json preview`), when it and the engine are
    # installed; after the missing-files verdict and stop_all's lines
    settings = DRY_ENVS[env]
    m = home_machine(tmp_path, settings, dry_run=True)
    without = DRY_STATES[state]
    if without != "*":
        installed(m, tmp_path, build, without=without)
    previews = build in STRATA and state in ("installed", "no weights")
    argv: list[str] = []
    if previews:
        argv = preview_argv(tmp_path, build, ctx=settings.get("CTX", "262144"), on=env == "projection",
                            weights=state != "no weights")  # fmt: skip
        m.commands.answer(argv, PREVIEW, cwd=terminal(tmp_path), input=SCRIPT)
    [(status, said)] = oracle(tmp_path, [f"set +u; DRY=1; start_model {build.model} polystrata"], settings)

    app.lifecycle(m.ctx).start(build.model, "polystrata")

    assert status == 0
    assert rendered(m.console.lines) == said
    assert oracle_calls_made(tmp_path) == ([interpreter_call(terminal(tmp_path), argv[1:])] if previews else [])
    if previews:
        assert (tmp_path / "calls.stdin").read_text() == SCRIPT
    assert m.processes.launches == [] and m.commands.runs == []


@pytest.mark.parametrize("build", STRATA, ids=[build.model for build in STRATA])
def test_a_failing_preview_ends_the_run_with_its_status(build: Build, tmp_path: Path) -> None:
    # Engine map G13: `ps_strata_json preview` runs under set -e, so the interpreter's failure (its own message on
    # stderr) ends the run with its status and no `error:` line
    fail = {"PY_FAIL": "no usable Strata engine in x: manifest mismatch (run --install again)", "PY_STATUS": "3"}
    m = home_machine(tmp_path, dry_run=True)
    installed(m, tmp_path, build)
    m.commands.answer(preview_argv(tmp_path, build), cwd=terminal(tmp_path), input=SCRIPT,
                      stderr=fail["PY_FAIL"] + "\n", returncode=3)  # fmt: skip
    # at the top level of the script, as the oracle runs (inside `if`, as oracle() runs its calls, set -e is off)
    ran = run_bash(f"{definitions()}\n{PRELUDE}\nDRY=1; start_model {build.model} polystrata 2>&1\n",
                   oracle_env(tmp_path, fail))  # fmt: skip

    with pytest.raises(CommandFailed) as raised:
        app.lifecycle(m.ctx).start(build.model, "polystrata")

    assert (ran.returncode, raised.value.returncode, raised.value.shown, raised.value.stderr) == (3, 3, True, "")
    assert rendered(m.console.lines) == ran.stdout.rstrip("\n")
    assert "error:" not in ran.stdout


def test_the_preview_script_is_the_oracles_here_document() -> None:
    from spark_llm.engines.polystrata.engine import RUN_CONFIG_SCRIPT

    assert RUN_CONFIG_SCRIPT == SCRIPT
    assert 'eng = ec.resolve(Path(store), backend="cuda", full=(mode == "write"))' in SCRIPT


# ---------------------------------------------------------------- prepare: the run configs


POLY_PREPARE = {"tokenizer there": (), "no tokenizer": ("pack",), "export fails": ("pack",), "no GGUF": ("weights",)}


@pytest.mark.parametrize("case", list(POLY_PREPARE))
@pytest.mark.parametrize("build", POLY, ids=[build.model for build in POLY])
def test_prepare_is_ps_poly_config(build: Build, case: str, tmp_path: Path) -> None:
    # ps_poly_config (501-522): the tokenizer exported once into the pack folder (said on stderr), then the run config
    # for strata-poly, written as the oracle's python3 writes it (json.dump, indent 1); prints only its path
    env = {"CTX": "131072", "TOKENIZER_FAILS": "1" if case == "export fails" else ""}
    m = home_machine(tmp_path, env)
    installed(m, tmp_path, build, without=POLY_PREPARE[case])
    pack, cfg = pack_dir(tmp_path, build), config_path(tmp_path, build)
    exporter = [".venv/bin/python", "tools/strata_tokenizer.py", "--gguf", str(first_shard(tmp_path, build)), "--out",
                str(pack)]  # fmt: skip
    m.commands.run_returns(exporter, 1 if case == "export fails" else 0, cwd=terminal(tmp_path))
    [(status, said)] = oracle(tmp_path, [f"ps_poly_config {build.model}"], env)
    polystrata = engine(m)

    got: list[Prepared] = []
    result = outcome(m, lambda: got.append(polystrata.prepare(build, Prepared("131072"))))

    # The exporter writes (the pack's tokenizer), so it is a run (review of Task 19, F1): its stdout dropped
    # (`>/dev/null`), its stderr on the terminal, where the fakes show no program's output (the stand-in's own line)
    said = said.replace("no tokenizer in the GGUF\n", "")
    assert result == ((status, said) if status else (0, said.removesuffix(f"\n{cfg}").removesuffix(str(cfg))))
    exported = case in ("no tokenizer", "export fails")
    expected_calls = [interpreter_call(terminal(tmp_path), exporter[1:]),
                      "PYTHONPATH=../engine/third_party/strata-gguf-py"]  # fmt: skip
    assert oracle_calls_made(tmp_path) == (expected_calls if exported else [])
    assert [query for query in m.commands.queries if query.argv == exporter] == []
    runs = [run for run in m.commands.runs if run.argv == exporter]
    assert len(runs) == int(exported)
    if exported:
        [run] = runs
        assert run.env is not None and run.env.as_dict()["PYTHONPATH"] == "../engine/third_party/strata-gguf-py"
        assert (run.cwd, run.quiet, run.check, run.log) == (terminal(tmp_path), Quiet.STDOUT, False, None)
    if status == 0:
        assert got == [Prepared("131072", config=cfg)]
        assert m.files.read_text(cfg) == cfg.read_text()
        args = json.loads(cfg.read_text())["args"]
        assert args[:4] == ["--model", str(first_shard(tmp_path, build)), "--max-context", "131072"]
        assert m.files.is_dir(pack)


STRATA_PREPARE = {"installed": ({}, ()), "the engine fails its check": ({"PY_FAIL": "no usable Strata engine"}, ()),
                  "no GGUF": ({}, ("weights",)), "projection": ({"PS_REFUSAL_PROJECTION": "on"}, ())}  # fmt: skip


PREPARE_CASES = [(build, case) for build in STRATA for case in STRATA_PREPARE
                 if case != "projection" or build.model == "flashnext"]  # fmt: skip


@pytest.mark.parametrize(("build", "case"), PREPARE_CASES, ids=[f"{b.model}-{c}" for b, c in PREPARE_CASES])
def test_prepare_is_ps_strata_config(build: Build, case: str, tmp_path: Path) -> None:
    # ps_strata_config (490-495): PolyStrata's own interpreter writes the run config (`ps_strata_json write`, its words
    # on stderr) after resolving the engine against its signed manifest in full, or the start dies
    env, without = STRATA_PREPARE[case]
    m = home_machine(tmp_path, env)
    installed(m, tmp_path, build, without=without)
    cfg = config_path(tmp_path, build)
    argv = [str(ps_py(tmp_path)), "-B", "-", "write", str(cfg),
            *strata_json_args(tmp_path, build, projection_on=case == "projection")]  # fmt: skip
    failing = "PY_FAIL" in env
    m.commands.run_returns(argv, 1 if failing else 0, cwd=terminal(tmp_path), input=SCRIPT,
                           stderr="no usable Strata engine\n" if failing else "")  # fmt: skip
    [(status, said)] = oracle(tmp_path, [f"ps_strata_config {build.model}"], env)

    got: list[Prepared] = []
    result = outcome(m, lambda: got.append(engine(m).prepare(build, Prepared("262144"))))

    assert result == ((status, said) if status else (0, said.removesuffix(str(cfg)).removesuffix("\n")))
    made = [] if case == "no GGUF" else [interpreter_call(terminal(tmp_path), argv[1:])]
    assert oracle_calls_made(tmp_path) == made
    if status == 0:
        assert got == [Prepared("262144", config=cfg)]


# ---------------------------------------------------------------- the launch


START_ENVS = {"default": {}, "ctx": {"CTX": "131072"}, "bind-port": {"BIND": "127.0.0.1", "PORT": "8100"},
              "credentials": {"HF_TOKEN": "canary", "STRATA_LOG": "debug"}}  # fmt: skip


@pytest.mark.parametrize("env", list(START_ENVS))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_launch_is_ps_start(build: Build, env: str, tmp_path: Path) -> None:
    # ps_start's real half (537-541): the Starting line, then serve/server.py from PolyStrata's terminal folder, with
    # the key in STRATA_API_KEY (the native servers' environment, which keeps STRATA_*), never in its argv
    settings = START_ENVS[env]
    m = home_machine(tmp_path, settings)
    installed(m, tmp_path, build)
    key_file(m, tmp_path)
    cfg = config_path(tmp_path, build)
    ctx = settings.get("CTX", "262144")

    launch = engine(m).launch(build, Prepared(ctx, config=cfg))
    [(status, said)] = oracle(tmp_path, [f"ps_start {build.model} {cfg}"], settings)

    assert (status, launch) == (0, Launch())
    [started] = m.processes.launches
    shown = f"launch {started.cwd} {started.pid_file} {started.log}:" + "".join(f" <{a}>" for a in started.argv)
    assert [f"\033[1m{text}\033[0m" for text in m.console.texts("say")] + [shown] == said.split("\n")
    assert (started.cwd, started.pid_file) == (terminal(tmp_path), base(tmp_path) / ".polystrata.pid")
    keyed = started.env.as_dict()["STRATA_API_KEY"] == KEY  # a bool first: an assertion never shows the key
    assert keyed and "HF_TOKEN" not in started.env.names()
    assert ("STRATA_LOG" in started.env.names()) == (env == "credentials")
    leaked = any(KEY in word for word in started.argv)
    assert not leaked


# ---------------------------------------------------------------- whole starts, with the builds of the model files


def serving_machine(tmp_path: Path, build: Build) -> Machine:
    """A machine where `build` is installed, with its key, and a server on 127.0.0.1:8000 that answers and refuses
    requests without the key; the Strata engine's interpreter answers each run config write."""
    m = home_machine(tmp_path, {"BIND": "127.0.0.1"})
    installed(m, tmp_path, build)
    key_file(m, tmp_path)
    url = "http://127.0.0.1:8000"
    m.http.answer("GET", f"{url}/v1/models", 200, '{"data": []}', key=KEY, repeat=True)
    m.http.answer("POST", f"{url}/v1/chat/completions", 200, "{}", key=KEY, repeat=True)
    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for sent in (None, serving.WRONG_KEY):
            m.http.answer("POST", f"{url}{route}", 401, key=sent, repeat=True)
    m.commands.answer(["git", "-C", str(base(tmp_path) / "polystrata"), "rev-parse", "HEAD"], "abc\n", repeat=True)
    if build in STRATA:
        cfg = config_path(tmp_path, build)
        argv = [str(ps_py(tmp_path)), "-B", "-", "write", str(cfg), *strata_json_args(tmp_path, build)]
        m.commands.run_returns(argv, 0, cwd=terminal(tmp_path), input=SCRIPT, repeat=True)
        exe = terminal(tmp_path) / "engine-feed" / "engine" / "0.3.1-cuda" / "strata"
        put(m, cfg, json.dumps({"exe": str(exe)}))
    return m


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_the_build_from_the_model_file_drives_a_real_start(build: Build, tmp_path: Path) -> None:
    # The whole real start through the Lifecycle, on the declared build: the run config written before anything is
    # stopped, the launch, readiness with the key, the key check, then .active and .active.json.
    m = serving_machine(tmp_path, build)

    app.lifecycle(m.ctx).start(build.model, "polystrata")

    [started] = m.processes.launches
    assert started.argv[started.argv.index("--config") + 1] == str(config_path(tmp_path, build))
    meta = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    assert (meta["engine"], meta["ps_head"], meta["gguf"]) == ("polystrata", "abc", first_shard(tmp_path, build).name)
    assert ("ps_engine" in meta) == (build in STRATA)
    if build in STRATA:
        assert (meta["ps_engine_version"], meta["refusal_projection"]) == ("0.3.1", "off")
    else:
        written = json.loads(m.files.read_text(config_path(tmp_path, build)))
        assert written["exe"].endswith("build-poly-spark/strata-poly")
    assert m.files.read_text(base(tmp_path) / ".active") == f"{build.model} polystrata 127.0.0.1\n"


@pytest.mark.parametrize("build", STRATA, ids=[build.model for build in STRATA])
def test_manifest_resolve_runs_at_every_start(build: Build, tmp_path: Path) -> None:
    # The run config of the Strata engine is written at every real start by PolyStrata's own interpreter, which
    # resolves the engine against its signed manifest in full (`full=(mode == "write")`, 448): a config left by an
    # earlier start is never reused, and a dry run previews with the sizes-only check. A failing check ends the start
    # before anything is stopped.
    m = serving_machine(tmp_path, build)
    writes = []
    for _ in range(2):
        app.lifecycle(m.ctx).start(build.model, "polystrata")
        writes = [r for r in m.commands.runs if r.argv[:4] == [str(ps_py(tmp_path)), "-B", "-", "write"]]
    assert len(writes) == 2 and all(q.input == SCRIPT and q.cwd == terminal(tmp_path) for q in writes)
    assert 'full=(mode == "write")' in SCRIPT

    failing = home_machine(tmp_path / "f", {"BIND": "127.0.0.1"})
    installed(failing, tmp_path / "f", build)
    key_file(failing, tmp_path / "f")
    pid = failing.processes.running(tmp_path / "f" / "spark-llm" / ".tensorfold.pid", ["tensorfold-native"])
    argv = [str(ps_py(tmp_path / "f")), "-B", "-", "write", str(config_path(tmp_path / "f", build)),
            *strata_json_args(tmp_path / "f", build)]  # fmt: skip
    failing.commands.run_returns(argv, 1, cwd=terminal(tmp_path / "f"), input=SCRIPT,
                                 stderr="no usable Strata engine\n")  # fmt: skip
    with pytest.raises(SparkLlmError, match=f"^could not write the PolyStrata run config of {build.model}$"):
        app.lifecycle(failing.ctx).start(build.model, "polystrata")
    assert failing.processes.stops == [] and failing.processes.alive(pid) and failing.processes.launches == []


def test_a_preview_never_writes(tmp_path: Path) -> None:
    m = home_machine(tmp_path, dry_run=True)
    build = STRATA[0]
    installed(m, tmp_path, build)
    m.commands.answer(preview_argv(tmp_path, build), PREVIEW, cwd=terminal(tmp_path), input=SCRIPT)

    app.lifecycle(m.ctx).start(build.model, "polystrata")

    assert [q.argv[3] for q in m.commands.queries if q.argv[:3] == [str(ps_py(tmp_path)), "-B", "-"]] == ["preview"]
    assert not m.files.exists(config_path(tmp_path, build)) and not m.files.exists(data(tmp_path) / "packs" / "x")
