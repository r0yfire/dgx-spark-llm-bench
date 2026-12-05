"""Strata's start (spark-llm.sh the CTX check 1524-1527, start_model 1521-1566 with st_config 749-753, st_json
724-748, st_start 762-776), against the oracle's own functions on the same tree."""

import json
import secrets
from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core import serving
from spark_llm.core.engine import Launch, Prepared
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.schema import Build
from tests.unit.machine import Machine
from tests.unit.oracle_shell import definitions, run_bash
from tests.unit.test_engine_strata.helpers import (
    BUILDS,
    IDS,
    PRELUDE,
    PREVIEW,
    base,
    config_path,
    engine,
    home_machine,
    installed,
    interpreter_call,
    oracle,
    oracle_calls_made,
    oracle_env,
    oracle_heredoc,
    outcome,
    put,
    rendered,
    st_dir,
    st_exe,
    st_py,
    st_src,
    strata_json_args,
)

SCRIPT = oracle_heredoc("st_json")
KEY = f"sk-local-{secrets.token_hex(16)}"


def key_file(m: Machine, tmp_path: Path) -> None:
    put(m, base(tmp_path) / ".api_key", f"{KEY}\n", 0o600)


def script_of(m: Machine, build: Build) -> str:
    return engine(m).run_config_script(build).script


# ---------------------------------------------------------------- the CTX check

CTXS = {"unset": None, "empty": "", "asked": "131072", "the most": "1048576", "over": "1048577", "not a number": "abc",
        "a sign": "+5", "spaces": " 4096"}  # fmt: skip


@pytest.mark.parametrize("case", list(CTXS))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_ctx_is_its_native_window_unless_set_and_never_more(build: Build, case: str, tmp_path: Path) -> None:
    # start_model 1524-1527: without CTX (CTX_ASKED empty) CTX becomes ST_CTX = 1048576; then a whole number of at most
    # ST_CTX, or `CTX=<CTX>: DeepSeek-V4.1-Flash reads at most 1048576 tokens`. Every later reader gets the new value.
    value = CTXS[case]
    env = {} if value is None else {"CTX": value}
    m = home_machine(tmp_path, env)
    stop = "check_runnable(){ printf 'ctx %s' \"$CTX\"; exit 0; }\n"
    [(status, said)] = oracle(tmp_path, build, [f"start_model {build.model} strata"], env, prelude=PRELUDE + stop)

    result = outcome(m, lambda: m.console.info(f"ctx {engine(m).context(build)}"))

    assert result == (status, said)
    assert (status == 0) == (case in ("unset", "empty", "asked", "the most"))
    if case in ("unset", "empty"):
        assert said == "ctx 1048576"


# ---------------------------------------------------------------- the dry run


def preview_argv(tmp_path: Path, build: Build, *, ctx: str = "1048576", port: str = "8000") -> list[str]:
    return [str(st_py(tmp_path)), "-B", "-", "preview", "-", *strata_json_args(tmp_path, build, ctx=ctx, port=port)]


DRY_STATES = {"installed": (), "empty": "*", "no engine": ("engine",), "no environment": ("venv",),
              "no set": ("set", "pack")}  # fmt: skip
DRY_ENVS = {"default": {}, "ctx": {"CTX": "131072"}, "bind-port": {"BIND": "127.0.0.1", "PORT": "8100"}}


@pytest.mark.parametrize("env", list(DRY_ENVS))
@pytest.mark.parametrize("state", list(DRY_STATES))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_dry_run_start_is_the_oracles(build: Build, state: str, env: str, tmp_path: Path) -> None:
    # st_start's dry branch (764-770): the start it would make, with the CTX it would use; then the run config Strata's
    # interpreter would write (`st_json preview`, sizes-only manifest check) when it and the engine are installed, or
    # why there is none to show; after the missing-files verdict and stop_all's lines
    settings = DRY_ENVS[env]
    m = home_machine(tmp_path, settings, dry_run=True)
    without = DRY_STATES[state]
    if without != "*":
        installed(m, tmp_path, build, without=without)
    previews = state in ("installed", "no set")
    argv = preview_argv(tmp_path, build, ctx=settings.get("CTX", "1048576"), port=settings.get("PORT", "8000"))
    if previews:
        m.commands.answer(argv, PREVIEW, cwd=st_src(tmp_path), input=script_of(m, build))
    [(status, said)] = oracle(tmp_path, build, [f"set +u; DRY=1; start_model {build.model} strata"], settings)

    app.lifecycle(m.ctx).start(build.model, "strata")

    assert status == 0
    assert rendered(m.console.lines) == said
    assert oracle_calls_made(tmp_path) == ([interpreter_call(st_src(tmp_path), argv[1:])] if previews else [])
    if previews:
        assert (tmp_path / "calls.stdin").read_text() == SCRIPT
    assert m.processes.launches == [] and m.commands.runs == []


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_a_failing_preview_ends_the_run_with_its_status(build: Build, tmp_path: Path) -> None:
    # Engine map G13: `st_json preview` runs under set -e, so the interpreter's failure (its own message on stderr)
    # ends the run with its status and no `error:` line
    message = f"the DeepSeek engine in {st_exe(tmp_path).parent} does not match its package: size (run --install again)"
    fail = {"PY_FAIL": message, "PY_STATUS": "1"}
    m = home_machine(tmp_path, dry_run=True)
    installed(m, tmp_path, build)
    m.commands.answer(preview_argv(tmp_path, build), cwd=st_src(tmp_path), input=script_of(m, build),
                      stderr=message + "\n", returncode=1)  # fmt: skip
    # at the top level of the script, as the oracle runs (inside `if`, as oracle() runs its calls, set -e is off)
    ran = run_bash(f"{definitions()}\n{PRELUDE}\nDRY=1; start_model {build.model} strata 2>&1\n",
                   oracle_env(tmp_path, build, fail))  # fmt: skip

    with pytest.raises(CommandFailed) as raised:
        app.lifecycle(m.ctx).start(build.model, "strata")

    assert (ran.returncode, raised.value.returncode, raised.value.shown, raised.value.stderr) == (1, 1, True, "")
    assert rendered(m.console.lines) == ran.stdout.rstrip("\n")
    assert "error:" not in ran.stdout


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_the_run_config_script_is_the_oracles_here_document(build: Build, tmp_path: Path) -> None:
    # st_json's here-document, byte for byte, with the run config's "arch" taken from the build (engine map G12: the
    # model's id is not in engine code)
    from spark_llm.engines.strata import engine as module

    m = home_machine(tmp_path)

    assert script_of(m, build) == SCRIPT
    assert build.options["arch"] not in module.RUN_CONFIG_SCRIPT
    assert 'ec.verify(ec.read_manifest(Path(exe).parent), full=(mode == "write"))' in SCRIPT


# ---------------------------------------------------------------- prepare: the run config, at every real start

PREPARE = {"written": {}, "the engine fails its check": {"PY_FAIL": "the DeepSeek engine does not match its package"},
           "ctx": {"CTX": "131072"}, "port": {"PORT": "8100"}}  # fmt: skip


@pytest.mark.parametrize("case", list(PREPARE))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_prepare_is_st_config(build: Build, case: str, tmp_path: Path) -> None:
    # st_config (749-753): Strata's own interpreter writes the run config (`st_json write`, its words on stderr) after
    # checking every file of the engine package against its signed manifest, or the start dies; prints only its path
    env = PREPARE[case]
    m = home_machine(tmp_path, {key: value for key, value in env.items() if key != "PY_FAIL"})
    installed(m, tmp_path, build)
    cfg, ctx = config_path(tmp_path, build), env.get("CTX", "1048576")
    argv = [str(st_py(tmp_path)), "-B", "-", "write", str(cfg),
            *strata_json_args(tmp_path, build, ctx=ctx, port=env.get("PORT", "8000"))]  # fmt: skip
    failing = "PY_FAIL" in env
    m.commands.answer(argv, cwd=st_src(tmp_path), input=script_of(m, build),
                      stderr=env["PY_FAIL"] + "\n" if failing else "", returncode=1 if failing else 0)  # fmt: skip
    oracle_ctx = {"CTX": ctx}
    [(status, said)] = oracle(tmp_path, build, [f"st_config {build.model}"], {**env, **oracle_ctx})

    got: list[Prepared] = []
    result = outcome(m, lambda: got.append(engine(m).prepare(build, Prepared(ctx))))

    assert result == ((status, said) if status else (0, said.removesuffix(str(cfg)).removesuffix("\n")))
    assert oracle_calls_made(tmp_path) == [interpreter_call(st_src(tmp_path), argv[1:])]
    assert (status == 0) == (not failing)
    if status == 0:
        assert got == [Prepared(ctx, config=cfg)]


# ---------------------------------------------------------------- the launch

START_ENVS = {"default": {}, "ctx": {"CTX": "131072"}, "bind-port": {"BIND": "127.0.0.1", "PORT": "8100"},
              "credentials": {"HF_TOKEN": "canary", "STRATA_LOG": "debug"}}  # fmt: skip


@pytest.mark.parametrize("env", list(START_ENVS))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_launch_is_st_start(build: Build, env: str, tmp_path: Path) -> None:
    # st_start's real half (771-776): the Starting line, then serve/server.py from Strata's checkout, with the key in
    # STRATA_API_KEY (the native servers' environment, which keeps STRATA_*), never in its argv
    settings = START_ENVS[env]
    m = home_machine(tmp_path, settings)
    installed(m, tmp_path, build)
    key_file(m, tmp_path)
    cfg = config_path(tmp_path, build)
    ctx = settings.get("CTX", "1048576")

    launch = engine(m).launch(build, Prepared(ctx, config=cfg))
    [(status, said)] = oracle(tmp_path, build, [f"st_start {build.model} {cfg}"], {**settings, "CTX": ctx})

    assert (status, launch) == (0, Launch())
    [started] = m.processes.launches
    shown = f"launch {started.cwd} {started.pid_file} {started.log}:" + "".join(f" <{a}>" for a in started.argv)
    assert [f"\033[1m{text}\033[0m" for text in m.console.texts("say")] + [shown] == said.split("\n")
    assert (started.cwd, started.pid_file) == (st_src(tmp_path), base(tmp_path) / ".strata.pid")
    keyed = started.env.as_dict()["STRATA_API_KEY"] == KEY  # a bool first: an assertion never shows the key
    assert keyed and "HF_TOKEN" not in started.env.names()
    assert ("STRATA_LOG" in started.env.names()) == (env == "credentials")
    leaked = any(KEY in word for word in started.argv)
    assert not leaked


def test_a_missing_checkout_is_refused_with_the_install_hint(tmp_path: Path) -> None:
    # `( cd "$ST_SRC" || die "missing $ST_SRC (run --install $m)"; ...)`
    build = BUILDS[0]
    m = home_machine(tmp_path)
    key_file(m, tmp_path)

    with pytest.raises(SparkLlmError) as raised:
        engine(m).launch(build, Prepared("1048576", config=config_path(tmp_path, build)))

    assert str(raised.value) == f"missing {st_src(tmp_path)} (run --install {build.model})"


# ---------------------------------------------------------------- whole starts, with the builds of the model files


def serving_machine(tmp_path: Path, build: Build) -> Machine:
    """A machine where `build` is installed, with its key, and a server on 127.0.0.1:8000 that answers and refuses
    requests without the key; Strata's interpreter answers each run config write (and writes it)."""
    m = home_machine(tmp_path, {"BIND": "127.0.0.1"})
    installed(m, tmp_path, build)
    key_file(m, tmp_path)
    url = "http://127.0.0.1:8000"
    m.http.answer("GET", f"{url}/v1/models", 200, '{"data": []}', key=KEY, repeat=True)
    m.http.answer("POST", f"{url}/v1/chat/completions", 200, "{}", key=KEY, repeat=True)
    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for sent in (None, serving.WRONG_KEY):
            m.http.answer("POST", f"{url}{route}", 401, key=sent, repeat=True)
    m.commands.answer(["git", "-C", str(st_src(tmp_path)), "rev-parse", "HEAD"], "abc\n", repeat=True)
    cfg = config_path(tmp_path, build)
    argv = [str(st_py(tmp_path)), "-B", "-", "write", str(cfg), *strata_json_args(tmp_path, build)]
    m.commands.answer(argv, cwd=st_src(tmp_path), input=script_of(m, build), repeat=True)
    conf = {"exe": str(st_exe(tmp_path)), "args": ["--pack", "p", "--experts", "6"], "env": {"DS4_ASYNC_T": "4"}}
    put(m, cfg, json.dumps(conf, indent=1) + "\n")
    return m


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_the_build_from_the_model_file_drives_a_real_start(build: Build, tmp_path: Path) -> None:
    # The whole real start through the Lifecycle, on the declared build: the run config written before anything is
    # stopped, the launch, readiness with the key, the key check, then .active and .active.json with CTX 1048576.
    m = serving_machine(tmp_path, build)

    app.lifecycle(m.ctx).start(build.model, "strata")

    [started] = m.processes.launches
    assert started.argv[started.argv.index("--config") + 1] == str(config_path(tmp_path, build))
    meta = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    assert (meta["engine"], meta["ctx"], meta["strata_head"]) == ("strata", "1048576", "abc")
    assert (meta["engine_args"], meta["engine_env"]) == ("--pack p --experts 6", "DS4_ASYNC_T=4")
    assert meta["gguf"] == str(build.options["files"][0]).split(" ")[2]  # type: ignore[index]
    assert m.files.read_text(base(tmp_path) / ".active") == f"{build.model} strata 127.0.0.1\n"
    assert st_dir(tmp_path) in config_path(tmp_path, build).parents


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_full_verify_runs_at_every_start(build: Build, tmp_path: Path) -> None:
    # The run config is written at every real start by Strata's own interpreter, which checks every file of the engine
    # package against its signed manifest (`full=(mode == "write")`, 733): a config left by an earlier start is never
    # reused, and a dry run previews with the sizes-only check. A failing check ends the start before anything is
    # stopped (a TensorFold server keeps running) or launched.
    m = serving_machine(tmp_path, build)
    write = [str(st_py(tmp_path)), "-B", "-", "write"]
    for _ in range(2):
        app.lifecycle(m.ctx).start(build.model, "strata")
    writes = [query for query in m.commands.queries if query.argv[:4] == write]
    assert len(writes) == 2 and all(q.input == SCRIPT and q.cwd == st_src(tmp_path) for q in writes)
    assert 'full=(mode == "write")' in SCRIPT

    dry = home_machine(tmp_path / "d", dry_run=True)
    installed(dry, tmp_path / "d", build)
    argv = preview_argv(tmp_path / "d", build)
    dry.commands.answer(argv, PREVIEW, cwd=st_src(tmp_path / "d"), input=SCRIPT)
    app.lifecycle(dry.ctx).start(build.model, "strata")
    assert [q.argv[3] for q in dry.commands.queries if q.argv[:3] == argv[:3]] == ["preview"]

    failing = home_machine(tmp_path / "f", {"BIND": "127.0.0.1"})
    installed(failing, tmp_path / "f", build)
    key_file(failing, tmp_path / "f")
    pid = failing.processes.running(base(tmp_path / "f") / ".tensorfold.pid", ["tensorfold-native"])
    argv = [str(st_py(tmp_path / "f")), "-B", "-", "write", str(config_path(tmp_path / "f", build)),
            *strata_json_args(tmp_path / "f", build)]  # fmt: skip
    refusal = "the DeepSeek engine in x does not match its package: y (run --install again)\n"
    failing.commands.answer(argv, cwd=st_src(tmp_path / "f"), input=SCRIPT, returncode=1, stderr=refusal)
    with pytest.raises(SparkLlmError, match=f"^could not write the Strata run config of {build.model}$"):
        app.lifecycle(failing.ctx).start(build.model, "strata")
    assert failing.processes.stops == [] and failing.processes.alive(pid) and failing.processes.launches == []
