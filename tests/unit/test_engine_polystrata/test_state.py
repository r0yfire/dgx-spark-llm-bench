"""PolyStrata's liveness, stop, status and run configuration (spark-llm.sh wait_ready 1429, stop_all 1474, status 1635
and 1641, cleanup 1850, write_active 1580-1584 with ps_engine_version 481-488), and the options a build of the Strata
engine must carry (Task 5 fix report, concern 2)."""

import json
from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core.engine import Launch, Prepared
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.core.state import ActiveState
from spark_llm.engines.polystrata.engine import PolyStrata
from spark_llm.errors import EngineExited, SparkLlmError
from spark_llm.registry import Registry
from spark_llm.schema import Build
from tests.fakes import ConsoleLine, StopCall
from tests.unit.half_drafter import Lock, declarations
from tests.unit.machine import Machine
from tests.unit.test_engine_polystrata.helpers import (
    BUILDS,
    IDS,
    STRATA,
    base,
    config_path,
    data,
    engine,
    home_machine,
    installed,
    oracle,
    put,
    store,
)

# ---------------------------------------------------------------- liveness, stop and status


def started(tmp_path: Path, build: Build = STRATA[0]) -> tuple[Machine, PolyStrata]:
    m = home_machine(tmp_path)
    installed(m, tmp_path, build)
    put(m, base(tmp_path) / ".api_key", "sk-local-0123\n", 0o600)
    polystrata = engine(m)
    polystrata.launch(build, Prepared("262144", config=config_path(tmp_path, build)))
    return m, polystrata


def test_check_alive_shows_the_tail_and_stops_nothing(tmp_path: Path) -> None:
    # wait_ready 1429: `native_alive $PS_PID $PS_MARK || { tail -40 <server log>; die "PolyStrata exited"; }`
    m, polystrata = started(tmp_path)
    polystrata.check_alive(STRATA[0], Launch())  # running: nothing
    log = base(tmp_path) / "logs" / "polystrata-server.log"
    m.processes.exit(base(tmp_path) / ".polystrata.pid")
    m.commands.answer(["tail", "-40", str(log)], "the end")

    with pytest.raises(EngineExited) as raised:
        polystrata.check_alive(STRATA[0], Launch())

    assert (raised.value.message, raised.value.cleanup) == ("PolyStrata exited", None)
    assert raised.value.show_tail is not None
    raised.value.show_tail()
    assert m.console.lines[-1] == ConsoleLine("out", "the end") and m.processes.stops == []


def test_stop_is_native_stop_and_status_is_native_status(tmp_path: Path) -> None:
    # PS_MARK is the run config's folder and prefix (`$PS_DATA/strata-`, 784), which the server's argv holds
    m, polystrata = started(tmp_path)
    pid_file, marker = base(tmp_path) / ".polystrata.pid", f"{data(tmp_path)}/strata-"
    pid = m.processes.pid_of(pid_file, marker)

    assert pid is not None
    assert polystrata.status_lines() == [f"PolyStrata: running (pid {pid})"]
    polystrata.stop()

    assert m.processes.stops == [StopCall(pid_file, "PolyStrata", marker)]
    assert polystrata.status_lines() == ["PolyStrata: not running"]
    assert polystrata.owned_dirs() == [base(tmp_path) / "polystrata", data(tmp_path)]  # status's du (1641)
    assert polystrata.weight_dirs() == [data(tmp_path)]  # cleanup weights (1850)
    assert (polystrata.images(), polystrata.extra(), polystrata.container_name(STRATA[0])) == ({}, "", "llm-flashnext")


def test_a_stale_pid_file_is_removed_by_a_stop_as_the_oracle_does(tmp_path: Path) -> None:
    # stale-pid-polystrata: native_stop's stale branch (826-847), no longer the unwired engine's refusal
    m = home_machine(tmp_path)
    put(m, base(tmp_path) / ".polystrata.pid", "4194304 101\n")

    Lifecycle(m.ctx, app.engines(m.ctx)).stop_all()

    assert m.console.texts("say") == [
        f"PolyStrata: not running (removing the stale PID file {base(tmp_path) / '.polystrata.pid'})"
    ]
    assert not m.files.exists(base(tmp_path) / ".polystrata.pid")


# ---------------------------------------------------------------- the run configuration

RUN_ENVS = {
    "default": {},
    "settings": {"PS_REPO": "https://example.invalid/PolyStrata.git", "PS_REF": "0123456789abcdef"},
    "projection": {"PS_REFUSAL_PROJECTION": "on"},
}
CONFIGS = {"written": True, "none": False, "unreadable engine": None}


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("env", list(RUN_ENVS))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_active_json_is_write_actives(build: Build, env: str, config: str, tmp_path: Path) -> None:
    # write_active 1580-1584: the checkout's repo, ref and head, the first shard; the Strata engine's builds add the
    # engine's version (from the BUILD.json beside the engine the run config names: ps_engine_version, which the
    # package reads itself, as the oracle's python3 does), the drafter, the pack options, the engine's variables and
    # whether the projection is on
    settings = RUN_ENVS[env]
    m = home_machine(tmp_path, settings)
    installed(m, tmp_path, build)
    cfg = config_path(tmp_path, build)
    exe = store(tmp_path) / "engine" / "0.3.1-cuda" / "strata"
    if CONFIGS[config] is True:
        put(m, cfg, json.dumps({"exe": str(exe), "args": []}, indent=1) + "\n")
    elif CONFIGS[config] is None:
        put(m, cfg, json.dumps({"exe": str(tmp_path / "elsewhere" / "strata")}))
    head = ["git", "-C", str(base(tmp_path) / "polystrata"), "rev-parse", "HEAD"]
    m.commands.answer(head, "feedc0de\n")
    oracle_state = tmp_path / "oracle-state"
    polystrata = engine(m)

    ActiveState(m.ctx).write(build, "262144", lambda: polystrata.run_config(build, Prepared("262144"), Launch()))
    [(status, _)] = oracle(
        tmp_path,
        [f"ACTIVE={oracle_state}/a; ACTIVE_META={oracle_state}/a.json; mkdir -p {oracle_state}; "
         f"write_active {build.model} polystrata x"],
        {**settings, "HEAD_SHA": "feedc0de"},
    )  # fmt: skip

    assert status == 0
    package = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    expected = json.loads((oracle_state / "a.json").read_text())
    assert package == expected | {"started": package["started"]}
    assert ("ps_engine" in package) == (build in STRATA)
    if build in STRATA:
        assert package["ps_engine_version"] == ("0.3.1" if config == "written" else "")


ODD_BUILD_JSON: dict[str, str | bytes] = {
    "a number": '{"version": 1.5}',
    "no version": '{"name": "strata"}',
    "a list": '["0.3.1"]',
    "not JSON": "version 0.3.1",
    "null": '{"version": null}',
    # the oracle's python3 reads text (`Path.read_text()`): a byte-order mark or UTF-16 fails there, so it records ""
    # (review of Task 19, F5)
    "a byte-order mark": '\ufeff{"version": "0.3.1"}',
    "UTF-16": '{"version": "0.3.1"}'.encode("utf-16"),
    # printed into `$(...)`: a NUL dropped (bash), a lone surrogate not printed at all (core.strata_server.printed)
    "a NUL": '{"version": "0.3\\u00001"}',
    "a lone surrogate": '{"version": "0.3.\\ud8001"}',
}


@pytest.mark.parametrize("text", list(ODD_BUILD_JSON))
def test_the_engine_version_is_what_the_oracles_python_prints(text: str, tmp_path: Path) -> None:
    # ps_engine_version (481-488): `print(json.loads(BUILD.json).get("version", ""))`, nothing on any error
    m = home_machine(tmp_path)
    build = STRATA[0]
    installed(m, tmp_path, build)
    put(m, store(tmp_path) / "engine" / "0.3.1-cuda" / "BUILD.json", ODD_BUILD_JSON[text])
    cfg = config_path(tmp_path, build)
    put(m, cfg, json.dumps({"exe": str(store(tmp_path) / "engine" / "0.3.1-cuda" / "strata")}))
    m.commands.answer(["git", "-C", str(base(tmp_path) / "polystrata"), "rev-parse", "HEAD"])
    [(_, said)] = oracle(tmp_path, [f"ps_engine_version {cfg}"])

    assert engine(m).run_config(build, Prepared("262144"), Launch())["ps_engine_version"] == said


# ---------------------------------------------------------------- the options a build of the Strata engine needs

NEEDED = ["set_name", "ple_shard", "drafter_set", "drafter_file", "drafter_title"]


def without_option(m: Machine, tmp_path: Path, build: Build, option: str) -> Build:
    """The registry loaded from a copy of the model files in which `build` lacks `option` (its line removed)."""
    root = declarations(tmp_path / "declared")
    marker = f'folder = "{build.folder}"\n'
    path = next(path for path in sorted((root / "models").glob("*.toml")) if marker in path.read_text())
    text = path.read_text()
    start = text.index(marker)
    at = text.index(f"\n{option} = ", start) + 1
    end = text.index("\n", at) + 1
    path.write_text(text[:at] + text[end:])
    loaded = Registry.load(root)
    object.__setattr__(m.ctx, "registry", loaded)
    lone = loaded.resolve(build.model, build.engine)
    assert option not in lone.options and lone.options["engine_program"] == "strata"
    return lone


@pytest.mark.parametrize("action", ["install", "start", "dry-install", "dry-start"])
@pytest.mark.parametrize("option", NEEDED)
@pytest.mark.parametrize("build", STRATA, ids=[build.model for build in STRATA])
def test_a_strata_build_without_its_options_is_refused(build: Build, option: str, action: str, tmp_path: Path) -> None:
    # The schema cannot say "required for one program only", so the engine refuses a build of the Strata engine
    # without set_name, ple_shard, drafter_set, drafter_file or drafter_title at its first step of an install (the
    # disk need) and of a start (the context), before the preflight, the lock, any download or anything stopped
    m = home_machine(tmp_path, dry_run=action.startswith("dry"))
    installed(m, tmp_path, build)
    lone = without_option(m, tmp_path, build, option)
    lock = Lock()

    with pytest.raises(SparkLlmError) as raised:
        getattr(Lifecycle(m.ctx, app.engines(m.ctx), lock=lock), action.removeprefix("dry-"))(build.model, "polystrata")

    assert str(raised.value) == (
        f"the polystrata build of {build.model} runs the Strata engine (engine_program strata) but lacks the option "
        f"{option}: it needs set_name, ple_shard, drafter_set, drafter_file and drafter_title"
    )
    assert (m.commands.calls, m.console.lines, m.processes.launches, lock.taken) == ([], [], [], 0)
    for hook in (engine(m).missing, engine(m).install, engine(m).need_gb):
        with pytest.raises(SparkLlmError, match=f"lacks the option {option}:"):
            hook(lone)


def test_a_poly_build_needs_none_of_them(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    build = next(build for build in BUILDS if build not in STRATA)

    assert not set(NEEDED) & set(build.options) and engine(m).need_gb(build) == 80
