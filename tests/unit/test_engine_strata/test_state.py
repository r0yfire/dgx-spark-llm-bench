"""Strata's liveness, stop, status and run configuration (spark-llm.sh wait_ready 1430, stop_all 1475, status 1635 and
1641, cleanup 1850, write_active 1585-1588 with st_cfg_get 754-760)."""

import json
from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core.engine import Launch, Prepared
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.core.state import ActiveState
from spark_llm.engines.strata.engine import Strata
from spark_llm.errors import EngineExited
from spark_llm.schema import Build
from tests.fakes import ConsoleLine, StopCall
from tests.unit.machine import Machine
from tests.unit.test_engine_strata.helpers import (
    BUILDS,
    IDS,
    base,
    config_path,
    engine,
    home_machine,
    installed,
    oracle,
    put,
    st_dir,
    st_src,
)

# ---------------------------------------------------------------- liveness, stop and status


def started(tmp_path: Path, build: Build = BUILDS[0]) -> tuple[Machine, Strata]:
    m = home_machine(tmp_path)
    installed(m, tmp_path, build)
    put(m, base(tmp_path) / ".api_key", "sk-local-0123\n", 0o600)
    strata = engine(m)
    strata.launch(build, Prepared("1048576", config=config_path(tmp_path, build)))
    return m, strata


def test_check_alive_shows_the_tail_and_stops_nothing(tmp_path: Path) -> None:
    # wait_ready 1430: `native_alive $ST_PID $ST_MARK || { tail -40 <server log>; die "Strata exited"; }`
    m, strata = started(tmp_path)
    strata.check_alive(BUILDS[0], Launch())  # running: nothing
    log = base(tmp_path) / "logs" / "strata-server.log"
    m.processes.exit(base(tmp_path) / ".strata.pid")
    m.commands.answer(["tail", "-40", str(log)], "the end")

    with pytest.raises(EngineExited) as raised:
        strata.check_alive(BUILDS[0], Launch())

    assert (raised.value.message, raised.value.cleanup) == ("Strata exited", None)
    assert raised.value.show_tail is not None
    raised.value.show_tail()
    assert m.console.lines[-1] == ConsoleLine("out", "the end") and m.processes.stops == []


def test_stop_is_native_stop_and_status_is_native_status(tmp_path: Path) -> None:
    # ST_MARK is the run configs' folder and prefix (`$ST_DIR/spark-llm-`, 784), which the server's argv holds
    m, strata = started(tmp_path)
    pid_file, marker = base(tmp_path) / ".strata.pid", f"{st_dir(tmp_path)}/spark-llm-"
    pid = m.processes.pid_of(pid_file, marker)

    assert pid is not None
    assert strata.status_lines() == [f"Strata: running (pid {pid})"]
    strata.stop()

    assert m.processes.stops == [StopCall(pid_file, "Strata", marker)]
    assert strata.status_lines() == ["Strata: not running"]
    assert strata.owned_dirs() == [st_dir(tmp_path)]  # status's du (1641)
    assert strata.weight_dirs() == []  # cleanup weights (1850): its files are under models/
    assert (strata.images(), strata.extra(), strata.container_name(BUILDS[0])) == ({}, "", "llm-deepseek41")


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_a_stale_pid_file_is_removed_by_a_stop_as_the_oracle_does(dry_run: bool, tmp_path: Path) -> None:
    # stale-pid-strata: native_stop's stale branch (826-847, called at 1475), no longer the unwired engine's refusal
    m = home_machine(tmp_path, dry_run=dry_run)
    pid_file = base(tmp_path) / ".strata.pid"
    put(m, pid_file, "4194305 102\n")
    prelude = 'command(){ if [ "$*" = "-v docker" ]; then return 1; fi; builtin command "$@"; }\npgrep(){ return 1; }\n'
    from tests.unit.test_engine_strata.helpers import PRELUDE

    [(status, said)] = oracle(tmp_path, BUILDS[0], [f"DRY={int(dry_run)}; stop_all"], prelude=PRELUDE + prelude)

    Lifecycle(m.ctx, app.engines(m.ctx)).stop_all()

    assert status == 0
    assert [f"\033[1m{text}\033[0m" for text in m.console.texts("say")] == said.split("\n")
    assert m.files.exists(pid_file) == dry_run == pid_file.exists()


# ---------------------------------------------------------------- the run configuration

CONFIGS = {
    "written": json.dumps({"exe": "x", "args": ["--pack", "p", "--experts", "6"], "env": {"DS4_ASYNC_T": "4"}}),
    "none": None,
    "not JSON": "--pack p",
    "a byte-order mark": "﻿" + json.dumps({"args": ["a"], "env": {"A": "1"}}),
    "a list": json.dumps(["a"]),
    "args of numbers": json.dumps({"args": [1, 2], "env": {"A": 1, "B": None, "C": [1, "x"], "D": True}}),
    "args a text": json.dumps({"args": "--pack p", "env": "A=1"}),
    "empty": json.dumps({"args": [], "env": {}}),
    "false values": json.dumps({"args": False, "env": 0}),
    "newlines at the end": json.dumps({"args": ["a\n\n"], "env": {"A": "1\n"}}),
    "not UTF-8": b'{"args": ["\xff"]}',
    "a NUL": '{"args": ["a\\u0000b"], "env": {"A": "1\\u0000"}}',
    "a lone surrogate": '{"args": ["a\\ud800"], "env": {"A": "\\ud800"}}',
}


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_active_json_is_write_actives(build: Build, config: str, tmp_path: Path) -> None:
    # write_active 1585-1588: Strata's repo, ref and head, the engine's version and package SHA-256, the set's first
    # file and its last file's SHA-256, then the run config's args and env as st_cfg_get prints them (its python3,
    # which the package reads as it does: nothing on any error)
    m = home_machine(tmp_path)
    installed(m, tmp_path, build)
    cfg = config_path(tmp_path, build)
    text = CONFIGS[config]
    if text is not None:
        put(m, cfg, text)
    m.commands.answer(["git", "-C", str(st_src(tmp_path)), "rev-parse", "HEAD"], "feedc0de\n")
    oracle_state = tmp_path / "oracle-state"
    strata = engine(m)

    ActiveState(m.ctx).write(build, "1048576", lambda: strata.run_config(build, Prepared("1048576"), Launch()))
    [(status, _)] = oracle(
        tmp_path,
        build,
        [f"ACTIVE={oracle_state}/a; ACTIVE_META={oracle_state}/a.json; mkdir -p {oracle_state}; CTX=1048576; "
         f"write_active {build.model} strata x"],
        {"HEAD_SHA": "feedc0de"},
    )  # fmt: skip

    assert status == 0
    package = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    expected = json.loads((oracle_state / "a.json").read_text())
    assert package == expected | {"started": package["started"]}
    assert (package["engine_version"], package["strata_head"]) == ("0.1.59", "feedc0de")
    if config == "written":
        assert (package["engine_args"], package["engine_env"]) == ("--pack p --experts 6", "DS4_ASYNC_T=4")
