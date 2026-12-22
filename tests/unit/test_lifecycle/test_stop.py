"""The Lifecycle's stop_all (spark-llm.sh 1469-1483)."""

from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.errors import SparkLlmError
from tests.unit.machine import HOME, machine, registry
from tests.unit.oracle_shell import oracle_calls
from tests.unit.test_lifecycle.helpers import (
    spies,
)

# ---------------------------------------------------------------- stop_all


def test_stop_all_sweeps_containers_once_then_stops_every_engine_in_registry_order() -> None:
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "llm-qwen\npg-dev\nllm-cybertiel\n")
    m.commands.answer(
        ["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"], "llm-cybertiel\n"
    )
    busy = [True, False]
    m.processes.port_listening = lambda port: port == "8000" and busy.pop(0)  # type: ignore[method-assign]
    m.files.add_file(HOME / ".active", "cybertiel llamacpp 0.0.0.0\n")
    m.files.add_file(HOME / ".active.json", "{}")
    events: list[str] = []

    Lifecycle(m.ctx, spies(m, events)).stop_all()

    assert m.console.texts("say") == ["Stopping llm-cybertiel", "Stopping llm-qwen"]
    assert [" ".join(run.argv) for run in m.commands.runs] == ["docker rm -f llm-cybertiel", "docker rm -f llm-qwen"]
    assert events == [f"stop {name}" for name in registry().engines]
    assert not m.files.exists(HOME / ".active") and not m.files.exists(HOME / ".active.json")
    assert m.clock.sleeps == [1]


def test_stop_all_without_docker_skips_the_sweep_and_dies_when_the_port_stays_busy() -> None:
    m = machine({"PORT": "8100"})
    m.processes.listening.add("8100")

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, spies(m, [])).stop_all()

    assert str(raised.value) == "port 8100 is still in use after stopping everything (ss -ltnp to see by what)"
    assert m.clock.sleeps == [1] * 60
    assert [call.name for call in m.commands.calls] == ["docker"]  # `command -v docker` only: no sweep


def test_stop_all_under_dry_run_keeps_the_active_files_and_skips_the_port_wait() -> None:
    m = machine(dry_run=True)
    m.files.add_file(HOME / ".active", "cybertiel llamacpp 0.0.0.0\n")
    m.processes.listening.add("8000")

    Lifecycle(m.ctx, spies(m, [])).stop_all()

    assert m.files.exists(HOME / ".active")
    assert m.clock.sleeps == []


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_stop_all_goes_on_past_an_empty_pid_file(dry_run: bool) -> None:
    # native_stop's `[ -s "$1" ] || return 0`: an empty PID file names nothing, and the oracle says nothing of it
    m = machine(dry_run=dry_run)
    for pid_file in (".polystrata.pid", ".strata.pid", ".tensorfold.pid", ".velogb10.pid", ".sglang-proxy.pid"):
        m.files.add_file(HOME / pid_file, "")

    Lifecycle(m.ctx, app.engines(m.ctx)).stop_all()

    assert m.console.lines == []


@pytest.mark.parametrize("dry_run", [0, 1], ids=["real", "dry"])
def test_stop_all_stops_a_wired_engines_pid_file_laid_out_on_the_files(dry_run: int, tmp_path: Path) -> None:
    # veloGB10's PID files as another tool left them (not seeded through the fake): stale, so removed (or, in a dry
    # run, said to be), each with native_stop's line, as the oracle does (docker not installed, pgrep finding no
    # session: stand-ins in both)
    base = tmp_path / "sl"
    base.mkdir()
    for name, text in ((".velogb10.pid", "4242 777\n"), (".velogb10-proxy.pid", "garbage\n")):
        (base / name).write_text(text)
    prelude = "\n".join(
        [
            "say(){ printf '%s\\n' \"$*\"; }",
            'command(){ if [ "$*" = "-v docker" ]; then return 1; fi; builtin command "$@"; }',
            "pgrep(){ return 1; }",
            "ss(){ :; }",
        ]
    )
    [(status, oracle)] = oracle_calls([f"DRY={dry_run}; stop_all"], {"SPARK_LLM_HOME": str(base)}, prelude)
    m = machine({"SPARK_LLM_HOME": str(base)}, dry_run=bool(dry_run))
    m.files.add_file(base / ".velogb10.pid", "4242 777\n")
    m.files.add_file(base / ".velogb10-proxy.pid", "garbage\n")

    Lifecycle(m.ctx, app.engines(m.ctx)).stop_all()

    assert status == 0
    assert m.console.texts("say") == oracle.split("\n")
    names = (".velogb10.pid", ".velogb10-proxy.pid")
    assert {name: m.files.exists(base / name) for name in names} == {name: (base / name).exists() for name in names}
