"""Ctx: what a run gets, built in one place from its settings, its state paths, its ports and the registry."""

import dataclasses
from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.adapters import DryRunCommands, DryRunFiles
from spark_llm.core.context import Ctx
from spark_llm.paths import StatePaths
from spark_llm.settings import Settings
from tests.fakes import FakeClock, FakeCommands, FakeConsole, FakeHttp, FakeProcesses, MemoryFiles
from tests.unit.machine import HOME, machine, registry


def test_ctx_holds_the_runs_ports_under_their_names() -> None:
    ports = cli.Ports(FakeCommands(), MemoryFiles(), FakeHttp(), FakeClock(), FakeConsole(), FakeProcesses())
    settings = Settings.from_env({"SPARK_LLM_HOME": str(HOME)}, yes=False, dry_run=False)

    ctx = Ctx.build(settings, StatePaths(HOME), ports, registry())

    assert (ctx.settings, ctx.paths, ctx.registry) == (settings, StatePaths(HOME), registry())
    assert (ctx.cmd, ctx.files, ctx.procs) == (ports.commands, ports.files, ports.processes)
    assert (ctx.http, ctx.clock, ctx.console) == (ports.http, ports.clock, ports.console)
    assert [field.name for field in dataclasses.fields(Ctx)] == [
        "settings", "paths", "cmd", "files", "procs", "http", "clock", "console", "registry",
    ]  # fmt: skip
    with pytest.raises(dataclasses.FrozenInstanceError):
        ctx.cmd = FakeCommands()  # type: ignore[misc]


def test_ctx_refuses_paths_of_another_state_folder() -> None:
    ports = cli.Ports(FakeCommands(), MemoryFiles(), FakeHttp(), FakeClock(), FakeConsole(), FakeProcesses())
    settings = Settings.from_env({"SPARK_LLM_HOME": str(HOME)}, yes=False, dry_run=False)

    with pytest.raises(ValueError, match="state folder"):
        Ctx.build(settings, StatePaths(Path("/elsewhere")), ports, registry())


def test_ctx_under_dry_run_gets_the_ports_as_the_run_uses_them() -> None:
    ctx = machine(dry_run=True).ctx

    assert isinstance(ctx.cmd, DryRunCommands)
    assert isinstance(ctx.files, DryRunFiles)
    assert ctx.settings.dry_run
