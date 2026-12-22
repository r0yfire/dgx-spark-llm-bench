"""The composition seam of cli.main: a caller (the parity harness) passes the run's environment and the factory that
builds its adapters; without them main uses os.environ and the real adapters."""

import argparse
import locale
import os
from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.adapters import (
    DryRunCommands,
    DryRunFiles,
    LinuxProcesses,
    LocalFiles,
    SubprocessCommands,
    SystemClock,
    TerminalConsole,
    UrllibHttp,
)
from spark_llm.settings import Settings
from tests.fakes.clock import FakeClock
from tests.fakes.commands import FakeCommands
from tests.fakes.console import FakeConsole
from tests.fakes.files import MemoryFiles
from tests.fakes.http import FakeHttp
from tests.fakes.processes import FakeProcesses


def settings(*, dry_run: bool = False, yes: bool = False) -> Settings:
    return Settings.from_env({"SPARK_LLM_HOME": "/state", "PATH": "/bin"}, yes=yes, dry_run=dry_run)


def fake_ports() -> cli.Ports:
    return cli.Ports(
        commands=FakeCommands(),
        files=MemoryFiles(),
        http=FakeHttp(),
        clock=FakeClock(),
        console=FakeConsole(),
        processes=FakeProcesses(),
    )


def test_main_hands_the_handler_the_given_environment_and_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[argparse.Namespace] = []

    def handler(args: argparse.Namespace) -> int:
        seen.append(args)
        return 0

    monkeypatch.setattr(cli, "_dispatch", lambda args: handler(args))
    env = {"PATH": "/bin", "PORT": "8100"}

    def factory(_: Settings) -> cli.Ports:
        return fake_ports()

    assert cli.main([], env=env, ports=factory) == 0
    assert dict(seen[0].env) == env
    assert seen[0].ports is factory


def test_main_without_them_uses_os_environ_and_the_real_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[argparse.Namespace] = []
    monkeypatch.setattr(cli, "_dispatch", lambda args: seen.append(args) or 0)

    assert cli.main([]) == 0
    assert seen[0].env is os.environ
    assert seen[0].ports is cli.real_ports


def test_main_takes_the_collation_from_the_given_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, str | None]] = []

    def setlocale(category: int, value: str | None = None) -> str:
        calls.append((category, value))
        return "C"

    monkeypatch.setattr(locale, "setlocale", setlocale)
    monkeypatch.setenv("LANG", "de_DE.UTF-8")  # the process's own: not the run's

    assert cli.main(["--version"], env={"LANG": "en_US.UTF-8", "LC_COLLATE": "", "PATH": "/bin"}) == 0
    assert calls[0] == (locale.LC_COLLATE, "en_US.UTF-8")


@pytest.mark.parametrize(
    ("env", "name"),
    [
        ({"LC_ALL": "C", "LC_COLLATE": "en_US.UTF-8", "LANG": "en_US.UTF-8"}, "C"),
        ({"LC_COLLATE": "C.UTF-8", "LANG": "en_US.UTF-8"}, "C.UTF-8"),
        ({"LANG": "en_US.UTF-8"}, "en_US.UTF-8"),
        ({"LC_ALL": "", "LANG": ""}, "C"),
        ({}, "C"),
    ],
)
def test_collation_name_follows_posix_precedence(env: dict[str, str], name: str) -> None:
    # LC_ALL, then LC_COLLATE, then LANG; an empty value counts as unset; nothing set is the C locale
    assert cli.collation_name(env) == name


def test_main_keeps_the_c_collation_when_the_given_locale_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str | None] = []

    def setlocale(category: int, value: str | None = None) -> str:
        calls.append(value)
        if value != "C":
            raise locale.Error("unsupported locale setting")
        return "C"

    monkeypatch.setattr(locale, "setlocale", setlocale)

    assert cli.main(["--version"], env={"LANG": "xx_XX.nope"}) == 0
    assert calls == ["xx_XX.nope", "C"]


def test_list_reads_nothing_from_the_ports(capsys: pytest.CaptureFixture[str]) -> None:
    def factory(_: Settings) -> cli.Ports:
        raise AssertionError("list builds no adapters")

    assert cli.main(["list"], env={"PATH": "/nonexistent"}, ports=factory) == 0
    assert capsys.readouterr().out.startswith("  MODEL ")


def test_real_ports_are_the_real_adapters() -> None:
    ports = cli.real_ports(settings())
    assert isinstance(ports.commands, SubprocessCommands)
    assert isinstance(ports.files, LocalFiles)
    assert isinstance(ports.http, UrllibHttp)
    assert isinstance(ports.clock, SystemClock)
    assert isinstance(ports.console, TerminalConsole)
    assert isinstance(ports.processes, LinuxProcesses)


def test_real_commands_get_the_runs_own_environment(tmp_path: Path) -> None:
    run = Settings.from_env({"SPARK_LLM_HOME": str(tmp_path), "PATH": os.environ["PATH"], "PARITY_X": "1"}, yes=False,
                            dry_run=False)  # fmt: skip
    result = cli.real_ports(run).commands.query(["env"])
    assert "PARITY_X=1" in result.stdout.splitlines()


def test_for_run_wraps_commands_and_files_under_dry_run_only() -> None:
    base = fake_ports()
    assert cli.for_run(settings(), base) is base
    dry = cli.for_run(settings(dry_run=True), base)
    assert isinstance(dry.commands, DryRunCommands)
    assert isinstance(dry.files, DryRunFiles)
    assert (dry.http, dry.clock, dry.console, dry.processes) == (base.http, base.clock, base.console, base.processes)


def test_real_processes_know_the_dry_run() -> None:
    dry = cli.real_ports(settings(dry_run=True)).processes
    assert isinstance(dry, LinuxProcesses)
    assert dry._dry_run is True
