"""Smoke tests for the command line entry point and its error contract."""

import argparse
import locale
import re
import runpy
import sys

import pytest

from spark_llm import __version__, cli
from spark_llm.errors import CommandFailed, SparkLlmError, UsageError


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out == f"spark-llm {__version__}\n"


def test_unknown_command_is_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["no-such-command"]) == 2
    assert "no-such-command" in capsys.readouterr().err


def test_spark_llm_error_prints_error_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(_args: object) -> int:
        raise SparkLlmError("unknown model 'x' (see --list)")

    monkeypatch.setattr(cli, "_dispatch", fail)
    assert cli.main([]) == 1
    captured = capsys.readouterr()
    assert captured.err == "error: unknown model 'x' (see --list)\n"
    assert captured.out == ""


def test_usage_error_exits_2(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def fail(_args: object) -> int:
        raise UsageError("--engine goes with --install or --start only")

    monkeypatch.setattr(cli, "_dispatch", fail)
    assert cli.main([]) == 2
    assert capsys.readouterr().err == "error: --engine goes with --install or --start only\n"


def test_command_failed_keeps_its_details() -> None:
    error = CommandFailed(["docker", "pull", "img"], 125, "denied")
    assert isinstance(error, SparkLlmError)
    assert (error.argv, error.returncode, error.stderr) == (["docker", "pull", "img"], 125, "denied")
    assert error.exit_code == 1
    assert str(error) == "command failed with exit status 125: docker pull img"


def test_command_failed_says_whether_its_stderr_was_shown() -> None:
    # From a query's result: captured, nobody saw it. From run: already where Bash sends it.
    assert CommandFailed(["docker", "pull", "img"], 1, "denied\n").shown is False
    assert CommandFailed(["nope"], 127, "nope: command not found\n", shown=True).shown is True


# The design's command line (design.md, Command line): each command, and the commands under it.
COMMANDS = {
    (): ["list", "install", "start", "stop", "status", "speed", "parity", "cybench", "aider", "cleanup", "pins"],
    ("cybench",): ["setup", "run", "summary"],
    ("aider",): ["setup", "run", "toolchains", "stats"],
    ("pins",): ["check"],
}


def test_help_lists_every_command(capsys: pytest.CaptureFixture[str]) -> None:
    # every command of the design's command line, in each listing, and no other; with no command, the menu
    # (test_no_command_is_usage_error, Task 1's placeholder, is gone: test_cli_menu.test_no_command_opens_the_menu)
    for parents, names in COMMANDS.items():
        assert cli.main([*parents, "--help"], env={}) == 0
        shown = capsys.readouterr().out
        assert sorted(re.findall(r"^    (\S+)", shown, re.MULTILINE)) == sorted(names), parents
        if not parents:
            assert "With no command, it opens the interactive menu" in " ".join(shown.split())


def test_module_entry_point_prints_version(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["spark-llm", "--version"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("spark_llm", run_name="__main__")
    assert (exit_info.value.code, capsys.readouterr().out) == (0, f"spark-llm {__version__}\n")


def test_dispatch_runs_the_command_handler() -> None:
    assert cli._dispatch(argparse.Namespace(handler=lambda _args: 7)) == 7


def test_main_takes_the_collation_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bash sorts a glob's expansions with the locale's collation (LC_COLLATE); glob_sort_key follows the process's.
    calls: list[tuple[int, str | None]] = []

    def setlocale(category: int, value: str | None = None) -> str:
        calls.append((category, value))
        return "C"

    monkeypatch.setattr(locale, "setlocale", setlocale)

    assert cli.main(["--version"]) == 0
    assert calls[0] == (locale.LC_COLLATE, "")


def test_main_keeps_the_c_collation_when_the_locale_is_missing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def setlocale(category: int, value: str | None = None) -> str:
        raise locale.Error("unsupported locale setting")

    monkeypatch.setattr(locale, "setlocale", setlocale)

    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out == f"spark-llm {__version__}\n"
