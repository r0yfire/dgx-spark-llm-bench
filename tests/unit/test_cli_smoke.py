"""Smoke tests for the command line entry point, its error contract and the test markers."""

import argparse
import runpy
import sys
from pathlib import Path

import pytest

from spark_llm import __version__, cli
from spark_llm.errors import CommandFailed, SparkLlmError, UsageError

CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"

SPARK_TEST_FILE = """
import pytest

@pytest.mark.spark
def test_on_the_spark():
    pass
"""


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out == f"spark-llm {__version__}\n"


def test_unknown_command_is_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["no-such-command"]) == 2
    assert "no-such-command" in capsys.readouterr().err


def test_no_command_is_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 2
    assert capsys.readouterr().err.startswith("error: ")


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


def test_spark_marker_skips_without_env(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPARK_LLM_SPARK_TESTS", raising=False)
    pytester.makeconftest(CONFTEST.read_text())
    pytester.makeini("[pytest]\nmarkers =\n    spark: needs the Spark\n")
    pytester.makepyfile(test_needs_spark=SPARK_TEST_FILE)
    pytester.runpytest("-m", "spark").assert_outcomes(skipped=1)


def test_spark_marker_runs_with_env(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARK_LLM_SPARK_TESTS", "1")
    pytester.makeconftest(CONFTEST.read_text())
    pytester.makeini("[pytest]\nmarkers =\n    spark: needs the Spark\n")
    pytester.makepyfile(test_needs_spark=SPARK_TEST_FILE)
    pytester.runpytest("-m", "spark").assert_outcomes(passed=1)


def test_module_entry_point_prints_version(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["spark-llm", "--version"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("spark_llm", run_name="__main__")
    assert (exit_info.value.code, capsys.readouterr().out) == (0, f"spark-llm {__version__}\n")


def test_dispatch_runs_the_command_handler() -> None:
    assert cli._dispatch(argparse.Namespace(handler=lambda _args: 7)) == 7
