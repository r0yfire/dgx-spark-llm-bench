"""spark-llm.sh and aider-polyglot.sh at the repository's root: wrappers that read the old flags exactly as the oracle's
parsers do (tests/oracle/spark-llm.sh, aider-polyglot.sh), then run the package's command for them from this checkout
(`uv run --frozen --project <repo> spark-llm ...`), ending by SIGINT when uv ends with 130 (ruling R27-5). Each runs
with a stub uv on PATH (wrapper_cases.py), by the first bash on PATH; tests/integration/test_wrappers_bash.py runs the
same cases by the Spark's bash 5.2, and one with the real uv. What a wrapper runs is fed to the real command line's
parser too (cli.main, its dispatch replaced), and checked against the state the oracle's parser leaves for the same
argv."""

import argparse
import os
import shlex
from collections.abc import Sequence
from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.benchmarks.cybench.plugin import CHECKOUT_SCRIPT
from tests.unit import wrapper_cases as cases
from tests.unit.oracle_shell import BASH
from tests.unit.test_cybench_benchmark import containers, cybench, running

ENV = {"HOME": "/home/ada", "SPARK_LLM_HOME": "/home/ada/spark-llm", "PATH": "/usr/bin"}


def parsed(
    argv: Sequence[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> argparse.Namespace:
    """`argv` through cli.main as the package's own command line, up to its dispatch (which runs nothing here): the
    namespace its parser made. A usage error fails."""
    seen: list[argparse.Namespace] = []

    def dispatch(args: argparse.Namespace) -> int:
        seen.append(args)
        return 0

    def no_ports(_settings: object) -> cli.Ports:
        raise AssertionError("parsing builds no adapters")

    monkeypatch.setattr(cli, "_dispatch", dispatch)
    status = cli.main(list(argv), env=ENV, ports=no_ports)
    assert (status, capsys.readouterr()) == (0, ("", "")), argv
    assert len(seen) == 1
    return seen[0]


def expected_args(state: dict[str, str]) -> dict[str, object]:
    """What the package's parser must make of the wrapper's command for the oracle parser's state: its dispatch's
    action with the value as that dispatch passes it (`cybench_run "${ARG1:-10}"`, `speed speed "$ARG1"`, an empty
    engine read as none)."""
    action, value, engine = state["ACTION"], state["ARG1"], state["ENGINE"]
    common = {"yes": state["YES"] == "1", "dry_run": state["DRY"] == "1"}
    by_action: dict[str, dict[str, object]] = {
        "": {"command": None},
        "--list": {"command": "list"},
        "--install": {"command": "install", "model": value, "engine": engine or None},
        "--start": {"command": "start", "model": value, "engine": engine or None},
        "--stop": {"command": "stop"},
        "--status": {"command": "status"},
        "--speed": {"command": "speed", "cases": value or None},
        "--parity": {"command": "parity"},
        "--cybench-setup": {"command": "cybench", "action": "setup"},
        "--cybench-run": {"command": "cybench", "action": "run", "n": value or "10"},
        "--cybench-summary": {"command": "cybench", "action": "summary", "folder": value},
        "--cleanup": {"command": "cleanup", "level": value or None},
    }
    return {**common, **by_action[action]}


# ---------------------------------------------------------------- the flags


def test_the_tables_cover_every_flag_of_both_oracle_headers() -> None:
    used = {word for argv, _ in [*cases.SPARK_ROWS, *cases.AIDER_ROWS] for word in argv}
    assert cases.header_flags() == {
        "--list", "--install", "--engine", "--start", "--stop", "--status", "--speed", "--parity", "--cybench-setup",
        "--cybench-run", "--cybench-summary", "--cleanup", "--yes", "--dry-run", "-h",
        "--setup", "--run", "--toolchains", "--stats",
    }  # fmt: skip
    assert cases.header_flags() - used == set()
    assert "-y" in used


@pytest.mark.parametrize(("argv", "expected"), cases.SPARK_ROWS, ids=lambda value: shlex.join(value or ["<help>"]))
def test_wrapper_maps_every_header_flag(argv: list[str], expected: list[str] | None, tmp_path: Path) -> None:
    cases.check_spark_row(argv, expected, tmp_path, BASH)


@pytest.mark.parametrize(("argv", "expected"), cases.AIDER_ROWS, ids=lambda value: shlex.join(value))
def test_wrapper_maps_every_aider_header_flag(argv: list[str], expected: list[str], tmp_path: Path) -> None:
    cases.check_aider_row(argv, expected, tmp_path, BASH)


@pytest.mark.parametrize("argv", [argv for argv, expected in cases.SPARK_ROWS if expected is not cases.HELP],
                         ids=shlex.join)  # fmt: skip
def test_the_wrappers_command_is_what_the_real_command_line_reads_for_the_oracles_parse(
    argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Not only the stub's echo: the words the wrapper runs, parsed by cli.main's own parser, are the action and the
    # values the oracle's parser took from the same argv, as its dispatch passes them on
    state = cases.oracle_parse(argv, bash=BASH).state
    assert state is not None
    ran = cases.run_wrapper(cases.SPARK, argv, tmp_path, bash=BASH)
    assert ran.uv is not None and ran.uv[: len(cases.UV_PREFIX)] == cases.UV_PREFIX

    args = parsed(ran.uv[len(cases.UV_PREFIX) :], monkeypatch, capsys)

    expected = expected_args(state)
    assert {name: getattr(args, name, None) for name in expected} == expected


@pytest.mark.parametrize(("argv", "_expected"), cases.AIDER_ROWS, ids=lambda value: shlex.join(value))
def test_the_aider_wrappers_command_is_what_the_real_command_line_reads(
    argv: list[str], _expected: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    # aider-polyglot.sh's parser: `case "${1:-}"`, the value its second word (`run "${2:-}"`, `d=${2:-}`), empty
    # meaning none
    ran = cases.run_wrapper(cases.AIDER, argv, tmp_path, bash=BASH)
    assert ran.uv is not None

    args = parsed(ran.uv[len(cases.UV_PREFIX) :], monkeypatch, capsys)

    action, value = argv[0].removeprefix("--"), (argv[1] if len(argv) > 1 else "") or None
    values = {"run": {"n": value}, "stats": {"folder": value}}.get(action, {})
    assert (args.command, args.action) == ("aider", action)
    assert {name: getattr(args, name) for name in values} == values


# ---------------------------------------------------------------- the oracles' own errors


@pytest.mark.parametrize("argv", cases.SPARK_ARGVS, ids=lambda value: shlex.join(value) or "<empty word>")
def test_wrapper_error_cases_match_oracle(argv: list[str], tmp_path: Path) -> None:
    # `error: <message>` and status 1, the oracle's die (Checkpoint 1, F8: the package's own usage errors stay 2)
    cases.check_spark_argv(argv, tmp_path, BASH)


def test_the_error_cases_cover_every_message_of_the_oracles_parser(tmp_path: Path) -> None:
    assert cases.oracle_dies() == [
        "--engine needs a value", "unknown option $1", "--engine goes with --install or --start only"
    ]  # fmt: skip
    seen = {cases.oracle_parse(argv, bash=BASH).stderr for argv in cases.SPARK_ARGVS}
    for message in cases.oracle_dies():
        assert any(text.startswith(f"error: {message.removesuffix('$1')}") for text in seen), message


@pytest.mark.parametrize("argv", cases.AIDER_USAGE, ids=lambda value: shlex.join(value) or "<none>")
def test_aider_wrapper_answers_with_the_oracles_usage(argv: list[str], tmp_path: Path) -> None:
    cases.check_aider_usage(argv, tmp_path, BASH)


def test_the_wrappers_help_keeps_the_key_note_and_points_at_the_package(tmp_path: Path) -> None:
    # It leaves out the oracle's engine table, listed (review of Task 27, F3): `--list` and the README name the
    # engines, which the next phase adds to; the API key note stays, and nothing points at a file the root lacks
    ran = cases.run_wrapper(cases.SPARK, ["-h"], tmp_path, bash=BASH)

    assert "speedtest.py" not in ran.stdout
    assert "(bearer key required on every inference route; checked at each start)" in ran.stdout
    from tests.parity import compare

    listed = {item["id"]: item for item in compare.differences()}["wrapper-help"]
    assert not listed["tolerates"]


# ---------------------------------------------------------------- uv


def test_wrapper_without_uv(tmp_path: Path) -> None:
    cases.check_without_uv(tmp_path, BASH)


def test_the_wrappers_run_as_programs(tmp_path: Path) -> None:
    # by their own `#!/usr/bin/env bash`, with their executable bits
    for wrapper in (cases.SPARK, cases.AIDER):
        assert os.access(wrapper, os.X_OK), wrapper
    assert cases.run_wrapper(cases.SPARK, ["--status"], tmp_path, bash=None).uv == [*cases.UV_PREFIX, "status"]
    assert cases.run_wrapper(cases.AIDER, ["--stats"], tmp_path, bash=None).uv == [*cases.UV_PREFIX, "aider", "stats"]


def test_the_wrapper_runs_uv_in_the_callers_folder_with_its_environment_and_status(tmp_path: Path) -> None:
    # `uv run --project` keeps the caller's folder (a relative results folder or AIDER_SUBSET is read from there), the
    # environment goes through untouched, and uv's status other than 130 is the wrapper's
    caller = tmp_path / "caller"
    caller.mkdir()
    env = {"PORT": "8100", "WRAPPER_UV_STATUS": "7"}

    ran = cases.run_wrapper(cases.SPARK, ["--cybench-summary", "results/run"], tmp_path, bash=BASH, env=env, cwd=caller)

    assert (ran.status, ran.cwd, ran.port) == (7, str(caller), "8100")
    assert ran.uv == [*cases.UV_PREFIX, "cybench", "summary", "results/run"]
    aider = cases.run_wrapper(cases.AIDER, ["--run"], tmp_path, bash=BASH, env=env, cwd=caller)
    assert (aider.status, aider.cwd, aider.port) == (7, str(caller), "8100")


# ---------------------------------------------------------------- what other code prints of them


def test_the_cybench_summary_line_runs_through_the_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A Cybench run ends `(summarize with: <checkout>/spark-llm.sh --cybench-summary <run>)` from a checkout
    # (differences.toml, cybench-summary-command): that command, run as printed, summarizes that run
    m = running()
    m.files.add_file(CHECKOUT_SCRIPT, "#!/bin/bash\n")
    containers(m, "\n", "\n")
    out = cybench(m).run(["1"])
    line = m.console.texts("say")[-1]
    command = line.partition("(summarize with: ")[2].removesuffix(")")

    script, *argv = shlex.split(command)

    assert Path(script) == cases.SPARK
    ran = cases.run_wrapper(Path(script), argv, tmp_path, bash=BASH)
    assert ran.uv == [*cases.UV_PREFIX, "cybench", "summary", str(out)]
    args = parsed(ran.uv[len(cases.UV_PREFIX) :], monkeypatch, capsys)
    assert (args.command, args.action, args.folder) == ("cybench", "summary", str(out))


# ---------------------------------------------------------------- the repository's root


def test_the_tools_now_in_the_package_are_gone_from_the_root() -> None:
    # auth-proxy.py, speedtest.py and aider-subset-60.txt live in the package (its byte copies); the oracle keeps its
    # own in tests/oracle/, and the root keeps only the two wrappers
    for name in ("auth-proxy.py", "speedtest.py", "aider-subset-60.txt"):
        assert not (cases.REPO / name).exists(), name
        assert (cases.REPO / "tests" / "oracle" / name).is_file(), name
    for wrapper in (cases.SPARK, cases.AIDER):
        assert cases.UV_LINE in wrapper.read_text(), wrapper


# ---------------------------------------------------------------- Ctrl-C (ruling R27-5)


@pytest.mark.parametrize(("wrapper", "argv"), cases.WRAPPED, ids=lambda value: getattr(value, "name", ""))
@pytest.mark.parametrize(("stub", "expected"), cases.UV_ENDS, ids=lambda value: str(value))
def test_wrapper_ends_by_sigint_when_uv_ends_with_130_and_passes_on_any_other_status(
    wrapper: Path, argv: list[str], stub: str, expected: int, tmp_path: Path
) -> None:
    # uv ends with 130, not by the signal, when spark-llm dies of SIGINT: the wrapper ends by SIGINT then, so a calling
    # shell sees what it saw for the Bash tool (a loop stops); a uv that dies of SIGINT itself reads as 130 too
    cases.check_uv_end(wrapper, argv, stub, expected, tmp_path, BASH)


@pytest.mark.parametrize(("wrapper", "argv"), cases.WRAPPED, ids=lambda value: getattr(value, "name", ""))
@pytest.mark.parametrize(("stub", "expected"), cases.CTRL_C, ids=lambda value: str(value))
def test_ctrl_c_leaves_the_wrapper_waiting_for_uv_then_ends_it_as_uv_ended(
    wrapper: Path, argv: list[str], stub: str, expected: int, tmp_path: Path
) -> None:
    # The terminal's SIGINT reaches the wrapper's bash with uv; bash waits for uv (it acts on the signal only once its
    # child has ended, and only when the child died of it), so uv and spark-llm finish their cleanup first
    cases.check_ctrl_c(wrapper, argv, stub, expected, tmp_path, BASH)
