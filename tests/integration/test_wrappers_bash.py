"""The wrappers' cases (tests/unit/wrapper_cases.py) by /bin/bash: on the Spark, where the gate runs this tier and the
wrappers run for real, that is the oracle's bash 5.2, where the unit tier only ever runs the Mac's 3.2. Each case runs
a wrapper with a stub uv in its own temporary folder (HOME and SPARK_LLM_HOME there too) and the oracle's parser on
the same argv: nothing runs the package's commands or the oracle's actions. One more test runs a wrapper with the real
uv, which opens the package's menu on a temporary state folder and is interrupted at its prompt (ruling R27-5)."""

import contextlib
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.unit import wrapper_cases as cases

BASH = "/bin/bash"


@pytest.mark.parametrize(("argv", "expected"), cases.SPARK_ROWS, ids=lambda value: shlex.join(value or ["<help>"]))
def test_wrapper_maps_every_header_flag_with_this_bash(
    argv: list[str], expected: list[str] | None, tmp_path: Path
) -> None:
    cases.check_spark_row(argv, expected, tmp_path, BASH)


@pytest.mark.parametrize(("argv", "expected"), cases.AIDER_ROWS, ids=lambda value: shlex.join(value))
def test_wrapper_maps_every_aider_header_flag_with_this_bash(
    argv: list[str], expected: list[str], tmp_path: Path
) -> None:
    cases.check_aider_row(argv, expected, tmp_path, BASH)


@pytest.mark.parametrize("argv", cases.SPARK_ARGVS, ids=lambda value: shlex.join(value) or "<empty word>")
def test_wrapper_error_cases_match_oracle_with_this_bash(argv: list[str], tmp_path: Path) -> None:
    cases.check_spark_argv(argv, tmp_path, BASH)


@pytest.mark.parametrize("argv", cases.AIDER_USAGE, ids=lambda value: shlex.join(value) or "<none>")
def test_aider_wrapper_answers_with_the_oracles_usage_with_this_bash(argv: list[str], tmp_path: Path) -> None:
    cases.check_aider_usage(argv, tmp_path, BASH)


def test_wrapper_without_uv_with_this_bash(tmp_path: Path) -> None:
    cases.check_without_uv(tmp_path, BASH)


@pytest.mark.parametrize(("wrapper", "argv"), cases.WRAPPED, ids=lambda value: getattr(value, "name", ""))
@pytest.mark.parametrize(("stub", "expected"), cases.UV_ENDS, ids=lambda value: str(value))
def test_wrapper_ends_by_sigint_when_uv_ends_with_130_with_this_bash(
    wrapper: Path, argv: list[str], stub: str, expected: int, tmp_path: Path
) -> None:
    cases.check_uv_end(wrapper, argv, stub, expected, tmp_path, BASH)


@pytest.mark.parametrize(("wrapper", "argv"), cases.WRAPPED, ids=lambda value: getattr(value, "name", ""))
@pytest.mark.parametrize(("stub", "expected"), cases.CTRL_C, ids=lambda value: str(value))
def test_ctrl_c_leaves_the_wrapper_waiting_for_uv_with_this_bash(
    wrapper: Path, argv: list[str], stub: str, expected: int, tmp_path: Path
) -> None:
    cases.check_ctrl_c(wrapper, argv, stub, expected, tmp_path, BASH)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="uv on macOS can fail its own Ctrl-C handling (getpgid of a child that just exited: ESRCH, status 2)",
)
def test_ctrl_c_through_the_real_uv_ends_the_wrapper_by_sigint(tmp_path: Path) -> None:
    # The whole chain as on the Spark: the wrapper runs the real uv (the one running these tests), which runs the
    # package's menu on an empty temporary state folder; Ctrl-C at its prompt (SIGINT to the whole process group) ends
    # spark-llm by SIGINT, uv with 130, and the wrapper by SIGINT, as the Bash tool's menu ended
    uv = os.environ.get("UV") or shutil.which("uv")
    assert uv is not None, "no uv: the gate runs this tier through uv run"
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "uv").symlink_to(uv)
    ports = {name: str(free_port()) for name in ("PORT", "VG_PORT", "SG_PORT")}
    assert not set(ports.values()) & {"8000", "8001", "8002"}
    env = {**os.environ, "PATH": os.pathsep.join([str(tools), os.environ.get("PATH", "")]),
           "SPARK_LLM_HOME": str(tmp_path / "state"), **ports}  # fmt: skip

    process = subprocess.Popen([BASH, str(cases.SPARK)], env=env, cwd=tmp_path, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, process_group=0,
                               preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))  # fmt: skip
    try:
        assert process.stdout is not None and process.stderr is not None
        os.set_blocking(process.stdout.fileno(), False)
        shown, deadline = b"", time.monotonic() + 120
        while b"q) Quit" not in shown:
            assert process.poll() is None, f"the menu ended by itself: {process.returncode}"
            assert time.monotonic() < deadline, "the menu never showed"
            shown += process.stdout.read() or b""
            time.sleep(0.05)
        time.sleep(0.5)  # at its prompt, reading the pipe
        os.killpg(process.pid, signal.SIGINT)
        status = process.wait(timeout=60)
        errors = process.stderr.read()
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)  # this run's own group, whatever is left of it
        process.wait()

    assert (status, errors) == (-signal.SIGINT, b"")
