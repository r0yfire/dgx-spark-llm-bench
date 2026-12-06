"""Ctrl-C while SubprocessCommands runs a program: the program finishes handling it before the run ends, as Bash `run`
waits for it (review of Task 4, F1; ruling R11-3), so an interrupted `hf download` or `docker` cleans up.

The terminal's Ctrl-C sends SIGINT to its whole foreground process group. Each test starts a runner (a Python process
that calls the adapter) in a session of its own, so the test can send SIGINT to that group exactly as the terminal
would, and nothing else of the machine is signaled. The runner's program is a real child that traps SIGINT, counts
the ones it gets, takes a second to clean up and writes a marker on its way out. Afterwards only the processes this
test started are killed, by the IDs they wrote: never pkill or pgrep.
"""

import contextlib
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import pytest

from tests.integration.test_adapters import PYTHON, wait_for

# The program: SIGINT trapped and counted; once one came, a second of cleanup (a second SIGINT in it is counted too),
# then the marker and exit 130, the status a shell gives a program it interrupted.
CHILD = r"""
import os, signal, sys, time
ready, marker = sys.argv[1], sys.argv[2]
got = []
signal.signal(signal.SIGINT, lambda signum, frame: got.append(signum))
with open(ready + ".new", "w") as f:
    f.write(str(os.getpid()))
os.replace(ready + ".new", ready)
while not got:
    time.sleep(0.02)
time.sleep(1.0)
with open(marker, "w") as f:
    f.write(f"cleaned up after {len(got)} SIGINT\n")
sys.exit(130)
"""

# The runner: the adapter's run, query, or query with a timeout (whose program runs in a process group of its own, as
# timeout(1) runs it), and a report of how the call ended and whether the program had cleaned up by then.
RUNNER = r"""
import signal, sys
from pathlib import Path
from spark_llm.adapters import SubprocessCommands
from spark_llm.environment import Environment
signal.signal(signal.SIGINT, signal.default_int_handler)
mode, child, ready, marker, report = sys.argv[1:6]
commands = SubprocessCommands(Environment({"PATH": "/usr/bin:/bin"}))
argv = [sys.executable, "-c", child, ready, marker]
try:
    if mode == "run":
        commands.run(argv, check=False)
    elif mode == "run-timeout":  # timeout(1) moves itself and the program into a process group of their own
        commands.run(["timeout", "60", *argv], check=False)
    elif mode == "query":
        commands.query(argv)
    else:
        commands.query(argv, timeout=60)
except KeyboardInterrupt:
    Path(report).write_text(f"KeyboardInterrupt, the program cleaned up first: {Path(marker).exists()}")
    raise
Path(report).write_text("returned without an interrupt")
"""

# The reference: the same program under Bash's `run` (spark-llm.sh 193-197), interrupted the same way.
BASH_RUN = 'run(){ "$@"; }; run "$@"; printf "bash went on, status %s" "$?" > "$REPORT"'


def _kill_left(runner: subprocess.Popen[bytes], ready: Path) -> None:
    """Afterwards: what this test started, by the IDs it holds (the runner's session) or was told (the program)."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(runner.pid, signal.SIGKILL)
    if ready.exists():
        with contextlib.suppress(ProcessLookupError, ValueError):
            os.kill(int(ready.read_text()), signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        runner.wait(timeout=10)


def _interrupt(argv: list[str], tmp_path: Path, env: dict[str, str] | None = None) -> int:
    """Start `argv` in a session of its own, wait until its program traps SIGINT, then Ctrl-C it as the terminal does
    (SIGINT to the whole group); its exit status."""
    ready = tmp_path / "ready"
    runner = subprocess.Popen(argv, start_new_session=True, env=env)
    try:
        assert wait_for(ready.exists, 30), "the program never started"
        os.killpg(runner.pid, signal.SIGINT)
        return runner.wait(timeout=30)
    finally:
        _kill_left(runner, ready)


@pytest.mark.parametrize("mode", ["run", "query", "timed-query"])
def test_ctrl_c_lets_the_program_clean_up_before_the_run_ends(tmp_path: Path, mode: str) -> None:
    ready, marker, report = tmp_path / "ready", tmp_path / "marker", tmp_path / "report"
    argv = [PYTHON, "-c", RUNNER, mode, CHILD, str(ready), str(marker), str(report)]

    status = _interrupt(argv, tmp_path)

    # One SIGINT: a program in the run's own group got the terminal's (and no second one from the adapter, which
    # would cut its cleanup short); a timed query's program, in a group of its own, got the one the adapter forwards.
    assert marker.read_text() == "cleaned up after 1 SIGINT\n"
    assert report.read_text() == "KeyboardInterrupt, the program cleaned up first: True"
    assert status == -signal.SIGINT  # the interrupt goes on: Python ends on SIGINT, which a shell shows as 130


def test_ctrl_c_reaches_a_program_that_runs_in_its_own_process_group_at_once(tmp_path: Path) -> None:
    # `run timeout 60 <program>` (Cybench's run_task.sh under CYBENCH_TASK_TIMEOUT): timeout(1) puts itself and the
    # program in a process group of their own, which the terminal's Ctrl-C never reaches. The adapter sends the
    # SIGINT on to that group, so the program cleans up and the run ends now, not when the time limit is up (the runner
    # is waited for 30 s at most: _interrupt; checkpoint 5, F5). timeout relays the SIGINT to the program too, so it may
    # count more than one.
    ready, marker, report = tmp_path / "ready", tmp_path / "marker", tmp_path / "report"
    argv = [PYTHON, "-c", RUNNER, "run-timeout", CHILD, str(ready), str(marker), str(report)]

    started = time.monotonic()
    status = _interrupt(argv, tmp_path)

    assert time.monotonic() - started < 30
    assert re.fullmatch(r"cleaned up after \d SIGINT\n", marker.read_text())
    assert report.read_text() == "KeyboardInterrupt, the program cleaned up first: True"
    assert status == -signal.SIGINT


def test_bash_run_waits_the_same_way(tmp_path: Path) -> None:
    # The oracle's mechanism: bash waits for its foreground program to handle the SIGINT, and goes on with its status.
    ready, marker, report = tmp_path / "ready", tmp_path / "marker", tmp_path / "report"
    argv = ["bash", "-c", BASH_RUN, "bash", PYTHON, "-c", CHILD, str(ready), str(marker)]

    _interrupt(argv, tmp_path, env={"PATH": os.environ["PATH"], "REPORT": str(report)})

    assert marker.read_text() == "cleaned up after 1 SIGINT\n"
    assert report.read_text() == "bash went on, status 130"


# A program that ignores SIGTERM and SIGINT (it notes the SIGTERM), so only a SIGKILL ends it, and the runner that runs
# it as a timed query (timeout 1: the SIGTERM at 1 s, the SIGKILL 5 s later, as `timeout -k 5 1` sends them)
STUBBORN = r"""
import os, signal, sys, time
ready, termed = sys.argv[1], sys.argv[2]
signal.signal(signal.SIGTERM, lambda signum, frame: open(termed, "w").close())
signal.signal(signal.SIGINT, signal.SIG_IGN)
with open(ready + ".new", "w") as f:
    f.write(str(os.getpid()))
os.replace(ready + ".new", ready)
time.sleep(60)
"""

TIMED_RUNNER = r"""
import signal, sys
from spark_llm.adapters import SubprocessCommands
from spark_llm.environment import Environment
signal.signal(signal.SIGINT, signal.default_int_handler)
child, ready, termed = sys.argv[1:4]
commands = SubprocessCommands(Environment({"PATH": "/usr/bin:/bin"}))
commands.query([sys.executable, "-c", child, ready, termed], timeout=1)
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_ctrl_c_in_a_timed_querys_kill_grace_still_kills_the_program(tmp_path: Path) -> None:
    # review of Task 11, F3 (pins check's `git ls-remote` is the first timed query): Ctrl-C after the SIGTERM, inside
    # the 5 s before the SIGKILL, still ends a program that ignores SIGTERM, as GNU timeout keeps its SIGKILL alarm
    # through a Ctrl-C; the run ends by the interrupt once it has
    ready, termed = tmp_path / "ready", tmp_path / "termed"
    runner = subprocess.Popen([PYTHON, "-c", TIMED_RUNNER, STUBBORN, str(ready), str(termed)], start_new_session=True)
    try:
        assert wait_for(termed.exists, 30), "the program never got its SIGTERM"
        pid = int(ready.read_text())
        os.killpg(runner.pid, signal.SIGINT)  # the terminal's Ctrl-C, inside the kill grace

        status = runner.wait(timeout=30)

        assert status == -signal.SIGINT
        assert wait_for(lambda: not _alive(pid), 2), "the program outlived the run that started it"
    finally:
        _kill_left(runner, ready)
