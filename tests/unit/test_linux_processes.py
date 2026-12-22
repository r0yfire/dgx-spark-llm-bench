"""LinuxProcesses without Linux: native_pid and native_stop driven on MemoryFiles and FakeCommands (/proc, the PID
file, pgrep and pkill are stand-ins), and launch's folder checks, which refuse before anything starts. The tests that
need /proc, setsid, pgrep and ss are in tests/integration/test_adapters/test_processes.py."""

import contextlib
import os
import signal
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from spark_llm.adapters import LinuxProcesses, LocalFiles, SubprocessCommands, SystemClock
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from tests.fakes import ConsoleLine, FakeClock, FakeCommands, FakeConsole
from tests.unit.oracle_shell import call, run_oracle
from tests.unit.test_dry_run import (
    MARKER,
    PID_FILE,
    SERVER,
    machine,
    proc_stat,
    running_server,
    seed_process,
    stale_server,
)

PATH_ONLY = Environment({"PATH": os.environ["PATH"]})

# ---------------------------------------------------------------- launch: the folders, checked before anything starts


@pytest.fixture
def marker() -> Iterator[str]:
    """A fresh marker for a dummy server's argv; afterwards the processes holding it (found in /proc, on Linux) are
    killed, should a broken check have let one start."""
    mark = f"spark-llm-test-{uuid.uuid4().hex}"
    yield mark
    for pid in pids_with(mark):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def pids_with(mark: str) -> list[int]:
    found = []
    for entry in Path("/proc").iterdir() if Path("/proc/self/stat").exists() else []:
        with contextlib.suppress(OSError):
            if entry.name.isdigit() and mark.encode() in (entry / "cmdline").read_bytes():
                found.append(int(entry.name))
    return found


def test_launch_refuses_a_missing_folder_before_starting(tmp_path: Path, marker: str) -> None:
    processes = LinuxProcesses(SubprocessCommands(PATH_ONLY), LocalFiles(), SystemClock(), FakeConsole(), dry_run=False)
    home = tmp_path
    (home / "logs").mkdir()
    (home / "logs" / "a-file").write_text("")
    sleeper = [sys.executable, "-c", "import time; time.sleep(300)", marker]
    for cwd, pid_file, log, error in (
        (home / "missing", home / ".d.pid", home / "logs" / "d.log", FileNotFoundError),
        (home / "logs" / "a-file", home / ".d.pid", home / "logs" / "d.log", NotADirectoryError),
        (None, home / "missing" / ".d.pid", home / "logs" / "d.log", FileNotFoundError),
        (None, home / ".d.pid", home / "no-logs" / "d.log", FileNotFoundError),
    ):
        with pytest.raises(error):
            processes.launch(sleeper, cwd=cwd, env=PATH_ONLY, pid_file=pid_file, log=log)

    assert not (home / ".d.pid").exists()
    assert not (home / "logs" / "d.log").exists()
    assert pids_with(marker) == []


# ---------------------------------------------------------------- native_pid, native_stop on stand-ins


@pytest.mark.parametrize(
    ("content", "found"),
    [
        ("4242 777\n", True),
        ("4242 777", True),  # no newline: read still sets the fields
        ("4242\n", True),  # no start time: the marker decides alone
        (" \t4242\t777  extra\n", True),  # read -r splits on blanks; the rest is ignored
        ("4242 777\n9999 1\n", True),  # only the first line counts
        ("4242 778\n", False),  # another start time: the PID was reused
        ("x4242 777\n", False),
        ("\n4242 777\n", False),  # an empty first line
        ("4243 777\n", False),  # no such process
        ("", False),
    ],
)
def test_pid_of_reads_the_pid_file_as_native_pid_does(content: str, found: bool) -> None:
    m = machine(dry_run=False)
    seed_process(m.files, 4242, 777, SERVER, comm="a) b")  # field 22 is counted after the last ") "
    m.files.write_text(PID_FILE, content)

    assert m.processes.pid_of(PID_FILE, MARKER) == (4242 if found else None)


def test_pid_of_matches_the_marker_in_the_arguments_joined_by_spaces() -> None:
    m = machine(dry_run=False)
    seed_process(m.files, 4242, 777, ["python3", "-I", "-u", "/x/auth-proxy.py", "--listen", "0.0.0.0:8000"])
    m.files.write_text(PID_FILE, "4242 777\n")

    assert m.processes.pid_of(PID_FILE, "auth-proxy.py --listen") == 4242
    assert m.processes.pid_of(PID_FILE, "--listen 0.0.0.0:8000 ") == 4242  # each argument ends with a NUL: a space
    assert m.processes.pid_of(PID_FILE, "auth-proxy.py  --listen") is None
    m.files.write_text(Path("/proc/4242/cmdline"), "")  # a zombie has no command line
    assert m.processes.pid_of(PID_FILE, "auth-proxy.py") is None
    m.files.remove(Path("/proc/4242/stat"))
    assert m.processes.pid_of(PID_FILE, "") is None


def test_stop_sends_sigkill_after_60_s_and_fails_15_s_later() -> None:
    m = machine(dry_run=False)
    seed_process(m.files, 4242, 777, SERVER)
    m.files.write_text(PID_FILE, "4242 777\n")
    m.commands.answer(["pkill", "-TERM", "-s", "4242"])
    m.commands.answer(["pkill", "-KILL", "-s", "4242"])
    m.commands.answer(["pgrep", "-s", "4242"], "4242\n", repeat=True)

    with pytest.raises(SparkLlmError) as raised:
        m.processes.stop(PID_FILE, "TensorFold", MARKER)

    assert str(raised.value) == "TensorFold (session 4242) is still running after SIGKILL: ps -o pid,args -s 4242"
    assert m.console.texts("say") == ["Stopping TensorFold", "TensorFold did not exit within 60 s; sending SIGKILL"]
    queries = [" ".join(call.argv) for call in m.commands.queries]
    pgrep = "pgrep -s 4242"
    assert queries == ["pkill -TERM -s 4242", *[pgrep] * 61, "pkill -KILL -s 4242", *[pgrep] * 16]
    assert m.clock.sleeps == [1] * 75
    assert m.files.exists(PID_FILE)  # die comes before rm -f


def test_stop_after_sigkill_removes_the_pid_file() -> None:
    m = machine(dry_run=False)
    seed_process(m.files, 4242, 777, SERVER)
    m.files.write_text(PID_FILE, "4242 777\n")
    m.commands.answer(["pkill", "-TERM", "-s", "4242"], returncode=1)  # pkill's status is ignored (|| true)
    m.commands.answer(["pkill", "-KILL", "-s", "4242"])
    for _ in range(61):
        m.commands.answer(["pgrep", "-s", "4242"], "4242\n")
    m.commands.answer(["pgrep", "-s", "4242"], returncode=1)

    m.processes.stop(PID_FILE, "TensorFold", MARKER)

    assert m.clock.sleeps == [1] * 60
    assert not m.files.exists(PID_FILE)
    assert m.commands.unused() == []


def test_stop_of_a_reused_pid_only_removes_the_pid_file() -> None:
    m = machine(dry_run=False)
    seed_process(m.files, 4242, 999, ["/usr/bin/other"])  # PID 4242 now names another process
    m.files.write_text(PID_FILE, "4242 777\n")

    m.processes.stop(PID_FILE, "TensorFold", MARKER)

    assert m.console.texts("say") == [f"TensorFold: not running (removing the stale PID file {PID_FILE})"]
    assert m.commands.calls == []  # /proc/4242 exists, so no pgrep; nothing signaled
    assert not m.files.exists(PID_FILE)


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_stop_keeps_the_pid_file_of_its_own_process_whose_command_line_misses_the_marker(dry_run: bool) -> None:
    # Checkpoint 3, F1: the PID file's START is the live process's, so the process is the one the file was written
    # for (here started with a relative home, `spark-llm/tensorfold/...`): not stale. Nothing is signaled or removed,
    # and the stop fails with what to do.
    m = machine(dry_run=dry_run)
    seed_process(m.files, 4242, 777, ["spark-llm/tensorfold/tensorfold-native", "serve"])
    m.files.write_text(PID_FILE, "4242 777\n")

    with pytest.raises(SparkLlmError) as raised:
        m.processes.stop(PID_FILE, "TensorFold", MARKER)

    assert str(raised.value) == (
        "TensorFold: PID 4242 is the process its PID file was written for, but its command line does not name "
        f"{MARKER}: left running; stop it by hand"
    )
    assert (m.console.lines, m.commands.calls, m.clock.sleeps) == ([], [], [])
    assert m.files.read_text(PID_FILE) == "4242 777\n"


def test_stop_of_a_zombie_under_its_pid_file_is_stale() -> None:
    # A server that exited and is not reaped yet (state Z) has an empty command line and is not running: its PID
    # file is stale, START or not, as in the oracle (only a live process keeps its PID file, checkpoint 3, F1).
    m = machine(dry_run=False)
    m.files.add_file(Path("/proc/4242/stat"), proc_stat(4242, 777).replace(") S ", ") Z "))
    m.files.add_file(Path("/proc/4242/cmdline"), "")
    m.files.write_text(PID_FILE, "4242 777\n")

    m.processes.stop(PID_FILE, "TensorFold", MARKER)

    assert m.console.texts("say") == [f"TensorFold: not running (removing the stale PID file {PID_FILE})"]
    assert (m.commands.calls, m.files.exists(PID_FILE)) == ([], False)


@pytest.mark.parametrize("dry_run", [0, 1], ids=["real", "dry"])
def test_a_folder_at_the_pid_file_takes_the_stale_branch_as_the_oracles_native_stop(
    dry_run: int, tmp_path: Path
) -> None:
    # Checkpoint 3, F5: native_stop's `[ -s "$1" ]` is true for a folder; native_pid reads no PID from it (bash
    # complains on stderr), so the oracle says the file is stale and, in a real run, its `rm -f` fails and set -e ends
    # the run. The package says the same line, and Files.remove raises IsADirectoryError there (cli: `error: ...`).
    pid_file = tmp_path / ".tensorfold.pid"
    pid_file.mkdir()
    oracle = run_oracle(f"DRY={dry_run}\n{call('native_stop', str(pid_file), 'TensorFold', MARKER)}\necho done")
    console = FakeConsole()
    processes = LinuxProcesses(FakeCommands(), LocalFiles(), FakeClock(), console, dry_run=bool(dry_run))
    removing = "dry run: would remove" if dry_run else "removing"
    said = f"TensorFold: not running ({removing} the stale PID file {pid_file})"

    try:
        processes.stop(pid_file, "TensorFold", MARKER)
        failed = False
    except IsADirectoryError:
        failed = True

    assert (oracle.returncode, oracle.stdout) == (
        (0, f"\033[1m{said}\033[0m\ndone\n") if dry_run else (1, f"\033[1m{said}\033[0m\n")
    )
    assert (console.lines, failed) == ([ConsoleLine("say", said)], not dry_run)
    assert pid_file.is_dir()


def test_stop_without_a_pid_file_does_nothing() -> None:
    m = machine(dry_run=False)
    m.processes.stop(PID_FILE, "TensorFold", MARKER)
    m.files.write_text(PID_FILE, "")  # [ -s ] is false for an empty file
    m.processes.stop(PID_FILE, "TensorFold", MARKER)

    assert (m.console.lines, m.commands.calls, m.files.exists(PID_FILE)) == ([], [], True)


def test_port_listening_asks_as_bash_does() -> None:
    m = machine(dry_run=False)
    header = "State  Recv-Q Send-Q Local Address:Port Peer Address:PortProcess\n"
    m.commands.answer(["ss", "-ltn", "( sport = :8000 )"], header + "LISTEN 0 4096 0.0.0.0:8000 0.0.0.0:*\n")
    m.commands.answer(["ss", "-ltn", "( sport = :8000 )"], header)
    m.commands.answer(["ss", "-ltn", "( sport = :08000 )"], header + "LISTEN 0 4096 0.0.0.0:8000 0.0.0.0:*\n")

    assert m.processes.port_listening("8000")
    assert not m.processes.port_listening("8000")
    assert m.processes.port_listening("08000")  # PORT as given: ss -ltn "( sport = :$PORT )", never checked


def test_pkill_pgrep_and_ss_leave_on_the_terminal_what_the_oracle_does() -> None:
    # native_stop: `pkill -TERM -s "$pid" || true` (both streams on the terminal), `pgrep -s "$1" >/dev/null` (stderr
    # on the terminal) and `pgrep -s "$old" | paste ...` (stdout read, stderr on the terminal); stop_all and
    # port_free_or_die: `ss -ltn "( sport = :$1 )" | grep -q LISTEN` (stderr on the terminal). Checkpoint 1, F11.
    m = machine(dry_run=False)
    running_server(m)
    m.commands.answer(["pkill", "-TERM", "-s", "4242"])
    m.commands.answer(["pgrep", "-s", "4242"], returncode=1)
    m.commands.answer(["ss", "-ltn", "( sport = :8000 )"], "")
    m.processes.stop(PID_FILE, "TensorFold", MARKER)
    m.files.delete_tree(Path("/proc/4242"))  # the server is gone now
    stale_server(m)
    m.processes.stop(PID_FILE, "TensorFold", MARKER)
    m.processes.port_listening("8000")

    shown = [(" ".join(call.argv), call.show_stdout, call.show_stderr) for call in m.commands.queries]
    assert shown == [
        ("pkill -TERM -s 4242", True, True),
        ("pgrep -s 4242", False, True),  # session_gone
        ("pgrep -s 4242", False, True),  # the stale PID file's survivors
        ("ss -ltn ( sport = :8000 )", False, True),
    ]
