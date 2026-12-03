"""FakeProcesses: native servers simulated, found by PID file and marker."""

from pathlib import Path

import pytest

from spark_llm.environment import Environment
from tests.fakes import FakeProcesses, Launch, StopCall

PID_FILE = Path("/home/spark-llm/.velogb10.pid")
MARKER = "/home/spark-llm/velogb10/velogb10/gb10_inference"


def test_fake_processes_launch_records_and_runs() -> None:
    processes = FakeProcesses()
    env = Environment.inherit({"PATH": "/usr/bin"})
    argv = [MARKER, "--port", "8000"]

    processes.launch(argv, cwd=Path("/srv"), env=env, pid_file=PID_FILE, log=Path("/logs/vg.log"))

    assert processes.launches == [
        Launch(argv=argv, cwd=Path("/srv"), env=env, pid_file=PID_FILE, log=Path("/logs/vg.log"))
    ]
    pid = processes.pid_of(PID_FILE, MARKER)
    assert pid is not None
    assert processes.alive(pid)
    assert processes.pid_of(PID_FILE, "auth-proxy.py --listen") is None  # the marker must be in its argv
    assert processes.pid_of(Path("/home/spark-llm/.strata.pid"), MARKER) is None
    assert processes.session_members(pid) == [pid]
    assert processes.pid_files() == [PID_FILE]


def test_fake_processes_marker_matches_the_command_line_as_bash_reads_it() -> None:
    processes = FakeProcesses()
    processes.running(PID_FILE, ["python3", "-I", "-u", "/x/auth-proxy.py", "--listen", "0.0.0.0:8000"])

    assert processes.pid_of(PID_FILE, "auth-proxy.py --listen") is not None  # NULs read as spaces, across arguments


def test_fake_processes_stop_ends_our_process() -> None:
    processes = FakeProcesses()
    pid = processes.running(PID_FILE, [MARKER], pid=777)

    processes.stop(PID_FILE, "veloGB10", MARKER)

    assert pid == 777
    assert processes.stops == [StopCall(pid_file=PID_FILE, label="veloGB10", marker=MARKER)]
    assert not processes.alive(777)
    assert processes.pid_of(PID_FILE, MARKER) is None
    assert processes.session_members(777) == []
    assert processes.pid_files() == []


def test_fake_processes_stale_pid_file_is_removed_and_survivors_left() -> None:
    processes = FakeProcesses()
    processes.stale(PID_FILE, pid=555, session=[556, 557])

    assert processes.pid_of(PID_FILE, MARKER) is None
    assert processes.session_members(555) == [556, 557]
    processes.stop(PID_FILE, "veloGB10", MARKER)
    assert processes.pid_files() == []
    assert processes.session_members(555) == [556, 557]  # reported by the caller, never killed


def test_fake_processes_an_unrelated_process_under_our_pid_is_left_alone() -> None:
    processes = FakeProcesses()
    pid = processes.running(PID_FILE, ["/usr/bin/sshd"])

    assert processes.pid_of(PID_FILE, MARKER) is None
    processes.stop(PID_FILE, "veloGB10", MARKER)
    assert processes.alive(pid)
    assert processes.pid_files() == []


def test_fake_processes_exit_leaves_a_stale_pid_file() -> None:
    processes = FakeProcesses()
    processes.launch([MARKER], cwd=None, env=Environment(), pid_file=PID_FILE, log=Path("/logs/vg.log"))

    processes.exit(PID_FILE)

    assert processes.pid_of(PID_FILE, MARKER) is None
    assert processes.pid_files() == [PID_FILE]
    with pytest.raises(ValueError, match="no process"):
        processes.exit(Path("/home/spark-llm/.strata.pid"))


def test_fake_processes_pids_are_distinct_and_ports_are_scripted() -> None:
    processes = FakeProcesses()
    first = processes.running(PID_FILE, [MARKER])
    second = processes.running(Path("/home/spark-llm/.velogb10-proxy.pid"), ["auth-proxy.py", "--listen"])
    processes.listening.add(8000)

    assert first != second
    assert processes.port_listening(8000)
    assert not processes.port_listening(8001)
    with pytest.raises(ValueError, match="in use"):
        processes.running(Path("/x.pid"), ["x"], pid=first)
