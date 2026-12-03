"""LinuxProcesses: native_launch, native_pid and native_stop, on Linux and on stand-ins."""

import contextlib
import os
import secrets
import signal
import socket
import subprocess
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from spark_llm.adapters import LinuxProcesses, LocalFiles, SubprocessCommands, SystemClock
from spark_llm.core.allowlists import native_env
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from tests.fakes import ConsoleLine, FakeConsole
from tests.integration.test_adapters import BASH, LINUX, PATH_ONLY, PYTHON, wait_for
from tests.unit.test_allowlists import oracle_function
from tests.unit.test_dry_run import MARKER, PID_FILE, SERVER, machine, seed_process

# ---------------------------------------------------------------- LinuxProcesses on Linux


@pytest.fixture
def marker() -> Iterator[str]:
    mark = f"spark-llm-test-{uuid.uuid4().hex}"
    yield mark
    for pid in pids_with(mark):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def pids_with(mark: str) -> list[int]:
    """The processes whose command line holds `mark`, read from /proc."""
    found = []
    for entry in Path("/proc").iterdir() if Path("/proc/self/stat").exists() else []:
        with contextlib.suppress(OSError):
            if entry.name.isdigit() and mark.encode() in (entry / "cmdline").read_bytes():
                found.append(int(entry.name))
    return found


def sleeper(mark: str, seconds: float = 300) -> list[str]:
    """A dummy server: says ready, then sleeps."""
    code = "import sys, time; print('ready', flush=True); time.sleep(float(sys.argv[1]))"
    return [PYTHON, "-c", code, str(seconds), mark]


def family(mark: str, leader_seconds: float = 300) -> list[str]:
    """A dummy server with a child in its session, which outlives it when `leader_seconds` is short."""
    code = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)', sys.argv[1] + '-child'])\n"
        "time.sleep(float(sys.argv[2]))\n"
    )
    return [PYTHON, "-c", code, mark, str(leader_seconds)]


def start_time(pid: int) -> str:
    return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]


@dataclass
class Real:
    processes: LinuxProcesses
    console: FakeConsole
    home: Path

    def launch(self, argv: list[str], name: str = "dummy", env: Environment = PATH_ONLY) -> tuple[int, Path]:
        pid_file = self.home / f".{name}.pid"
        self.processes.launch(argv, cwd=self.home, env=env, pid_file=pid_file, log=self.home / "logs" / f"{name}.log")
        return int(pid_file.read_text().split()[0]), pid_file


@pytest.fixture
def real(tmp_path: Path) -> Real:
    console = FakeConsole()
    commands = SubprocessCommands(PATH_ONLY)
    (tmp_path / "logs").mkdir()
    return Real(LinuxProcesses(commands, LocalFiles(), SystemClock(), console, dry_run=False), console, tmp_path)


@LINUX
def test_launch_writes_pid_and_start(real: Real, marker: str) -> None:
    log = real.home / "logs" / "dummy.log"
    log.write_text("the last run's output\n")

    pid, pid_file = real.launch(sleeper(marker))

    assert pid_file.read_text() == f"{pid} {start_time(pid)}\n"  # "PID START", START from field 22
    assert (os.getsid(pid), os.getpgid(pid)) == (pid, pid)  # its own session
    assert wait_for(lambda: log.read_text() == "ready\n")  # the log was truncated
    assert os.readlink(f"/proc/{pid}/fd/0") == "/dev/null"
    assert os.readlink(f"/proc/{pid}/fd/1") == os.readlink(f"/proc/{pid}/fd/2") == os.path.realpath(log)
    assert real.processes.pid_of(pid_file, marker) == pid
    assert real.processes.session_members(pid) == [pid]


def proc_environ(pid: int) -> dict[str, str]:
    items = Path(f"/proc/{pid}/environ").read_bytes().decode().split("\0")
    return dict(item.split("=", 1) for item in items if item)


def proc_status(pid: int) -> dict[str, str]:
    lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    return {key: value.strip() for key, value in (line.split(":", 1) for line in lines)}


def proc_fds(pid: int, log: Path) -> dict[str, str]:
    targets = {fd: os.readlink(f"/proc/{pid}/fd/{fd}") for fd in os.listdir(f"/proc/{pid}/fd")}
    return {fd: "LOG" if target == os.path.realpath(log) else target for fd, target in targets.items()}


@LINUX
def test_launch_gives_the_server_what_the_oracle_gives(real: Real, marker: str) -> None:
    source = {
        "PATH": os.environ["PATH"], "HOME": str(real.home), "LANG": "C.UTF-8", "TERM": "dumb",
        "CUDA_VISIBLE_DEVICES": "0", "PYTHONDONTWRITEBYTECODE": "1", "HF_TOKEN": secrets.token_hex(8),
        "OPENAI_API_KEY": secrets.token_hex(8), "CC": "gcc", "SHLVL": "3", "PWD": "/", "OLDPWD": "/",
    }  # fmt: skip
    work = real.home / "work"
    work.mkdir()
    oracle_pid_file, oracle_log = real.home / ".oracle.pid", real.home / "logs" / "oracle.log"
    ours_pid_file, ours_log = real.home / ".ours.pid", real.home / "logs" / "ours.log"
    script = "\n".join(["set -euo pipefail", oracle_function("scrub_env"), oracle_function("native_launch")])
    oracle_argv = [str(oracle_pid_file), str(oracle_log), *sleeper(marker + "-oracle")]

    subprocess.run([BASH, "-c", f'{script}\nnative_launch "$@"', "spark-llm.sh", *oracle_argv], env=source, cwd=work)
    real.processes.launch(
        sleeper(marker + "-ours"), cwd=work, env=native_env(source), pid_file=ours_pid_file, log=ours_log
    )

    oracle, ours = (int(path.read_text().split()[0]) for path in (oracle_pid_file, ours_pid_file))
    assert wait_for(lambda: oracle_log.read_text() == ours_log.read_text() == "ready\n")
    expected = native_env(source).as_dict() | {"PWD": os.path.realpath(work), "SHLVL": "0"}
    assert proc_environ(ours) == proc_environ(oracle) == expected
    for field in ("SigIgn", "SigBlk", "SigCgt", "Umask"):
        assert proc_status(ours)[field] == proc_status(oracle)[field], field
    assert proc_fds(ours, ours_log) == proc_fds(oracle, oracle_log)
    assert os.readlink(f"/proc/{ours}/cwd") == os.readlink(f"/proc/{oracle}/cwd")
    assert (os.getsid(ours), os.getsid(oracle)) == (ours, oracle)
    assert oracle_pid_file.read_text() == f"{oracle} {start_time(oracle)}\n"
    assert ours_pid_file.read_text() == f"{ours} {start_time(ours)}\n"


def test_launch_refuses_a_missing_folder_before_starting(real: Real, marker: str) -> None:
    home = real.home
    (home / "logs" / "a-file").write_text("")
    for cwd, pid_file, log, error in (
        (home / "missing", home / ".d.pid", home / "logs" / "d.log", FileNotFoundError),
        (home / "logs" / "a-file", home / ".d.pid", home / "logs" / "d.log", NotADirectoryError),
        (None, home / "missing" / ".d.pid", home / "logs" / "d.log", FileNotFoundError),
        (None, home / ".d.pid", home / "no-logs" / "d.log", FileNotFoundError),
    ):
        with pytest.raises(error):
            real.processes.launch(sleeper(marker), cwd=cwd, env=PATH_ONLY, pid_file=pid_file, log=log)

    assert not (home / ".d.pid").exists()
    assert not (home / "logs" / "d.log").exists()
    assert pids_with(marker) == []


@LINUX
def test_pid_of_rejects_wrong_marker(real: Real, marker: str) -> None:
    pid, pid_file = real.launch(sleeper(marker))

    assert real.processes.pid_of(pid_file, marker) == pid
    assert real.processes.pid_of(pid_file, f"other-{marker}") is None
    assert real.processes.pid_of(real.home / ".missing.pid", marker) is None


@LINUX
def test_pid_of_rejects_reused_pid_start(real: Real, marker: str) -> None:
    pid, pid_file = real.launch(sleeper(marker))
    start = int(start_time(pid))

    pid_file.write_text(f"{pid} {start + 1}\n")  # the PID now names a process started at another time
    assert real.processes.pid_of(pid_file, marker) is None
    pid_file.write_text(f"{pid}\n")  # an older PID file without a start time: the marker decides alone
    assert real.processes.pid_of(pid_file, marker) == pid


@LINUX
def test_a_server_that_exits_is_not_alive_and_is_reaped(real: Real, marker: str) -> None:
    # It exits after launch has returned and while nothing else is started: subprocess reaps an abandoned child only
    # when a later Popen starts (its _active list), so here only the package's own wait can reap it.
    pid, pid_file = real.launch(sleeper(marker, seconds=2.5))
    assert real.processes.pid_of(pid_file, marker) == pid

    assert wait_for(lambda: real.processes.pid_of(pid_file, marker) is None)  # /proc only: no program is started
    assert wait_for(lambda: not Path(f"/proc/{pid}").exists(), 5)  # reaped, not left a zombie of the test process
    assert real.processes.session_members(pid) == []


@LINUX
def test_stop_kills_whole_session(real: Real, marker: str) -> None:
    pid, pid_file = real.launch(family(marker))
    assert wait_for(lambda: len(real.processes.session_members(pid)) == 2)
    started = time.monotonic()

    real.processes.stop(pid_file, "Dummy", marker)

    assert time.monotonic() - started < 30  # TERM was enough: no 60 s wait for a zombie
    assert real.console.lines == [ConsoleLine("say", "Stopping Dummy")]
    assert real.processes.session_members(pid) == []
    assert pids_with(marker) == []
    assert not pid_file.exists()


@LINUX
def test_stale_pid_file_removed(real: Real, marker: str) -> None:
    gone = subprocess.Popen(["true"])
    gone.wait()
    pid_file = real.home / ".gone.pid"
    pid_file.write_text(f"{gone.pid} 12345\n")

    real.processes.stop(pid_file, "Dummy", marker)

    assert real.console.lines == [ConsoleLine("say", f"Dummy: not running (removing the stale PID file {pid_file})")]
    assert not pid_file.exists()


@LINUX
def test_stale_pid_file_with_survivors_reports_them_and_signals_nothing(real: Real, marker: str) -> None:
    leader, pid_file = real.launch(family(marker, leader_seconds=0.5))
    assert wait_for(lambda: not Path(f"/proc/{leader}").exists())  # the leader is gone and reaped
    survivors = real.processes.session_members(leader)
    assert len(survivors) == 1

    real.processes.stop(pid_file, "Dummy", marker)

    assert real.console.lines == [
        ConsoleLine(
            "say",
            f"Dummy: its server is gone, but processes of its session {leader} are still running ({survivors[0]}). "
            f"Check: ps -o pid,args -s {leader}",
        ),
        ConsoleLine("say", f"Dummy: not running (removing the stale PID file {pid_file})"),
    ]
    assert real.processes.session_members(leader) == survivors  # never signaled
    assert not pid_file.exists()


@LINUX
def test_port_listening_on_any_address() -> None:
    processes = LinuxProcesses(SubprocessCommands(PATH_ONLY), LocalFiles(), SystemClock(), FakeConsole(), dry_run=False)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        assert not processes.port_listening(port)  # bound, not listening
        listener.listen()
        assert processes.port_listening(port)
    assert not processes.port_listening(port)


# ---------------------------------------------------------------- LinuxProcesses on stand-ins: native_pid, native_stop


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


def test_stop_without_a_pid_file_does_nothing() -> None:
    m = machine(dry_run=False)
    m.processes.stop(PID_FILE, "TensorFold", MARKER)
    m.files.write_text(PID_FILE, "")  # [ -s ] is false for an empty file
    m.processes.stop(PID_FILE, "TensorFold", MARKER)

    assert (m.console.lines, m.commands.calls, m.files.exists(PID_FILE)) == ([], [], True)


def test_session_members_and_port_listening_ask_as_bash_does() -> None:
    m = machine(dry_run=False)
    m.commands.answer(["pgrep", "-s", "42"], "43\n42\n")
    m.commands.answer(["pgrep", "-s", "42"], returncode=1)
    header = "State  Recv-Q Send-Q Local Address:Port Peer Address:PortProcess\n"
    m.commands.answer(["ss", "-ltn", "( sport = :8000 )"], header + "LISTEN 0 4096 0.0.0.0:8000 0.0.0.0:*\n")
    m.commands.answer(["ss", "-ltn", "( sport = :8000 )"], header)

    assert m.processes.session_members(42) == [42, 43]
    assert m.processes.session_members(42) == []
    assert m.processes.port_listening(8000)
    assert not m.processes.port_listening(8000)
