"""The benchmark lock for real: LocalFiles.lock is flock(2), and BenchLock waits for, names and steps aside for
holders that are other processes, each a small Python program this test starts (HOLDER below): one that holds the
lock through BenchLock, one that takes it with plain flock and writes nothing (as tools/gate.sh and the owner's
scripts do), and one that tries BenchLock and says what happened.

Every lock file is in the test's own temporary folder, never ~/spark-llm/.bench.lock: the gate holds that one while
it runs these tests (ruling R12-1). The programs get an explicit environment, so neither the gate's SPARK_LLM_HOME
nor its lock's descriptor (subprocess closes it) reaches them."""

import contextlib
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.adapters import LinuxProcesses, LocalFiles, SubprocessCommands, SystemClock, UrllibHttp
from spark_llm.core.context import Ctx
from spark_llm.core.lock import BenchLock
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from spark_llm.paths import StatePaths
from spark_llm.ports import FileLock
from spark_llm.registry import Registry
from spark_llm.settings import Settings
from tests.fakes import ConsoleLine, FakeConsole
from tests.integration.test_adapters import wait_for

SPEED = ["spark-llm", "speed", "4k"]
START = ["spark-llm", "start", "qwen"]
TIMEOUT = 30.0

# argv: MODE, then for `bench` and `try` the argv the lock records. Modes:
#   bench      hold the lock through BenchLock until a line comes on stdin
#   flock      hold it with plain flock (`exec 9>>lock; flock 9`), writing nothing, until a line comes on stdin
#   spawn      hold it through LocalFiles.lock, start a program that sleeps a minute (close_fds=False), print its pid
#   try        BenchLock with wait (`try-no-wait`: without), then print what happened and let it go
HOLDER = r"""
import fcntl, os, sys
from pathlib import Path

from spark_llm import cli
from spark_llm.core.context import Ctx
from spark_llm.core.lock import BenchLock
from spark_llm.errors import SparkLlmError
from spark_llm.paths import StatePaths
from spark_llm.ports import FileLock
from spark_llm.registry import Registry
from spark_llm.settings import Settings

mode, argv = sys.argv[1], sys.argv[2:]
settings = Settings.from_env(dict(os.environ), yes=True, dry_run=False)
ctx = Ctx.build(settings, StatePaths(settings.home), cli.real_ports(settings), Registry.load())
if mode == "flock":
    fd = os.open(ctx.paths.lock, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o666)
    fcntl.flock(fd, fcntl.LOCK_EX)
    print("held", flush=True)
    sys.stdin.readline()
elif mode == "bench":
    with BenchLock(ctx, argv):
        print("held", flush=True)
        sys.stdin.readline()
elif mode == "spawn":
    import subprocess
    held = ctx.files.lock(ctx.paths.lock, wait=False)
    devnull = subprocess.DEVNULL
    sleep = [sys.executable, "-I", "-c", "import time; time.sleep(60)"]
    sleeper = subprocess.Popen(sleep, close_fds=False, stdin=devnull, stdout=devnull, stderr=devnull)
    print("held", sleeper.pid, flush=True)
    sys.stdin.readline()
else:
    try:
        with BenchLock(ctx, argv, wait=mode == "try") as lock:
            print("got", lock.held_env().get("SPARK_LLM_LOCK_HELD", "-"), flush=True)
    except SparkLlmError as error:
        print(f"error: {error}", flush=True)
        sys.exit(1)
"""


def program_env(home: Path, **extra: str) -> dict[str, str]:
    return {"PATH": os.environ["PATH"], "HOME": str(home.parent), "SPARK_LLM_HOME": str(home), **extra}


class Holder:
    """A program of HOLDER running in the background; its stdout lines are read as they come."""

    def __init__(self, home: Path, mode: str, argv: Sequence[str] = (), **env: str) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-c", HOLDER, mode, *argv],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=program_env(home, **env),
        )
        self.lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    @property
    def pid(self) -> int:
        return self.process.pid

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.lines.put(line.rstrip("\n"))

    def expect(self, line: str) -> None:
        assert self.lines.get(timeout=TIMEOUT) == line

    def let_go(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write("\n")
        self.process.stdin.flush()
        assert self.process.wait(timeout=TIMEOUT) == 0

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    folder = tmp_path / "spark-llm"
    folder.mkdir()
    return folder


@pytest.fixture
def holders() -> Iterator[Callable[..., Holder]]:
    started: list[Holder] = []

    def start(home: Path, mode: str, argv: Sequence[str] = (), **env: str) -> Holder:
        holder = Holder(home, mode, argv, **env)
        started.append(holder)
        return holder

    try:
        yield start
    finally:
        for holder in started:
            holder.stop()


def real_ctx(home: Path, console: FakeConsole, **env: str) -> Ctx:
    settings = Settings.from_env(program_env(home, **env), yes=False, dry_run=False)
    commands, files, clock = SubprocessCommands(Environment.inherit(settings.env)), LocalFiles(), SystemClock()
    processes = LinuxProcesses(commands, files, clock, console, dry_run=False)
    ports = cli.Ports(commands, files, UrllibHttp(), clock, console, processes)
    return Ctx.build(settings, StatePaths(settings.home), ports, Registry.load())


def try_lock(home: Path, *, wait: bool, **env: str) -> subprocess.CompletedProcess[str]:
    """A program that takes BenchLock and says what happened: `got <SPARK_LLM_LOCK_HELD it passes on>` or the error."""
    mode = "try" if wait else "try-no-wait"
    argv = [sys.executable, "-I", "-c", HOLDER, mode, *START]
    return subprocess.run(argv, capture_output=True, text=True, env=program_env(home, **env), timeout=TIMEOUT)


def free_now(lock: Path) -> bool:
    """Whether another open of `lock` could take it at once (a program of its own, so this process's locks count)."""
    probe = (
        "import fcntl, os, sys; "
        "fcntl.flock(os.open(sys.argv[1], os.O_WRONLY | os.O_APPEND), fcntl.LOCK_EX | fcntl.LOCK_NB)"
    )
    return subprocess.run([sys.executable, "-I", "-c", probe, str(lock)], timeout=TIMEOUT).returncode == 0


class Waiter:
    """`BenchLock.acquire` in a thread of this process, so the test can look while it waits."""

    def __init__(self, lock: BenchLock) -> None:
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, args=(lock,), daemon=True)
        self.thread.start()

    def _run(self, lock: BenchLock) -> None:
        try:
            lock.acquire()
        except BaseException as error:
            self.error = error

    def join(self) -> None:
        self.thread.join(TIMEOUT)
        assert not self.thread.is_alive(), "still waiting for the lock"
        assert self.error is None


# ---------------------------------------------------------------- BenchLock against other processes


def test_start_waits_and_names_holder(home: Path, holders: Callable[..., Holder]) -> None:
    holder = holders(home, "bench", SPEED)
    holder.expect("held")
    console = FakeConsole()
    lock = BenchLock(real_ctx(home, console), START)
    lock_file = home / ".bench.lock"

    waiter = Waiter(lock)

    assert wait_for(lambda: bool(console.lines))
    waiting = f"waiting for the benchmark lock (held by pid {holder.pid}: spark-llm speed 4k)"
    assert console.lines == [ConsoleLine("say", waiting)]
    time.sleep(0.5)
    assert waiter.thread.is_alive()
    assert lock_file.read_text() == f"{holder.pid} spark-llm speed 4k\n"  # the holder's line, untouched
    holder.let_go()
    waiter.join()
    assert lock_file.read_text() == f"{os.getpid()} spark-llm start qwen\n"
    assert not free_now(lock_file)
    lock.release()
    assert lock_file.read_text() == ""
    assert free_now(lock_file)


def test_no_wait_fails_fast(home: Path, holders: Callable[..., Holder]) -> None:
    holder = holders(home, "bench", SPEED)
    holder.expect("held")
    console = FakeConsole()
    began = time.monotonic()

    with pytest.raises(SparkLlmError) as raised:
        BenchLock(real_ctx(home, console), START, wait=False).acquire()

    assert time.monotonic() - began < 5
    assert str(raised.value) == f"the benchmark lock is held by pid {holder.pid}: spark-llm speed 4k"
    assert console.lines == []
    assert (home / ".bench.lock").read_text() == f"{holder.pid} spark-llm speed 4k\n"
    tried = try_lock(home, wait=False)  # the same from a program of its own: `error: ...`, exit 1
    assert (tried.returncode, tried.stdout) == (
        1,
        f"error: the benchmark lock is held by pid {holder.pid}: spark-llm speed 4k\n",
    )


def test_plain_flock_holder_is_unknown_and_its_file_kept(home: Path, holders: Callable[..., Holder]) -> None:
    # tools/gate.sh takes the lock with `exec 9>>lock; flock 9` and writes nothing; what the file holds stays.
    lock_file = home / ".bench.lock"
    lock_file.write_text("left by someone\n")
    holder = holders(home, "flock")
    holder.expect("held")
    console = FakeConsole()

    with pytest.raises(SparkLlmError, match=r"^the benchmark lock is held by an unknown process$"):
        BenchLock(real_ctx(home, console), START, wait=False).acquire()
    lock = BenchLock(real_ctx(home, console), START)
    waiter = Waiter(lock)

    assert wait_for(lambda: bool(console.lines))
    assert console.texts("say") == ["waiting for the benchmark lock (held by an unknown process)"]
    time.sleep(0.5)
    assert lock_file.read_text() == "left by someone\n"  # never truncated while another holds it
    holder.let_go()
    waiter.join()
    assert lock_file.read_text() == f"{os.getpid()} spark-llm start qwen\n"
    lock.release()


def test_nested_call_does_not_deadlock(home: Path) -> None:
    console = FakeConsole()
    lock_file = home / ".bench.lock"

    with BenchLock(real_ctx(home, console), SPEED) as lock:
        child = try_lock(home, wait=True, **lock.held_env())  # a program the benchmark runs, marked as its child
        stranger = try_lock(home, wait=False)  # a program with no mark: the lock is still held

        # in this process too: a nested call returns at once (a thread, so a deadlock fails instead of hanging)
        inner = BenchLock(real_ctx(home, console), START, wait=True)
        Waiter(inner).join()
        inner.release()
        assert lock_file.read_text() == f"{os.getpid()} spark-llm speed 4k\n"
        assert not free_now(lock_file)

    assert (child.returncode, child.stdout) == (0, f"got {os.getpid()}\n")
    assert (stranger.returncode, stranger.stdout) == (
        1,
        f"error: the benchmark lock is held by pid {os.getpid()}: spark-llm speed 4k\n",
    )
    assert console.lines == []
    assert lock_file.read_text() == ""
    assert free_now(lock_file)


def test_stray_lock_held_export_ignored(
    home: Path, holders: Callable[..., Holder], monkeypatch: pytest.MonkeyPatch
) -> None:
    holder = holders(home, "bench", SPEED)
    holder.expect("held")
    held_by = f"the benchmark lock is held by pid {holder.pid}: spark-llm speed 4k"

    for stray in (str(os.getpid()), str(holder.pid + 1), "1", ""):
        tried = try_lock(home, wait=False, SPARK_LLM_LOCK_HELD=stray)
        assert (tried.returncode, tried.stdout) == (1, f"error: {held_by}\n"), stray
    # The run's own environment decides, never os.environ (the in-process parity runner's is pytest's; R7-4).
    monkeypatch.setenv("SPARK_LLM_LOCK_HELD", str(holder.pid))
    with pytest.raises(SparkLlmError, match=f"^{held_by}$"):
        BenchLock(real_ctx(home, FakeConsole()), START, wait=False).acquire()
    holder.let_go()
    # a stray export on a free lock: the lock is taken, and the mark passed on is this run's own pid
    tried = try_lock(home, wait=False, SPARK_LLM_LOCK_HELD=str(holder.pid))
    assert (tried.returncode, tried.stdout.split()[0]) == (0, "got")
    assert tried.stdout.split()[1] != str(holder.pid)


# ---------------------------------------------------------------- LocalFiles.lock: flock(2)


def test_local_files_lock_is_flock(home: Path) -> None:
    lock_file = home / ".bench.lock"
    lock_file.write_text("kept\n")
    files = LocalFiles()

    held = files.lock(lock_file, wait=False)

    assert held is not None
    assert lock_file.read_text() == "kept\n"  # opened for append, never truncated
    assert files.lock(lock_file, wait=False) is None  # a second open, even in this process
    assert not free_now(lock_file)
    held.release()
    held.release()
    assert free_now(lock_file)


def test_local_files_lock_creates_the_file(home: Path) -> None:
    lock_file = home / ".bench.lock"
    umask = os.umask(0o022)
    try:
        held = LocalFiles().lock(lock_file, wait=True)
    finally:
        os.umask(umask)

    assert held is not None
    assert (lock_file.read_text(), lock_file.stat().st_mode & 0o777) == ("", 0o644)  # `>>`: 0o666 less the umask
    held.release()
    with pytest.raises(FileNotFoundError):
        LocalFiles().lock(home / "missing" / ".bench.lock", wait=False)


def test_local_files_lock_waits_for_another_process(home: Path, holders: Callable[..., Holder]) -> None:
    holder = holders(home, "flock")
    holder.expect("held")
    got: list[FileLock | None] = []

    thread = threading.Thread(
        target=lambda: got.append(LocalFiles().lock(home / ".bench.lock", wait=True)), daemon=True
    )
    thread.start()
    time.sleep(0.5)

    assert got == []
    holder.let_go()
    thread.join(TIMEOUT)
    [held] = got
    assert held is not None
    held.release()


def test_a_program_started_while_holding_never_keeps_the_lock(home: Path, holders: Callable[..., Holder]) -> None:
    # The descriptor is close-on-exec (os.open's default, PEP 446); flock locks survive execve otherwise, so a server
    # started while the lock is held (even with close_fds=False) would keep it once the package is gone, killed
    # before it could let go.
    holder = holders(home, "spawn")
    word, sleeper = holder.lines.get(timeout=TIMEOUT).split()
    assert word == "held"
    try:
        holder.stop()  # SIGKILL: no release

        assert free_now(home / ".bench.lock")
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(int(sleeper), signal.SIGKILL)


def test_release_unlocks_even_when_a_fork_shares_the_descriptor(home: Path) -> None:
    # flock(2): a fork shares the open file and its lock; closing only this process's descriptor would leave the lock
    # with the child (as in the moment between a fork and its exec), so release unlocks it first (LOCK_UN).
    lock_file = home / ".bench.lock"
    held = LocalFiles().lock(lock_file, wait=False)
    assert held is not None
    child = os.fork()
    if child == 0:  # pragma: no cover - the child only waits, then leaves without cleanup
        time.sleep(10)
        os._exit(0)
    try:
        held.release()

        assert free_now(lock_file)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)
