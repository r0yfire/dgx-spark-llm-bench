"""BenchLock: the benchmark lock (design, DRY building blocks), on the fakes. MemoryFiles keeps flock(2)'s rules and
stands in for another process holding the lock (hold_lock); the real flock across processes is
tests/integration/test_lock.py.

The holder line is `<pid> <argv>`, written only once the lock is held and emptied before it is let go; a holder that
wrote nothing (plain `flock`, as tools/gate.sh takes it) is an unknown process, and its file is left as it is (R12-3).
A run skips the lock only when SPARK_LLM_LOCK_HELD in its own environment (Settings.env, never os.environ: R7-4)
names the pid the lock file records, or when that pid is its own (a nested call in one process)."""

import os
from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.core.context import Ctx
from spark_llm.core.lock import HELD_VARIABLE, BenchLock
from spark_llm.errors import SparkLlmError
from spark_llm.paths import StatePaths
from spark_llm.ports import FileLock
from spark_llm.settings import Settings
from tests.fakes import ConsoleLine, FakeClock, FakeCommands, FakeConsole, FakeHttp, FakeProcesses, MemoryFiles
from tests.unit.machine import HOME, USER, Machine, machine, registry

LOCK = HOME / ".bench.lock"
PID = str(os.getpid())
SPEED = ["spark-llm", "speed", "4k"]
START = ["spark-llm", "start", "qwen"]
HOLDER = "4242 spark-llm speed 4k\n"


def held_by_another(m: Machine, line: str = HOLDER, *, released_on_wait: bool = False) -> None:
    m.files.add_file(LOCK, line)
    m.files.hold_lock(LOCK, released_on_wait=released_on_wait)


def test_variable_name() -> None:
    assert HELD_VARIABLE == "SPARK_LLM_LOCK_HELD"


def test_free_lock_is_taken_and_names_us() -> None:
    m = machine()

    with BenchLock(m.ctx, SPEED) as lock:
        assert m.files.read_text(LOCK) == f"{PID} spark-llm speed 4k\n"
        assert m.files.locked_by(LOCK) == "us"
        assert lock.held_env() == {"SPARK_LLM_LOCK_HELD": PID}

    assert m.files.read_text(LOCK) == ""  # emptied while still held, then let go
    assert m.files.locked_by(LOCK) is None
    assert lock.held_env() == {}
    assert m.console.lines == []


def test_lock_made_in_a_missing_state_folder() -> None:
    m = machine()
    m.files.remove_tree(HOME)

    with BenchLock(m.ctx, SPEED):
        assert m.files.locked_by(LOCK) == "us"


def test_no_wait_fails_fast_naming_the_holder() -> None:
    m = machine()
    held_by_another(m)

    with pytest.raises(SparkLlmError) as raised:
        BenchLock(m.ctx, START, wait=False).acquire()

    assert str(raised.value) == "the benchmark lock is held by pid 4242: spark-llm speed 4k"
    assert (m.files.read_text(LOCK), m.files.locked_by(LOCK)) == (HOLDER, "other")
    assert m.files.lock_waits == []
    assert m.console.lines == []


def test_start_waits_and_names_holder() -> None:
    m = machine()
    held_by_another(m, released_on_wait=True)

    with BenchLock(m.ctx, START):
        assert m.console.lines == [
            ConsoleLine("say", "waiting for the benchmark lock (held by pid 4242: spark-llm speed 4k)")
        ]
        assert m.files.lock_waits == [LOCK]
        assert m.files.read_text(LOCK) == f"{PID} spark-llm start qwen\n"


@pytest.mark.parametrize("line", ["", "\n", "not a holder line\n", "pid 4242 spark-llm\n", " 4242 spark-llm\n"])
def test_a_holder_that_wrote_nothing_is_unknown(line: str) -> None:
    # tools/gate.sh and the owner's scripts take the lock with plain flock and write nothing.
    m = machine()
    held_by_another(m, line)

    with pytest.raises(SparkLlmError, match=r"^the benchmark lock is held by an unknown process$"):
        BenchLock(m.ctx, START, wait=False).acquire()

    assert m.files.read_text(LOCK) == line  # never truncated while another holds it
    assert m.files.locked_by(LOCK) == "other"


def test_waiting_for_an_unknown_holder() -> None:
    m = machine()
    held_by_another(m, "", released_on_wait=True)

    with BenchLock(m.ctx, START):
        assert m.console.texts("say") == ["waiting for the benchmark lock (held by an unknown process)"]


def test_a_holder_line_without_argv() -> None:
    m = machine()
    held_by_another(m, "4242\n")

    with pytest.raises(SparkLlmError, match=r"^the benchmark lock is held by pid 4242$"):
        BenchLock(m.ctx, START, wait=False).acquire()


def test_nested_call_does_not_deadlock() -> None:
    # A child of the holder: SPARK_LLM_LOCK_HELD in its environment names the pid the lock file records.
    m = machine({"SPARK_LLM_LOCK_HELD": "4242"})
    held_by_another(m)

    with BenchLock(m.ctx, START) as lock:
        assert lock.held_env() == {"SPARK_LLM_LOCK_HELD": "4242"}  # passed on to its own children

    assert (m.files.read_text(LOCK), m.files.locked_by(LOCK)) == (HOLDER, "other")
    assert m.files.lock_waits == []
    assert m.console.lines == []


def test_nested_call_in_this_process_does_not_deadlock() -> None:
    # MemoryFiles fails the test if this process would wait for its own lock.
    m = machine()

    with BenchLock(m.ctx, SPEED), BenchLock(m.ctx, START, wait=False) as inner:
        assert inner.held_env() == {"SPARK_LLM_LOCK_HELD": PID}
        assert m.files.read_text(LOCK) == f"{PID} spark-llm speed 4k\n"

    assert (m.files.read_text(LOCK), m.files.locked_by(LOCK)) == ("", None)


def test_inner_release_keeps_the_outer_lock() -> None:
    m = machine()
    outer = BenchLock(m.ctx, SPEED)
    outer.acquire()

    with BenchLock(m.ctx, START):
        pass

    assert (m.files.read_text(LOCK), m.files.locked_by(LOCK)) == (f"{PID} spark-llm speed 4k\n", "us")
    outer.release()


@pytest.mark.parametrize("stray", ["4243", "04242", "4242 ", "", "1"])
def test_stray_lock_held_export_ignored(stray: str) -> None:
    m = machine({"SPARK_LLM_LOCK_HELD": stray})
    held_by_another(m)

    with pytest.raises(SparkLlmError, match=r"^the benchmark lock is held by pid 4242: spark-llm speed 4k$"):
        BenchLock(m.ctx, START, wait=False).acquire()


def test_stray_export_on_a_free_lock_takes_it() -> None:
    m = machine({"SPARK_LLM_LOCK_HELD": "4242"})
    m.files.add_file(LOCK, HOLDER)  # a line a killed holder left: the lock itself is free

    with BenchLock(m.ctx, START) as lock:
        assert m.files.read_text(LOCK) == f"{PID} spark-llm start qwen\n"
        assert lock.held_env() == {"SPARK_LLM_LOCK_HELD": PID}


def test_stray_export_never_matches_an_unknown_holder() -> None:
    m = machine({"SPARK_LLM_LOCK_HELD": ""})
    held_by_another(m, "")

    with pytest.raises(SparkLlmError, match="unknown process"):
        BenchLock(m.ctx, START, wait=False).acquire()


def test_lock_held_is_read_from_the_runs_environment_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # The in-process parity runner hands a run the case's environment; os.environ is pytest's (ruling R7-4).
    monkeypatch.setenv("SPARK_LLM_LOCK_HELD", "4242")
    m = machine()
    held_by_another(m)

    with pytest.raises(SparkLlmError, match="held by pid 4242"):
        BenchLock(m.ctx, START, wait=False).acquire()


def ctx_on(files: MemoryFiles, *, dry_run: bool) -> Ctx:
    """A context on `files` as they are: under --dry-run not wrapped in DryRunFiles, so whatever is skipped,
    BenchLock skips."""
    settings = Settings.from_env({"HOME": str(USER), "SPARK_LLM_HOME": str(HOME)}, yes=False, dry_run=dry_run)
    ports = cli.Ports(FakeCommands(files=files), files, FakeHttp(), FakeClock(), FakeConsole(), FakeProcesses())
    return Ctx.build(settings, StatePaths(settings.home), ports, registry())


class Recorded:
    """A held lock whose release is recorded."""

    def __init__(self, inner: FileLock, events: list[str]) -> None:
        self._inner, self._events = inner, events

    def release(self) -> None:
        self._events.append("release")
        self._inner.release()


class RecordingFiles(MemoryFiles):
    """MemoryFiles that records, in order, the locks taken on LOCK, the texts written to it, and the releases."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []

    def lock(self, path: Path, *, wait: bool) -> FileLock | None:
        held = super().lock(path, wait=wait)
        self.events.append(f"lock wait={wait}: {'held' if held else 'busy'}")
        return None if held is None else Recorded(held, self.events)

    def write_text(self, path: Path, text: str, *, mode: int | None = None) -> None:
        if path == LOCK:
            self.events.append(f"write {text!r}")
        super().write_text(path, text, mode=mode)


def test_line_written_once_held_and_emptied_before_letting_go() -> None:
    # R12-3: the line is written only while the lock is held, and emptied before the lock goes, so no other holder's
    # file is ever written.
    files = RecordingFiles()
    files.add_file(LOCK, HOLDER)
    files.hold_lock(LOCK)

    with BenchLock(ctx_on(files, dry_run=False), START):
        pass

    assert files.events == [
        "lock wait=False: busy",
        "lock wait=True: held",
        f"write '{PID} spark-llm start qwen\\n'",
        "write ''",
        "release",
    ]


def test_dry_run_takes_no_lock() -> None:
    # A dry run changes nothing, so it neither waits for the lock nor writes a holder line.
    files = MemoryFiles()
    files.add_file(LOCK, HOLDER)
    files.hold_lock(LOCK, released_on_wait=False)

    with BenchLock(ctx_on(files, dry_run=True), START) as lock:
        assert lock.held_env() == {}

    assert (files.read_text(LOCK), files.locked_by(LOCK), files.lock_waits) == (HOLDER, "other", [])


def test_release_without_acquire_and_twice() -> None:
    m = machine()
    lock = BenchLock(m.ctx, SPEED)
    lock.release()
    lock.acquire()

    lock.release()
    lock.release()

    assert m.files.locked_by(LOCK) is None


def test_acquire_twice_is_a_bug() -> None:
    m = machine()
    lock = BenchLock(m.ctx, SPEED)
    lock.acquire()

    with pytest.raises(SparkLlmError, match=r"^internal: the benchmark lock is taken twice$"):
        lock.acquire()
    lock.release()


def test_the_line_is_emptied_even_when_the_body_fails() -> None:
    m = machine()

    with pytest.raises(RuntimeError), BenchLock(m.ctx, SPEED):
        raise RuntimeError("the benchmark failed")

    assert (m.files.read_text(LOCK), m.files.locked_by(LOCK)) == ("", None)


def test_lock_file_is_the_state_folders() -> None:
    m = machine({"SPARK_LLM_HOME": "/srv/llm"})
    m.files.add_dir(Path("/srv/llm"))

    with BenchLock(m.ctx, SPEED):
        assert m.files.locked_by(Path("/srv/llm/.bench.lock")) == "us"
