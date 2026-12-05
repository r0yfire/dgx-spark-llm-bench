"""The benchmark lock, `<state folder>/.bench.lock` (design, DRY building blocks): install, start and every benchmark
hold it, so two runs never overlap; stop, status, cleanup and list never take it. It is a flock(2) on the file
(Files.lock), the same lock tools/gate.sh and the owner's scripts take with plain `flock`. New in the package: the
Bash script has no lock (tests/parity/differences.toml, bench-lock).

Why stop, status and cleanup never take it (kept as designed, checkpoint 2): a wedged server can always be stopped
and looked at, even while a benchmark holds the lock (a stop that waited for the lock would wait for the very run it
is meant to end); status only reads; and cleanup is an explicit, confirmed (or --yes), destructive action of the
user's, who asked for it to happen now, so it does not wait for a run either, even one that is downloading into
models/ (`cleanup weights|all` then deletes what that run is writing). That is also what the oracle does: it has no
lock at all, so none of the three waits for anything there.

Who holds it: once the package holds the lock it writes `<pid> <argv>` into the file, through the locked descriptor
(so only the file it locked, even if the path was removed or replaced since), and it empties the file before letting
go, also on SIGTERM and SIGHUP (FileLock.write); a waiting run only reads it, to say who it waits for. A holder that
writes nothing (plain `flock`) is an unknown process, and its file is left as it is.

A run never waits for a lock its own ancestry holds:
- A parent that took it with plain flock and kept the descriptor open in this run (`exec 9>>lock; flock 9; spark-llm
  ...`, or `flock lock spark-llm ...`): the run has that open file too, and Files.holds_lock finds it (the same device
  and inode, on which a non-blocking flock succeeds only for the open file that holds the lock). No marker is
  needed. `flock -o lock spark-llm ...` closes the descriptor before running the command (flock(1): for a command
  whose children should not hold the lock), so such a run holds nothing and waits for flock(1), which waits for it:
  use it with --no-wait, or not around spark-llm.
- A second BenchLock in the process that holds the lock: the same check finds this process's own descriptor (flock
  would make it wait for itself forever).
- A run the package starts (a benchmark that starts a model): the package's descriptors are close-on-exec, so the
  holder gives its children SPARK_LLM_LOCK_HELD=<its pid> (`held_env`), and a run skips the lock when that variable,
  read from its own environment (Settings.env, never os.environ), names the pid the lock file records. A stray
  export names no holder and changes nothing.
Such a run writes nothing: the holder's file stays as it is, and `held_env` passes on the pid it records, if any.

The limits, by design: nothing runs on SIGKILL, so the line of a holder killed that way stays until the next package
run takes the lock and overwrites it; until then a plain-flock holder is named by that stale line, and a child that
inherited SPARK_LLM_LOCK_HELD of the dead holder would skip the lock. A run under a plain-flock parent passes no
marker to its own children (the file names no pid). And the ancestry scan cannot tell an open file that already holds
the lock from one that just took it: a run that inherited a descriptor on the lock file holding nothing (a parent that
did `exec 9>>lock` and never locked it, or unlocked it with `flock -u 9` and kept it open) takes the lock through that
descriptor if the holder that made the run's first try fail lets go during the scan. The run then goes on as nested,
writes no holder line (a waiting run names an unknown process), and the lock stays with the parent's open file
description after the run ends, for as long as the parent keeps it open; exclusion holds throughout (re-review of the
Task 12 fix, N1; ruling R12-6)."""

import contextlib
import os
import re
from collections.abc import Sequence
from types import TracebackType
from typing import Self

from spark_llm.core.context import Ctx
from spark_llm.errors import SparkLlmError
from spark_llm.ports import FileLock

HELD_VARIABLE = "SPARK_LLM_LOCK_HELD"
UNKNOWN = "an unknown process"
_HOLDER_LINE = re.compile(r"([0-9]+)(?: (.*))?")


def _holder(line: str) -> tuple[str | None, str]:
    """The pid a lock file's text records (None when it names no holder: empty, or not `<pid> <argv>`), and the
    holder as the messages name it: `pid <pid>: <argv>`, `pid <pid>` without an argv, or UNKNOWN."""
    match = _HOLDER_LINE.fullmatch(line.split("\n", 1)[0])
    if match is None:
        return None, UNKNOWN
    pid, argv = match.group(1), match.group(2)
    return pid, f"pid {pid}: {argv}" if argv else f"pid {pid}"


class BenchLock:
    """The benchmark lock for one run doing `argv` (the command line it records: `spark-llm speed 4k`). Held between
    `acquire` and `release`, or as a context manager. With `wait` (the default) a busy lock is waited for, after
    saying `waiting for the benchmark lock (held by <holder>)`; without (`--no-wait`) a busy lock is SparkLlmError
    `the benchmark lock is held by <holder>`. Under --dry-run nothing is locked, waited for or written: a dry run
    changes nothing."""

    def __init__(self, ctx: Ctx, argv: Sequence[str], *, wait: bool = True) -> None:
        self._ctx = ctx
        self._argv = " ".join(argv)
        self._wait = wait
        self._held: FileLock | None = None  # the lock, while this run holds it
        self._nested = False  # while this run works under a lock its ancestry (or this process) holds
        self._pid = ""  # whose lock this run works under: its own pid, or the holder's it skips for ("" when none)

    def __enter__(self) -> Self:
        self.acquire()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.release()

    def acquire(self) -> None:
        ctx = self._ctx
        if self._held is not None or self._nested:
            raise SparkLlmError("internal: the benchmark lock is taken twice")
        if ctx.settings.dry_run:
            return
        path, own = ctx.paths.lock, str(os.getpid())
        ctx.files.mkdir(ctx.paths.home)
        held = ctx.files.lock(path, wait=False)
        if held is None:
            pid, holder = _holder(self._line())
            if ctx.files.holds_lock(path) or (pid is not None and pid == ctx.settings.env.get(HELD_VARIABLE)):
                self._nested, self._pid = True, pid or ""  # held by this process or the one that started it
                return
            if not self._wait:
                raise SparkLlmError(f"the benchmark lock is held by {holder}")
            ctx.console.say(f"waiting for the benchmark lock (held by {holder})")
            held = ctx.files.lock(path, wait=True)
            if held is None:
                raise SparkLlmError("internal: a lock taken with wait came back without it")
        self._held, self._pid = held, own
        try:
            held.write(f"{own} {self._argv}\n")
        except BaseException:
            self.release()
            raise

    def release(self) -> None:
        """Let the lock go, its line emptied first while it is still held. A nested call lets nothing go; a second
        call, or one without `acquire`, does nothing."""
        held, self._held, self._pid, self._nested = self._held, None, "", False
        if held is None:
            return
        try:
            with contextlib.suppress(OSError):  # best effort: letting the lock go matters more
                held.write("")
        finally:
            held.release()

    def _line(self) -> str:
        """What the lock file holds, only read (a file gone since, or unreadable, names no holder)."""
        try:
            return self._ctx.files.read_bytes(self._ctx.paths.lock).decode("utf-8", "replace")
        except OSError:
            return ""

    def held_env(self) -> dict[str, str]:
        """What a program this run starts gets in its environment so that its own lock does not wait for this one:
        `{SPARK_LLM_LOCK_HELD: <pid>}` while the lock is held (or skipped for a holder whose line names its pid), else
        nothing."""
        return {HELD_VARIABLE: self._pid} if self._pid else {}
