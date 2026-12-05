"""The benchmark lock, `<state folder>/.bench.lock` (design, DRY building blocks): install, start and every benchmark
hold it, so two runs never overlap; stop, status and list never take it. It is a flock(2) on the file (Files.lock),
the same lock tools/gate.sh and the owner's scripts take with plain `flock`. New in the package: the Bash script has
no lock (tests/parity/differences.toml, bench-lock).

Who holds it: once the package holds the lock it writes `<pid> <argv>` into the file, and it empties the file before
letting go, so the line is only ever written or emptied by the holder; a waiting run only reads it, to say who it
waits for. A holder that writes nothing (plain `flock`) is an unknown process, and its file is left as it is.

A run the holder starts (a benchmark that starts a model) must not wait for its own parent: the holder gives its
children SPARK_LLM_LOCK_HELD=<its pid> (`held_env`), and a run skips the lock only when that variable, read from its
own environment (Settings.env, never os.environ), names the pid the lock file records while the lock is held. A stray
export names no holder and changes nothing. A second BenchLock in the process that holds the lock skips it the same
way (the file records this process's pid): flock would make it wait for itself forever.

The limit, by design: the line of a holder that was killed (SIGKILL) stays until the next package run takes the lock
and overwrites it, so until then a plain-flock holder is named by that stale line."""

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
        if self._pid:
            raise SparkLlmError("internal: the benchmark lock is taken twice")
        if ctx.settings.dry_run:
            return
        path, own = ctx.paths.lock, str(os.getpid())
        ctx.files.mkdir(ctx.paths.home)
        held = ctx.files.lock(path, wait=False)
        if held is None:
            pid, holder = _holder(self._line())
            if pid is not None and pid in (own, ctx.settings.env.get(HELD_VARIABLE)):
                self._pid = pid  # a nested call: the holder is this process or the one that started it
                return
            if not self._wait:
                raise SparkLlmError(f"the benchmark lock is held by {holder}")
            ctx.console.say(f"waiting for the benchmark lock (held by {holder})")
            held = ctx.files.lock(path, wait=True)
            if held is None:
                raise SparkLlmError("internal: a lock taken with wait came back without it")
        self._held, self._pid = held, own
        try:
            ctx.files.write_text(path, f"{own} {self._argv}\n")
        except BaseException:
            self.release()
            raise

    def release(self) -> None:
        """Let the lock go, its line emptied first while it is still held. A nested call lets nothing go; a second
        call, or one without `acquire`, does nothing."""
        held, self._held, self._pid = self._held, None, ""
        if held is None:
            return
        try:
            self._ctx.files.write_text(self._ctx.paths.lock, "")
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
        `{SPARK_LLM_LOCK_HELD: <pid>}` while the lock is held (or skipped for a holder), else nothing."""
        return {HELD_VARIABLE: self._pid} if self._pid else {}
