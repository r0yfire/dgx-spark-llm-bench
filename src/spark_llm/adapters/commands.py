"""Running programs: SubprocessCommands runs them; DryRunCommands prints the runs a dry run skips and lets the queries
run."""

import contextlib
import errno
import os
import shutil
import signal
import stat
import subprocess
import sys
from pathlib import Path

from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed
from spark_llm.ports import CommandResult, Commands, Console, Quiet


def check_output_options(log: Path | None, append: bool, quiet: Quiet) -> None:
    """The `run` options that contradict each other (Commands.run)."""
    if log is not None and quiet is not Quiet.NONE:
        raise ValueError("a run with a log has nothing on the terminal to quiet")
    if append and log is None:
        raise ValueError("append needs a log")


def _text(data: bytes | None) -> str:
    return (data or b"").decode("utf-8", errors="replace")


def _status(returncode: int) -> int:
    """The shell's `$?`: 128 + N for a program killed by signal N, which subprocess reports as -N."""
    return 128 - returncode if returncode < 0 else returncode


def _cannot_start(program: str, error: OSError) -> tuple[int, str]:
    """The shell's status and message for a program it cannot start: 127 when it is not there, else 126."""
    if isinstance(error, FileNotFoundError):
        return 127, f"{program}: {'No such file or directory' if '/' in program else 'command not found'}\n"
    return 126, f"{program}: {error.strerror or error}\n"


# What a run's quiet sends to /dev/null: run -q and -qq drop stdout; -qq and 2>/dev/null drop stderr.
_NO_STDOUT = frozenset({Quiet.STDOUT, Quiet.ALL})
_NO_STDERR = frozenset({Quiet.ALL, Quiet.STDERR})

# Seconds from the SIGTERM to the SIGKILL when a query runs out of time, as `timeout -k 5` waits.
KILL_AFTER = 5.0


def _signal_group(process: subprocess.Popen[bytes], sig: signal.Signals) -> None:
    """Signal the process group a timed query runs in (its PID: process_group=0). The leader is not reaped yet, so the
    group's ID cannot have been reused; a group already empty is fine."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, sig)


def _bytes(data: object) -> bytes:
    return data if isinstance(data, bytes) else b""


def _time_out(process: subprocess.Popen[bytes]) -> tuple[int, bytes, bytes]:
    """End a query that ran out of time as timeout(1) ends its program: SIGTERM, then SIGCONT, to its whole process
    group, so a wrapper's children end with it; then, as `timeout -k`, SIGKILL to the group when the program is still
    running KILL_AFTER seconds later (or something in the group still holds its output open). The status is 124, or
    137 when the program itself needed the SIGKILL. The output written until the end is kept; reading it stops
    KILL_AFTER seconds after the SIGKILL, so a process outside the group (its own session) holding it open cannot
    hold the query."""
    _signal_group(process, signal.SIGTERM)
    _signal_group(process, signal.SIGCONT)
    try:
        stdout, stderr = process.communicate(timeout=KILL_AFTER)
    except subprocess.TimeoutExpired:
        _signal_group(process, signal.SIGKILL)  # before the leader is reaped, so the group ID is still ours
        try:
            stdout, stderr = process.communicate(timeout=KILL_AFTER)
        except subprocess.TimeoutExpired as late:  # holds everything read so far
            stdout, stderr = _bytes(late.output), _bytes(late.stderr)
            process.wait()  # the program itself got the SIGKILL
    return (137 if process.returncode == -signal.SIGKILL else 124), stdout, stderr


def _folder_error(folder: Path) -> OSError | None:
    """What changing into `folder` fails with, checked before a program starts there; None when it can."""
    try:
        is_dir = stat.S_ISDIR(os.stat(folder).st_mode)
    except OSError as error:
        return error
    if not is_dir:
        return NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(folder))
    if not os.access(folder, os.X_OK):
        return PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(folder))
    return None


class SubprocessCommands:
    """Programs run with subprocess, as the Bash script runs them: an argv (no shell), exactly the environment given
    (or the one this was built with; os.environ is never read), output decoded as UTF-8 with undecodable bytes
    replaced and nothing else changed (no newline translation, as `$(...)` keeps CR), and the shell's statuses."""

    def __init__(self, env: Environment) -> None:
        self._env = env

    def _environment(self, env: Environment | None) -> dict[str, str]:
        return (self._env if env is None else env).as_dict()

    def query(
        self,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: Environment | None = None,
        input: str | None = None,
        timeout: float | None = None,
        stderr_to_stdout: bool = False,
    ) -> CommandResult:
        def result(status: int, stdout: str, stderr: str) -> CommandResult:
            # 2>&1: whatever would be on stderr (a shell message too) is on stdout; the program's own output is
            # already one stream (one pipe for both), in the order it wrote it.
            return (
                CommandResult(status, stdout + stderr, "")
                if stderr_to_stdout
                else CommandResult(status, stdout, stderr)
            )

        if cwd is not None and (error := _folder_error(cwd)) is not None:
            return result(1, "", f"cd: {cwd}: {error.strerror}\n")
        try:
            process = subprocess.Popen(
                argv,
                cwd=cwd,
                env=self._environment(env),
                stdin=None if input is None else subprocess.PIPE,  # None: stdin stays the caller's, as in Bash
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT if stderr_to_stdout else subprocess.PIPE,
                # With a timeout, a process group of its own, as timeout(1) gives the program it runs.
                process_group=None if timeout is None else 0,
            )
        except OSError as error:
            status, message = _cannot_start(argv[0], error)
            return result(status, "", message)
        with process:
            try:
                stdout, stderr = process.communicate(None if input is None else input.encode(), timeout=timeout)
            except subprocess.TimeoutExpired:
                status, stdout, stderr = _time_out(process)
                return result(status, _text(stdout), _text(stderr))
            except BaseException:  # KeyboardInterrupt included: nothing is left running, as subprocess.run does
                if timeout is None:
                    process.kill()
                else:
                    _signal_group(process, signal.SIGKILL)
                raise
        return result(_status(process.returncode), _text(stdout), _text(stderr))

    def run(
        self,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: Environment | None = None,
        input: str | None = None,
        log: Path | None = None,
        append: bool = False,
        quiet: Quiet = Quiet.NONE,
        check: bool = True,
    ) -> int:
        check_output_options(log, append, quiet)
        if cwd is not None and (error := _folder_error(cwd)) is not None:
            raise error
        # `> log 2>&1` or `>> log 2>&1`: opened here, before the program starts, which then writes into it as it runs
        with open(log, "ab" if append else "wb") if log is not None else contextlib.nullcontext() as output:
            stdout = output if output is not None else subprocess.DEVNULL if quiet in _NO_STDOUT else None
            stderr = subprocess.STDOUT if output is not None else subprocess.DEVNULL if quiet in _NO_STDERR else None
            message = ""
            try:
                done = subprocess.run(
                    argv,
                    cwd=cwd,
                    env=self._environment(env),
                    input=None if input is None else input.encode(),
                    stdout=stdout,
                    stderr=stderr,
                )
                status = _status(done.returncode)
            except OSError as error:  # the shell prints this where the program's stderr would have gone
                status, message = _cannot_start(argv[0], error)
                if output is not None:
                    output.write(message.encode())
                elif quiet not in _NO_STDERR:
                    sys.stderr.write(message)
                    sys.stderr.flush()
        if check and status != 0:
            raise CommandFailed(list(argv), status, message, shown=True)  # message: written above
        return status

    def describe(self, text: str) -> None:
        """Nothing: a description is printed only under dry run (DryRunCommands)."""

    def which(self, name: str) -> str | None:
        return shutil.which(name, path=os.pathsep.join(os.get_exec_path(self._env.as_dict())))


class DryRunCommands:
    """The Bash script under --dry-run: a run prints `+ ` and its argv joined with single spaces (Bash `run`:
    printf '+ %s\\n' "$*") on stdout, then ` > <log>` (` >> <log>` with `append`) for a logged one, as the script
    prints its logged commands by hand, and returns 0; queries and `which` still run, through `inner`."""

    def __init__(self, inner: Commands, console: Console) -> None:
        self._inner = inner
        self._console = console

    def query(
        self,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: Environment | None = None,
        input: str | None = None,
        timeout: float | None = None,
        stderr_to_stdout: bool = False,
    ) -> CommandResult:
        if stderr_to_stdout:
            return self._inner.query(argv, cwd=cwd, env=env, input=input, timeout=timeout, stderr_to_stdout=True)
        # Passed on only when asked, so an inner Commands written before the option existed (the parity harness's
        # guard) still answers every other query.
        return self._inner.query(argv, cwd=cwd, env=env, input=input, timeout=timeout)

    def run(
        self,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: Environment | None = None,
        input: str | None = None,
        log: Path | None = None,
        append: bool = False,
        quiet: Quiet = Quiet.NONE,
        check: bool = True,
    ) -> int:
        check_output_options(log, append, quiet)
        redirect = "" if log is None else f" {'>>' if append else '>'} {log}"
        self._console.info("+ " + " ".join(argv) + redirect)
        return 0

    def describe(self, text: str) -> None:
        self._console.info(f"+ {text}")

    def which(self, name: str) -> str | None:
        return self._inner.which(name)
