"""Running programs: SubprocessCommands runs them; DryRunCommands prints the runs a dry run skips and lets the queries
run."""

import contextlib
import errno
import os
import re
import select
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, TextIO

from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed
from spark_llm.ports import CommandResult, Commands, Console, Quiet


def check_output_options(
    log: Path | None,
    append: bool,
    quiet: Quiet,
    stdout_to_stderr: bool = False,
    show_matching: re.Pattern[bytes] | None = None,
    input: str | None = None,
) -> None:
    """The `run` options that contradict each other (Commands.run): one check for the real adapter, the dry run and
    the fake, so a call the real run refuses is refused under --dry-run too."""
    if log is not None and quiet is not Quiet.NONE:
        raise ValueError("a run with a log has nothing on the terminal to quiet")
    if append and log is None:
        raise ValueError("append needs a log")
    if stdout_to_stderr and (log is not None or quiet is not Quiet.NONE):
        raise ValueError("stdout_to_stderr sends stdout to the terminal's stderr: not with a log or a quiet")
    if show_matching is not None and log is None:
        raise ValueError("show_matching shows lines of what goes into a log: it needs a log")
    if show_matching is not None and input is not None:
        raise ValueError("a run whose lines are shown as they come takes no input text")


def _text(data: bytes | None) -> str:
    return (data or b"").decode("utf-8", errors="replace")


def _status(returncode: int) -> int:
    """The shell's `$?`: 128 + N for a program killed by signal N, which subprocess reports as -N."""
    return 128 - returncode if returncode < 0 else returncode


def _cannot_start(program: str, error: OSError) -> tuple[int, str]:
    """The shell's status and message for a program it cannot start: 127 when it is not there, else 126. bash puts
    its own `<script>: line <n>: ` before the message (listed: differences.toml, missing-program-message)."""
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


def _flush() -> None:
    """Flush the run's own streams, so a program writing to the same terminal comes after what was printed."""
    for stream in (sys.stdout, sys.stderr):
        stream.flush()


def _show(stream: TextIO, text: str) -> None:
    """Write a message the shell would print (on the stream the program's output goes to) and flush it."""
    if text:
        stream.write(text)
        stream.flush()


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


def _in_its_own_group(process: subprocess.Popen[bytes]) -> bool:
    """Whether the program `run` started has moved itself into a process group of its own, which it leads (timeout(1)
    does, unless --foreground: GNU's and BSD's call setpgid(0, 0)), so the terminal's Ctrl-C never reaches it. Its
    group ID is then its PID, which cannot have been reused: it is not reaped yet. A program already gone is not."""
    try:
        return os.getpgid(process.pid) == process.pid != os.getpgrp()
    except ProcessLookupError, PermissionError:
        return False


def _settle(
    process: subprocess.Popen[bytes], *, own_group: bool, deadline: float | None, terminated_at: float | None = None
) -> None:
    """Ctrl-C reached the run while `process` ran: let the program finish handling it, as bash waits for its
    foreground program (`run`, spark-llm.sh 193-197), so an interrupted `hf download` or `docker` cleans up; the
    caller then raises the KeyboardInterrupt on. The terminal's Ctrl-C reaches every process of the foreground group:
    a program in the run's own group got that SIGINT itself, and a second one from here would cut its cleanup short
    (a Python program's second KeyboardInterrupt, docker's forced stop), so it is only waited for. A program in a
    process group of its own (`own_group`: a timed query, as timeout(1) runs it, or a run whose program moved into
    one, timeout(1) itself) never got it, so the SIGINT is sent to that group, now and on every later Ctrl-C, and a
    timed query's program still ends at `deadline` as a timed query does (a run has none: timeout(1) keeps its own).
    Meanwhile its stdin is closed and its output read and dropped (a query's result is never used once
    interrupted), so it never blocks on a full pipe. Further Ctrl-Cs only wait on, as bash's do. `terminated_at`: when
    a timed query's program already got its SIGTERM (a Ctrl-C inside _time_out's kill grace), so its SIGKILL still
    comes KILL_AFTER seconds after that, as `timeout -k` keeps its alarm through a Ctrl-C (review of Task 11, F3)."""
    if own_group:
        _signal_group(process, signal.SIGINT)
    if process.stdin is not None:
        with contextlib.suppress(OSError):
            process.stdin.close()
    streams = (process.stdout, process.stderr)
    readers = [stream.fileno() for stream in streams if stream is not None and not stream.closed]
    while True:
        try:
            if process.poll() is not None:
                return
            if readers:
                ready, _, _ = select.select(readers, [], [], 0.05)
                for fd in ready:
                    if not os.read(fd, 65536):
                        readers.remove(fd)
            else:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=0.05)
            now = time.monotonic()
            if deadline is not None and terminated_at is None and now >= deadline:
                _signal_group(process, signal.SIGTERM)  # its time is up: as _time_out ends it
                _signal_group(process, signal.SIGCONT)
                terminated_at = now
            elif terminated_at is not None and now >= terminated_at + KILL_AFTER:
                _signal_group(process, signal.SIGKILL)
                process.wait()
                return
        except KeyboardInterrupt:
            if own_group:
                _signal_group(process, signal.SIGINT)


def _show_bytes(data: bytes) -> None:
    """Write `data` to the run's own stdout, as it is (grep writes a matching line's bytes), and flush it."""
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:
        _show(sys.stdout, data.decode("utf-8", errors="replace"))
        return
    buffer.write(data)
    buffer.flush()


def _relay(process: subprocess.Popen[bytes], output: IO[bytes], pattern: re.Pattern[bytes]) -> None:
    """`| tee <log> | grep -a -E <pattern>`: what the program writes into its pipe, written to `output` as it comes,
    and each line `pattern` finds a match in to the run's own stdout, a newline added to a last line without one."""
    assert process.stdout is not None
    pending = b""
    while chunk := os.read(process.stdout.fileno(), 65536):
        output.write(chunk)
        output.flush()
        pending += chunk
        *complete, pending = pending.split(b"\n")
        for line in complete:
            if pattern.search(line):
                _show_bytes(line + b"\n")
    if pending and pattern.search(pending):
        _show_bytes(pending + b"\n")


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
        input_file: Path | None = None,
        show_stdout: bool = False,
        show_stderr: bool = False,
    ) -> CommandResult:
        if input is not None and input_file is not None:
            raise ValueError("a program reads input or input_file on its stdin, not both")
        if show_stderr and stderr_to_stdout:
            raise ValueError("a program's stderr goes to the terminal or into its stdout, not both")

        def result(status: int, stdout: str, stderr: str) -> CommandResult:
            # The program's own output is already where it goes (a pipe read here, or the terminal); `stderr` here is
            # what the shell would say (it cannot start the program, cd fails, the redirection fails), which goes
            # where the program's stderr goes. 2>&1: whatever would be on stderr is on stdout.
            if stderr_to_stdout:
                stdout, stderr = stdout + stderr, ""
            if show_stdout:
                _show(sys.stdout, stdout)
                stdout = ""
            if show_stderr:
                _show(sys.stderr, stderr)
                stderr = ""
            return CommandResult(status, stdout, stderr)

        if cwd is not None and (error := _folder_error(cwd)) is not None:
            return result(1, "", f"cd: {cwd}: {error.strerror}\n")
        with contextlib.ExitStack() as stack:
            stdin: int | None = None if input is None else subprocess.PIPE  # None: the caller's, as in Bash
            if input_file is not None:
                try:
                    stdin = stack.enter_context(open(input_file, "rb")).fileno()  # `< "$f"`, before the program runs
                except OSError as error:
                    return result(1, "", f"{input_file}: {error.strerror}\n")
            try:
                _flush()  # what the run printed comes before what the program prints there
                process = subprocess.Popen(
                    argv,
                    cwd=cwd,
                    env=self._environment(env),
                    stdin=stdin,
                    stdout=None if show_stdout else subprocess.PIPE,  # None: the run's own stdout, as given
                    stderr=subprocess.STDOUT if stderr_to_stdout else None if show_stderr else subprocess.PIPE,
                    # With a timeout, a process group of its own, as timeout(1) gives the program it runs.
                    process_group=None if timeout is None else 0,
                )
            except OSError as error:
                status, message = _cannot_start(argv[0], error)
                return result(status, "", message)
            stack.close()  # the program holds its own copy of the file
            deadline = None if timeout is None else time.monotonic() + timeout
            with process:
                try:
                    stdout, stderr = process.communicate(None if input is None else input.encode(), timeout=timeout)
                except subprocess.TimeoutExpired:
                    terminated_at = time.monotonic()  # _time_out's SIGTERM, now
                    try:
                        status, stdout, stderr = _time_out(process)
                    except KeyboardInterrupt:  # inside the kill grace: the SIGKILL still comes, as timeout -k's
                        _settle(process, own_group=True, deadline=deadline, terminated_at=terminated_at)
                        raise
                    return result(status, _text(stdout), _text(stderr))
                except KeyboardInterrupt:
                    _settle(process, own_group=timeout is not None, deadline=deadline)
                    raise
                except BaseException:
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
        input_file: Path | None = None,
        log: Path | None = None,
        append: bool = False,
        quiet: Quiet = Quiet.NONE,
        stdout_to_stderr: bool = False,
        check: bool = True,
        show_matching: re.Pattern[bytes] | None = None,
    ) -> int:
        check_output_options(log, append, quiet, stdout_to_stderr, show_matching, input)
        if input is not None and input_file is not None:
            raise ValueError("a program reads input or input_file on its stdin, not both")
        if cwd is not None and (error := _folder_error(cwd)) is not None:
            raise error
        # `> log 2>&1` or `>> log 2>&1`: opened here, before the program starts, which then writes into it as it runs;
        # then `< "$f"`, as the shell opens its redirections, left to right
        with (
            open(log, "ab" if append else "wb") if log is not None else contextlib.nullcontext() as output,
            contextlib.ExitStack() as stack,
        ):
            # `>&2`: the program's stdout on the run's own stderr (file descriptor 2, as the program inherits it); with
            # show_matching, a pipe read here (`2>&1 | tee ...`)
            stdout: IO[bytes] | int | None = (
                output if output is not None else subprocess.DEVNULL if quiet in _NO_STDOUT else None
            )
            stdout = 2 if stdout_to_stderr else subprocess.PIPE if show_matching is not None else stdout
            stderr = subprocess.STDOUT if output is not None else subprocess.DEVNULL if quiet in _NO_STDERR else None
            status, message = 0, ""
            stdin: int | None = None if input is None else subprocess.PIPE
            if input_file is not None:
                try:
                    stdin = stack.enter_context(open(input_file, "rb")).fileno()
                except OSError as error:  # the redirection fails: the program never runs
                    status, message = 1, f"{input_file}: {error.strerror}\n"
            if not message:
                if show_matching is not None:
                    _flush()  # what the run printed comes before the lines shown
                try:
                    process = subprocess.Popen(
                        argv,
                        cwd=cwd,
                        env=self._environment(env),
                        stdin=stdin,
                        stdout=stdout,
                        stderr=stderr,
                    )
                except OSError as error:
                    status, message = _cannot_start(argv[0], error)
                else:
                    with process:
                        try:
                            if show_matching is not None and output is not None:
                                _relay(process, output, show_matching)
                                process.wait()
                            else:
                                process.communicate(None if input is None else input.encode())
                        except KeyboardInterrupt:  # Ctrl-C: the program finishes handling it first, as under bash
                            # (a program in a group of its own gets it from here: checkpoint 5, F5)
                            _settle(process, own_group=_in_its_own_group(process), deadline=None)
                            raise
                        except BaseException:
                            process.kill()
                            raise
                    status = _status(process.returncode)
            if message:  # the shell prints it where the program's stderr would have gone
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
        input_file: Path | None = None,
        show_stdout: bool = False,
        show_stderr: bool = False,
    ) -> CommandResult:
        return self._inner.query(
            argv,
            cwd=cwd,
            env=env,
            input=input,
            timeout=timeout,
            stderr_to_stdout=stderr_to_stdout,
            input_file=input_file,
            show_stdout=show_stdout,
            show_stderr=show_stderr,
        )

    def run(
        self,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: Environment | None = None,
        input: str | None = None,
        input_file: Path | None = None,
        log: Path | None = None,
        append: bool = False,
        quiet: Quiet = Quiet.NONE,
        stdout_to_stderr: bool = False,
        check: bool = True,
        show_matching: re.Pattern[bytes] | None = None,
    ) -> int:
        check_output_options(log, append, quiet, stdout_to_stderr, show_matching, input)
        if input is not None and input_file is not None:
            raise ValueError("a program reads input or input_file on its stdin, not both")
        # The line never shows a stdin file: no `run` of the oracle has one (run.sh's `< /dev/null` is a direct call,
        # made only in a real run).
        redirect = "" if log is None else f" {'>>' if append else '>'} {log}"
        self._console.info("+ " + " ".join(argv) + redirect)
        return 0

    def describe(self, text: str) -> None:
        self._console.info(f"+ {text}")

    def which(self, name: str) -> str | None:
        return self._inner.which(name)
