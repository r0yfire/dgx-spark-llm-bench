"""FakeCommands: the Commands port with answers scripted per exact argv."""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import pytest

from spark_llm.adapters.commands import check_output_options
from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed
from spark_llm.ports import CommandResult, Quiet
from tests.fakes.answers import Answers
from tests.fakes.files import MemoryFiles


@dataclass(frozen=True)
class QueryCall:
    argv: list[str]
    cwd: Path | None
    env: Environment | None
    input: str | None
    timeout: float | None
    stderr_to_stdout: bool = False
    input_file: Path | None = None
    show_stdout: bool = False
    show_stderr: bool = False


@dataclass(frozen=True)
class RunCall:
    argv: list[str]
    cwd: Path | None
    env: Environment | None
    input: str | None
    log: Path | None
    append: bool
    quiet: Quiet
    check: bool
    input_file: Path | None = None
    stdout_to_stderr: bool = False
    show_matching: re.Pattern[bytes] | None = None


@dataclass(frozen=True)
class DescribeCall:
    text: str


@dataclass(frozen=True)
class WhichCall:
    name: str


type CommandCall = QueryCall | RunCall | DescribeCall | WhichCall

# What an answer is scripted for: the exact argv, working folder and standard input (None included): the text given as
# `input`, or the file given as `input_file` (a Path, so the two never compare equal). The environment is recorded,
# never matched.
type _Stdin = str | Path | None
type _Key = tuple[tuple[str, ...], Path | None, _Stdin]
# A scripted run: its result, and what it does to the machine when it is taken (a program writing a file).
type _Run = tuple[CommandResult, Callable[[], object] | None]


def _merged(result: CommandResult, stderr_to_stdout: bool) -> CommandResult:
    """A query's answer as `2>&1` gives it: the scripted stdout, then the scripted stderr, all on stdout."""
    if not stderr_to_stdout:
        return result
    return CommandResult(result.returncode, result.stdout + result.stderr, "")


class _Terminal(Protocol):
    def program_output(self, stream: Literal["out", "err"], text: str) -> None: ...


def _stdin(input: str | None, input_file: Path | None) -> _Stdin:
    if input is not None and input_file is not None:
        raise ValueError("a program reads input or input_file on its stdin, not both")
    return input_file if input_file is not None else input


def _shown(cwd: Path | None, stdin: _Stdin) -> str:
    if isinstance(stdin, Path):
        return f"cwd={cwd!r} input_file={stdin!r}"
    text = repr(stdin) if stdin is None or len(stdin) <= 80 else f"{stdin[:80]!r}... ({len(stdin)} characters)"
    return f"cwd={cwd!r} input={text}"


class FakeCommands:
    """Commands with scripted answers. A query is answered only when its argv (the whole list), `cwd` and stdin (its
    `input`, or its `input_file`) are exactly those of a scripted answer (None included) and fails the test otherwise;
    the environment is recorded, not matched. A query with `stderr_to_stdout` gets the scripted stdout, then the
    scripted stderr, as its stdout (a test that needs another interleaving scripts it all as stdout). A run exits 0
    unless a status was scripted for the same three. `which` answers from the mapping given; a name not in it is
    not installed.

    With `files`, the MemoryFiles the other fakes of the test share, it acts on that machine: a query whose `cwd` is
    not a folder there fails as `cd` does (status 1, nothing scripted needed), a query whose `input_file` is not there
    fails as a redirection does (status 1; a run's `input_file` is recorded and matched, never looked for), a run
    raises what the real call raises, a run's log is created, truncated or appended there with the scripted output,
    raising what the real calls raise when a folder is missing, and a scripted run's `effect` changes it. Without it
    nothing is checked or written.

    A stream a query shows (`show_stdout`, `show_stderr`) is left out of its result, as with the real adapter, and,
    with `console` (the FakeConsole of the test), handed to it raw (`program_output`: "out" or "err", no newline
    added), so a test sees it in order with the run's other lines; without a console it goes nowhere. A run without a
    log hands it its scripted stdout ("out", or "err" with `stdout_to_stderr`), then its scripted stderr ("err"), less
    what its `quiet` drops; a run with `show_matching` hands it, as one "out", the lines of its scripted stdout then
    stderr (as one stream) that the pattern finds a match in, each with its newline."""

    def __init__(
        self,
        *,
        which: Mapping[str, str] | None = None,
        files: MemoryFiles | None = None,
        console: _Terminal | None = None,
    ) -> None:
        self.calls: list[CommandCall] = []
        self._which = dict(which or {})
        self._files = files
        self._console = console
        self._queries: Answers[_Key, CommandResult] = Answers()
        self._runs: Answers[_Key, _Run] = Answers()

    def answer(
        self,
        argv: list[str],
        stdout: str = "",
        *,
        cwd: Path | None = None,
        input: str | None = None,
        stderr: str = "",
        returncode: int = 0,
        repeat: bool = False,
        input_file: Path | None = None,
    ) -> None:
        """Script one answer to the query `argv` run in `cwd` with `input` (or the file `input_file`) on stdin. Several
        for the same three are given out in order; with `repeat`, this one answers every later time too."""
        key = (tuple(argv), cwd, _stdin(input, input_file))
        self._queries.add(key, CommandResult(returncode, stdout, stderr), repeat=repeat)

    def run_returns(
        self,
        argv: list[str],
        returncode: int,
        *,
        cwd: Path | None = None,
        input: str | None = None,
        stdout: str = "",
        stderr: str = "",
        repeat: bool = False,
        effect: Callable[[], object] | None = None,
        input_file: Path | None = None,
    ) -> None:
        """Script one run of `argv` in `cwd` with `input` (or the file `input_file`) on stdin (in order, like `answer`):
        its exit status, the output a log gets (`stdout` then `stderr`, with `files`) and its `effect`, called when the
        run is taken, before it returns (what the program does to the machine: curl writing a file). As with the real
        adapter, a failing run's CommandFailed has stderr "" and shown=True (the program's stderr went to the terminal
        or the log): code that reads a failing program's stderr uses a query (`answer`)."""
        key = (tuple(argv), cwd, _stdin(input, input_file))
        self._runs.add(key, (CommandResult(returncode, stdout, stderr), effect), repeat=repeat)

    @property
    def queries(self) -> list[QueryCall]:
        return [call for call in self.calls if isinstance(call, QueryCall)]

    @property
    def runs(self) -> list[RunCall]:
        return [call for call in self.calls if isinstance(call, RunCall)]

    @property
    def descriptions(self) -> list[str]:
        return [call.text for call in self.calls if isinstance(call, DescribeCall)]

    def unused(self) -> list[tuple[str, list[str], Path | None, _Stdin]]:
        """Scripted answers never given out, one entry each: ("query" or "run", argv, cwd, stdin), stdin being the
        `input` text or the `input_file` Path."""
        return [("query", list(argv), cwd, input) for argv, cwd, input in self._queries.unused()] + [
            ("run", list(argv), cwd, input) for argv, cwd, input in self._runs.unused()
        ]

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
        stdin = _stdin(input, input_file)  # both: the adapter's ValueError, before anything is recorded
        if show_stderr and stderr_to_stdout:
            raise ValueError("a program's stderr goes to the terminal or into its stdout, not both")
        self.calls.append(
            QueryCall(list(argv), cwd, env, input, timeout, stderr_to_stdout, input_file, show_stdout, show_stderr)
        )

        def given(result: CommandResult) -> CommandResult:
            merged = _merged(result, stderr_to_stdout)
            stdout, stderr = merged.stdout, merged.stderr
            if show_stdout:
                self._show("out", stdout)
                stdout = ""
            if show_stderr:
                self._show("err", stderr)
                stderr = ""
            return CommandResult(merged.returncode, stdout, stderr)

        try:
            self._enter(cwd)
        except OSError as error:  # ( cd "$DIR" && ... ): the cd fails and the program never runs
            return given(CommandResult(1, "", f"cd: {cwd}: {error.strerror}\n"))
        if input_file is not None and self._files is not None and not self._files.exists(input_file):
            # `< "$f"` fails before the program runs
            return given(CommandResult(1, "", f"{input_file}: No such file or directory\n"))
        key = (tuple(argv), cwd, stdin)
        result = self._queries.take(key)
        if result is None:
            near = [_shown(c, i) for a, c, i in self._queries.scripted() if a == key[0] and (c, i) != (cwd, stdin)]
            pytest.fail(
                f"unscripted query: {list(argv)!r} {_shown(cwd, stdin)}{self._queries.why_none(key)}"
                + (f"; scripted for this argv: {'; '.join(near)}" if near else "")
            )
        return given(result)

    def _show(self, stream: Literal["out", "err"], text: str) -> None:
        if text and self._console is not None:
            self._console.program_output(stream, text)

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
        check_output_options(
            log, append, quiet, stdout_to_stderr, show_matching
        )  # the adapter's own rules, before anything is recorded
        if input is not None and show_matching is not None:
            raise ValueError("a run whose lines are shown as they come takes no input text")
        stdin = _stdin(input, input_file)
        self.calls.append(
            RunCall(list(argv), cwd, env, input, log, append, quiet, check, input_file, stdout_to_stderr, show_matching)
        )
        self._enter(cwd)
        before = self._open_log(log, append)
        result, effect = self._runs.take((tuple(argv), cwd, stdin)) or (CommandResult(0, "", ""), None)
        if effect is not None:
            effect()
        if self._files is not None and log is not None and result.stdout + result.stderr:
            self._files.write_text(log, before + result.stdout + result.stderr)
        if show_matching is not None:  # 2>&1 | tee <log> | grep: the matching lines on the terminal
            stream = (result.stdout + result.stderr).encode()
            pieces = stream.removesuffix(b"\n").split(b"\n") if stream else []
            self._show("out", b"".join(line + b"\n" for line in pieces if show_matching.search(line)).decode())
        if log is None:  # the terminal, less what quiet drops; `>&2` puts stdout on stderr
            self._show(
                "err" if stdout_to_stderr else "out", "" if quiet in (Quiet.STDOUT, Quiet.ALL) else result.stdout
            )
            self._show("err", "" if quiet in (Quiet.ALL, Quiet.STDERR) else result.stderr)
        if check and result.returncode != 0:
            raise CommandFailed(list(argv), result.returncode, "", shown=True)  # the stderr went to the log
        return result.returncode

    def describe(self, text: str) -> None:
        self.calls.append(DescribeCall(text))

    def which(self, name: str) -> str | None:
        self.calls.append(WhichCall(name))
        return self._which.get(name)

    def _enter(self, cwd: Path | None) -> None:
        """A program cannot start in a folder that is not there: subprocess raises before it runs."""
        if self._files is not None and cwd is not None:
            self._files.require_folder(cwd)

    def _open_log(self, log: Path | None, append: bool) -> str:
        """Open the log as the adapter does before the program starts (create, truncate unless `append`); returns what
        it holds then."""
        if self._files is None or log is None:
            return ""
        before = self._files.read_text(log) if append and self._files.is_file(log) else ""
        self._files.write_text(log, before)
        return before
