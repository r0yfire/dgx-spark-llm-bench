"""FakeCommands: the Commands port with answers scripted per exact argv."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True)
class DescribeCall:
    text: str


@dataclass(frozen=True)
class WhichCall:
    name: str


type CommandCall = QueryCall | RunCall | DescribeCall | WhichCall

# What an answer is scripted for: the exact argv, working folder and standard input (None included). The environment is
# recorded, never matched.
type _Key = tuple[tuple[str, ...], Path | None, str | None]


def _merged(result: CommandResult, stderr_to_stdout: bool) -> CommandResult:
    """A query's answer as `2>&1` gives it: the scripted stdout, then the scripted stderr, all on stdout."""
    if not stderr_to_stdout:
        return result
    return CommandResult(result.returncode, result.stdout + result.stderr, "")


def _shown(cwd: Path | None, input: str | None) -> str:
    text = repr(input) if input is None or len(input) <= 80 else f"{input[:80]!r}... ({len(input)} characters)"
    return f"cwd={cwd!r} input={text}"


class FakeCommands:
    """Commands with scripted answers. A query is answered only when its argv (the whole list), `cwd` and `input` are
    exactly those of a scripted answer (None included) and fails the test otherwise; the environment is recorded, not
    matched. A query with `stderr_to_stdout` gets the scripted stdout, then the scripted stderr, as its stdout (a
    test that needs another interleaving scripts it all as stdout). A run exits 0 unless a status was scripted for
    the same three. `which` answers from the mapping given; a name not in it is not installed.

    With `files`, the MemoryFiles the other fakes of the test share, it acts on that machine: a query whose `cwd` is
    not a folder there fails as `cd` does (status 1, nothing scripted needed), a run raises what the real call raises,
    and a run's log is created, truncated or appended there with the scripted output, raising what the real calls
    raise when a folder is missing. Without it nothing is checked or written."""

    def __init__(self, *, which: Mapping[str, str] | None = None, files: MemoryFiles | None = None) -> None:
        self.calls: list[CommandCall] = []
        self._which = dict(which or {})
        self._files = files
        self._queries: Answers[_Key, CommandResult] = Answers()
        self._runs: Answers[_Key, CommandResult] = Answers()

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
    ) -> None:
        """Script one answer to the query `argv` run in `cwd` with `input` on stdin. Several for the same three are
        given out in order; with `repeat`, this one answers every later time too."""
        self._queries.add((tuple(argv), cwd, input), CommandResult(returncode, stdout, stderr), repeat=repeat)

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
    ) -> None:
        """Script one run of `argv` in `cwd` with `input` (in order, like `answer`): its exit status and the output a
        log gets (`stdout` then `stderr`, with `files`). As with the real adapter, a failing run's CommandFailed has
        stderr "" and shown=True (the program's stderr went to the terminal or the log): code that reads a failing
        program's stderr uses a query (`answer`)."""
        self._runs.add((tuple(argv), cwd, input), CommandResult(returncode, stdout, stderr), repeat=repeat)

    @property
    def queries(self) -> list[QueryCall]:
        return [call for call in self.calls if isinstance(call, QueryCall)]

    @property
    def runs(self) -> list[RunCall]:
        return [call for call in self.calls if isinstance(call, RunCall)]

    @property
    def descriptions(self) -> list[str]:
        return [call.text for call in self.calls if isinstance(call, DescribeCall)]

    def unused(self) -> list[tuple[str, list[str], Path | None, str | None]]:
        """Scripted answers never given out, one entry each: ("query" or "run", argv, cwd, input)."""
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
    ) -> CommandResult:
        self.calls.append(QueryCall(list(argv), cwd, env, input, timeout, stderr_to_stdout))
        try:
            self._enter(cwd)
        except OSError as error:  # ( cd "$DIR" && ... ): the cd fails and the program never runs
            return _merged(CommandResult(1, "", f"cd: {cwd}: {error.strerror}\n"), stderr_to_stdout)
        key = (tuple(argv), cwd, input)
        result = self._queries.take(key)
        if result is None:
            near = [_shown(c, i) for a, c, i in self._queries.scripted() if a == key[0] and (c, i) != (cwd, input)]
            pytest.fail(
                f"unscripted query: {list(argv)!r} {_shown(cwd, input)}{self._queries.why_none(key)}"
                + (f"; scripted for this argv: {'; '.join(near)}" if near else "")
            )
        return _merged(result, stderr_to_stdout)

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
        check_output_options(log, append, quiet)  # the adapter's own rules, before anything is recorded
        self.calls.append(RunCall(list(argv), cwd, env, input, log, append, quiet, check))
        self._enter(cwd)
        before = self._open_log(log, append)
        result = self._runs.take((tuple(argv), cwd, input)) or CommandResult(0, "", "")
        if self._files is not None and log is not None and result.stdout + result.stderr:
            self._files.write_text(log, before + result.stdout + result.stderr)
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
