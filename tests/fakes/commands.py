"""FakeCommands: the Commands port with answers scripted per exact argv."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest

from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed
from spark_llm.ports import CommandResult, Quiet
from tests.fakes.answers import Answers


@dataclass(frozen=True)
class QueryCall:
    argv: list[str]
    cwd: Path | None
    env: Environment | None
    input: str | None
    timeout: float | None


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


class FakeCommands:
    """Commands with scripted answers. A query is answered only for its exact argv (the whole list) and fails the test
    otherwise. A run succeeds (status 0) unless a status was scripted for its argv. `which` answers from the mapping
    given; a name not in it is not installed."""

    def __init__(self, *, which: Mapping[str, str] | None = None) -> None:
        self.calls: list[CommandCall] = []
        self._which = dict(which or {})
        self._queries: Answers[tuple[str, ...], CommandResult] = Answers()
        self._runs: Answers[tuple[str, ...], CommandResult] = Answers()

    def answer(
        self, argv: list[str], stdout: str = "", *, stderr: str = "", returncode: int = 0, repeat: bool = False
    ) -> None:
        """Script one answer to the query `argv`. Several for one argv are given out in order; with `repeat`, this
        one answers every later time too."""
        self._queries.add(tuple(argv), CommandResult(returncode, stdout, stderr), repeat=repeat)

    def run_returns(self, argv: list[str], returncode: int, *, stderr: str = "", repeat: bool = False) -> None:
        """Script the exit status of one run of `argv` (in order, like `answer`); `stderr` goes into CommandFailed."""
        self._runs.add(tuple(argv), CommandResult(returncode, "", stderr), repeat=repeat)

    @property
    def queries(self) -> list[QueryCall]:
        return [call for call in self.calls if isinstance(call, QueryCall)]

    @property
    def runs(self) -> list[RunCall]:
        return [call for call in self.calls if isinstance(call, RunCall)]

    @property
    def descriptions(self) -> list[str]:
        return [call.text for call in self.calls if isinstance(call, DescribeCall)]

    def unused(self) -> list[tuple[str, list[str]]]:
        """Scripted answers never given out, one entry each: ("query" or "run", argv)."""
        return [("query", list(key)) for key in self._queries.unused()] + [
            ("run", list(key)) for key in self._runs.unused()
        ]

    def query(
        self,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: Environment | None = None,
        input: str | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        self.calls.append(QueryCall(list(argv), cwd, env, input, timeout))
        result = self._queries.take(tuple(argv))
        if result is None:
            pytest.fail(f"unscripted query: {list(argv)!r}{self._queries.why_none(tuple(argv))}")
        return result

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
        if log is not None and quiet is not Quiet.NONE:
            raise ValueError("a run with a log has nothing on the terminal to quiet")
        if append and log is None:
            raise ValueError("append needs a log")
        self.calls.append(RunCall(list(argv), cwd, env, input, log, append, quiet, check))
        result = self._runs.take(tuple(argv)) or CommandResult(0, "", "")
        if check and result.returncode != 0:
            raise CommandFailed(list(argv), result.returncode, result.stderr)
        return result.returncode

    def describe(self, text: str) -> None:
        self.calls.append(DescribeCall(text))

    def which(self, name: str) -> str | None:
        self.calls.append(WhichCall(name))
        return self._which.get(name)
