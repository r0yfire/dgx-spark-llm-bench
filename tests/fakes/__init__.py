"""Fakes of the ports in spark_llm.ports, for the unit tests: `from tests.fakes import FakeCommands, ...`.

They are strict. A query, request or prompt that no test scripted fails the test at once with `pytest.fail`, which
an `except Exception` in the code under test cannot swallow, and the message names what was asked. Setting a fake up
wrongly is a ValueError. Every fake records its calls in order, so a test can check what the code did, and
`unused()` lists scripted answers nobody asked for.

The assignments at the end make mypy prove that each fake is assignable to its port; tests/unit/test_fakes.py also
compares their signatures exactly (mypy does not compare positional parameter names).
"""

from typing import TYPE_CHECKING

from tests.fakes.clock import FakeClock
from tests.fakes.commands import CommandCall, DescribeCall, FakeCommands, QueryCall, RunCall, WhichCall
from tests.fakes.console import ConsoleKind, ConsoleLine, FakeConsole
from tests.fakes.files import MemoryFiles
from tests.fakes.http import FakeHttp, Method, Request
from tests.fakes.processes import FakeProcesses, Launch, StopCall

if TYPE_CHECKING:
    from spark_llm.ports import Clock, Commands, Console, Files, Http, Processes

__all__ = [
    "CommandCall",
    "ConsoleKind",
    "ConsoleLine",
    "DescribeCall",
    "FakeClock",
    "FakeCommands",
    "FakeConsole",
    "FakeHttp",
    "FakeProcesses",
    "Launch",
    "MemoryFiles",
    "Method",
    "QueryCall",
    "Request",
    "RunCall",
    "StopCall",
    "WhichCall",
]

if TYPE_CHECKING:
    _commands: Commands = FakeCommands()
    _files: Files = MemoryFiles()
    _processes: Processes = FakeProcesses()
    _http: Http = FakeHttp()
    _clock: Clock = FakeClock()
    _console: Console = FakeConsole()
