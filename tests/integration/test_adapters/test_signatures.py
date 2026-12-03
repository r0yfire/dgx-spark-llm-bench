"""Every adapter has its port's exact signatures (mypy does not compare parameter names)."""

import inspect

import pytest

from spark_llm import ports
from spark_llm.adapters import (
    DryRunCommands,
    DryRunFiles,
    LinuxProcesses,
    LocalFiles,
    SubprocessCommands,
    SystemClock,
    TerminalConsole,
    UrllibHttp,
)


@pytest.mark.parametrize(
    ("port", "adapter"),
    [
        (ports.Commands, SubprocessCommands),
        (ports.Commands, DryRunCommands),
        (ports.Files, LocalFiles),
        (ports.Files, DryRunFiles),
        (ports.Processes, LinuxProcesses),
        (ports.Http, UrllibHttp),
        (ports.Clock, SystemClock),
        (ports.Console, TerminalConsole),
    ],
)
def test_adapter_has_the_exact_signatures_of_its_port(port: type, adapter: type) -> None:
    methods = [name for name, value in vars(port).items() if inspect.isfunction(value) and not name.startswith("_")]

    assert methods
    for name in methods:
        assert inspect.signature(getattr(adapter, name)) == inspect.signature(getattr(port, name)), name
