"""The real adapters behind the ports in spark_llm.ports. cli.py builds them; nothing else does."""

from typing import TYPE_CHECKING

from spark_llm.adapters.clock import SystemClock
from spark_llm.adapters.commands import DryRunCommands, SubprocessCommands
from spark_llm.adapters.console import TerminalConsole
from spark_llm.adapters.files import DryRunFiles, LocalFiles
from spark_llm.adapters.http import UrllibHttp
from spark_llm.adapters.processes import LinuxProcesses

if TYPE_CHECKING:
    from spark_llm.environment import Environment
    from spark_llm.ports import Clock, Commands, Console, Files, Http, Processes

__all__ = [
    "DryRunCommands",
    "DryRunFiles",
    "LinuxProcesses",
    "LocalFiles",
    "SubprocessCommands",
    "SystemClock",
    "TerminalConsole",
    "UrllibHttp",
]

if TYPE_CHECKING:  # mypy proves each adapter assignable to its port
    _console: Console = TerminalConsole(yes=False)
    _commands: Commands = SubprocessCommands(Environment())
    _dry_commands: Commands = DryRunCommands(_commands, _console)
    _files: Files = LocalFiles()
    _dry_files: Files = DryRunFiles(_files)
    _clock: Clock = SystemClock()
    _processes: Processes = LinuxProcesses(_commands, _files, _clock, _console, dry_run=False)
    _http: Http = UrllibHttp()
