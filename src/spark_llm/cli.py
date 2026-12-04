"""The spark-llm command line, and the composition root: the only place the real adapters are built."""

import argparse
import contextlib
import dataclasses
import locale
import os
import sys
from collections.abc import Callable, Mapping, Sequence

from spark_llm import __version__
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
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError, UsageError
from spark_llm.ports import Clock, Commands, Console, Files, Http, Processes
from spark_llm.registry import Registry
from spark_llm.settings import Settings

PROG = "spark-llm"

Handler = Callable[[argparse.Namespace], int]


@dataclasses.dataclass(frozen=True)
class Ports:
    """The adapters one run gets: everything that touches the machine."""

    commands: Commands
    files: Files
    http: Http
    clock: Clock
    console: Console
    processes: Processes


# Builds a run's adapters from its settings. main() takes one, so a caller (the parity harness) can give a run
# adapters that answer from a scripted world; without one, real_ports.
type PortsFactory = Callable[[Settings], Ports]


def real_ports(settings: Settings) -> Ports:
    """The real adapters for a run: programs get the run's own environment (settings.env), and native servers are
    found and stopped as the dry run allows (LinuxProcesses checks it itself). Not yet wrapped for dry run: for_run
    does that."""
    console = TerminalConsole(yes=settings.yes)
    commands = SubprocessCommands(Environment.inherit(settings.env))
    files = LocalFiles()
    clock = SystemClock()
    processes = LinuxProcesses(commands, files, clock, console, dry_run=settings.dry_run)
    return Ports(commands, files, UrllibHttp(), clock, console, processes)


def for_run(settings: Settings, ports: Ports) -> Ports:
    """`ports` as the run uses them: under dry run, a command run only prints its `+ ` line and no file is changed
    (DryRunCommands, DryRunFiles); queries and reads still go through."""
    if not settings.dry_run:
        return ports
    return dataclasses.replace(
        ports, commands=DryRunCommands(ports.commands, ports.console), files=DryRunFiles(ports.files)
    )


def collation_name(env: Mapping[str, str]) -> str:
    """The collation `env` names, as setlocale(LC_COLLATE, "") reads it from a process's own environment: LC_ALL, then
    LC_COLLATE, then LANG, an empty value counting as unset; none of them is the C locale."""
    for name in ("LC_ALL", "LC_COLLATE", "LANG"):
        if env.get(name):
            return env[name]
    return "C"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG, description="Install, serve, benchmark and clean up open-weight models on an NVIDIA DGX Spark."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    listing = commands.add_parser("list", help="models and the engines each one runs on")
    listing.set_defaults(handler=_list)
    return parser


def _list(_args: argparse.Namespace) -> int:
    # Reads only the packaged declarations: no Docker, no state folder, no settings.
    for line in Registry.load().list_lines():
        print(line)
    return 0


def _dispatch(args: argparse.Namespace) -> int:
    handler: Handler | None = getattr(args, "handler", None)
    if handler is None:
        raise UsageError(f"no command given (see {PROG} --help)")
    return handler(args)


def _set_collation(env: Mapping[str, str] | None) -> None:
    # Sort names as bash sorts a glob's expansions: by the collation the environment names (ports.glob_sort_key).
    # Bash falls back to the C locale when that one is not installed, and so does this.
    if env is None:
        with contextlib.suppress(locale.Error):
            locale.setlocale(locale.LC_COLLATE, "")
        return
    try:
        locale.setlocale(locale.LC_COLLATE, collation_name(env))
    except locale.Error:
        locale.setlocale(locale.LC_COLLATE, "C")


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    ports: PortsFactory | None = None,
) -> int:
    """Run spark-llm and return its exit status. `env` is the run's environment (default os.environ, which is read
    nowhere else) and `ports` builds its adapters (default real_ports); a handler finds them as `args.env` and
    `args.ports`."""
    _set_collation(env)
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # --help, --version and argparse's own usage errors (status 2)
        return exc.code if isinstance(exc.code, int) else 0
    args.env = os.environ if env is None else env
    args.ports = real_ports if ports is None else ports
    try:
        return _dispatch(args)
    except SparkLlmError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
