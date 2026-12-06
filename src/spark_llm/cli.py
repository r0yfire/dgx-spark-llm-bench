"""The spark-llm command line, and the composition root: the only place the real adapters are built."""

import argparse
import contextlib
import dataclasses
import locale
import os
import signal
import sys
import tempfile
import traceback
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NoReturn

from spark_llm import __version__, app, menu, pins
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
from spark_llm.benchmarks import Benchmark, Step
from spark_llm.core.context import Ctx
from spark_llm.core.lock import BenchLock
from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed, Reported, SparkLlmError, UsageError
from spark_llm.paths import StatePaths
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


class _Parser(argparse.ArgumentParser):
    """argparse with the command line's one error format: a usage error is a UsageError (`error: <message>`, exit
    2), not argparse's usage line and `<prog>: error:`. Subcommands' parsers are of this class too."""

    def error(self, message: str) -> NoReturn:
        raise UsageError(message)


def build_parser() -> argparse.ArgumentParser:
    """The commands (design, Command line), the global options before the command (`spark-llm --dry-run install M
    --engine E`). Each declared benchmark adds its own (Benchmark.add_commands, in registry order), after status and
    before cleanup."""
    parser = _Parser(
        prog=PROG,
        description=(
            "Install, serve, benchmark and clean up open-weight models on an NVIDIA DGX Spark. With no command, it "
            "opens the interactive menu: every build by number (a number installs what a start of it needs, then "
            "starts it) and a letter for each other action."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-y", "--yes", action="store_true", help="no confirmations")
    parser.add_argument("--dry-run", action="store_true", help="print what would run, change nothing")
    parser.add_argument(
        "--no-wait", action="store_true", help="fail at once when the benchmark lock is held, instead of waiting"
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    listing = commands.add_parser("list", help="models and the engines each one runs on")
    listing.set_defaults(handler=_list)
    for name, verb, handler in (
        ("install", "download the weights and the engine of", _install),
        ("start", "(re)start", _start),
    ):
        command = commands.add_parser(name, help=f"{verb} MODEL, on its first engine unless --engine names another")
        command.add_argument("model", metavar="MODEL")
        command.add_argument("--engine", metavar="E")
        command.set_defaults(handler=handler)
    commands.add_parser("stop", help="stop every model server").set_defaults(handler=_stop)
    commands.add_parser("status", help="servers, the active model, memory and disk").set_defaults(handler=_status)
    for spec in Registry.load().benchmarks.values():
        app.benchmark_class(spec).add_commands(commands)
    cleanup = commands.add_parser("cleanup", help="stop servers, remove images, weights, or everything")
    cleanup.add_argument("level", metavar="LEVEL", nargs="?", help="stop, containers, weights or all")
    cleanup.set_defaults(handler=_cleanup)
    pinned = commands.add_parser("pins", help="the pinned downloads (model revisions, images, commits, versions)")
    pin_commands = pinned.add_subparsers(dest="pins_command", metavar="COMMAND", required=True)
    pin_commands.add_parser(
        "check",
        help=(
            "report, for every pin, whether upstream has something newer (exit 0 when every pin it follows is current, "
            "1 when one is outdated, 3 when none is but one could not be looked up, 2 on a usage error)"
        ),
        description=(
            "For every pin in the model, engine and benchmark files and tools.toml, ask upstream what it follows "
            "holds now (the Hugging Face revision API, with HF_TOKEN when set; image registries; git ls-remote, run "
            "in a temporary folder with no git configuration and no .netrc; GitHub releases; PyPI) and print one "
            "line per pin, current, outdated with the newer value, held (its file says it must not move: what "
            "upstream has and why), or unknown, then the counts of each kind. It only reads: no GPU, no Docker, no "
            "state folder. Exit status 0 when every pin it follows is current, 1 when one is outdated, 3 when none "
            "is outdated but one could not be looked up (offline, a gated repo without HF_TOKEN); a held pin never "
            "counts. A usage error is 2, and any other error 1."
        ),
        epilog=(
            "Bumping a pin stays a manual edit, followed by the checks for that build. An image pin bumped needs its "
            "new image ID for the parity tests too: tests/parity/world.py PINNED_IMAGE_IDS, from `docker image "
            "inspect -f '{{.Id}}'` of the new reference on the Spark (tests/unit/test_pins.py fails until they agree)."
        ),
    ).set_defaults(handler=_pins_check)
    return parser


def _list(_args: argparse.Namespace) -> int:
    # Reads only the packaged declarations: no Docker, no state folder, no settings.
    for line in Registry.load().list_lines():
        print(line)
    return 0


def _context(args: argparse.Namespace) -> tuple[Ctx, app.LockedRunCommands]:
    """The run's context: its settings (built only now, so --help and --version need no state folder), its adapters
    as the run uses them, and its commands, which give children the lock once it is held."""
    settings = Settings.from_env(args.env, yes=args.yes, dry_run=args.dry_run)
    ports = for_run(settings, args.ports(settings))
    commands = app.LockedRunCommands(ports.commands, Environment.inherit(settings.env))
    ports = dataclasses.replace(ports, commands=commands)
    return Ctx.build(settings, StatePaths(settings.home), ports, Registry.load()), commands


def _locked(args: argparse.Namespace) -> tuple[Ctx, BenchLock]:
    """A run that takes the benchmark lock (install, start, speed, parity, cybench setup and run, aider setup, run and
    toolchains): the lock records its command line."""
    ctx, commands = _context(args)
    lock = BenchLock(ctx, [PROG, *args.argv], wait=not args.no_wait)
    commands.hold(lock)
    return ctx, lock


def _install(args: argparse.Namespace) -> int:
    ctx, lock = _locked(args)
    try:
        app.lifecycle(ctx, lock=lock).install(args.model, args.engine)
    finally:
        lock.release()
    return 0


def _start(args: argparse.Namespace) -> int:
    ctx, lock = _locked(args)
    try:
        app.lifecycle(ctx, lock=lock).start(args.model, args.engine)
    finally:
        lock.release()
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    """A benchmark's subcommand (Benchmark.add_commands): its step on the benchmark built for the run, under the
    benchmark lock when the step holds it (each benchmark takes the lock itself, once its run is ready to: benchmarks);
    a step that only reads (a summary, a report) takes no lock, and runs the same under --dry-run."""
    step: Step[Benchmark] = args.step
    if not step.locked:
        ctx, _ = _context(args)
        step.call(app.benchmark_of(ctx, step.owner), args)
        return 0
    ctx, lock = _locked(args)
    try:
        step.call(app.benchmark_of(ctx, step.owner, lock=lock), args)
    finally:
        lock.release()
    return 0


def _stop(args: argparse.Namespace) -> int:
    # Never takes the lock: a wedged server can always be stopped, even while a benchmark runs.
    ctx, _ = _context(args)
    app.lifecycle(ctx).stop_all()
    return 0


def _status(args: argparse.Namespace) -> int:
    ctx, _ = _context(args)
    app.lifecycle(ctx).status()
    return 0


def _cleanup(args: argparse.Namespace) -> int:
    # Never takes the lock either: an explicit, confirmed action of the user's (core.lock says why).
    ctx, _ = _context(args)
    return app.lifecycle(ctx).cleanup(args.level)


def _pins_check(args: argparse.Namespace) -> int:
    # Only reads, from the public sources: no lock, no state folder (its path is named, never read or made), and the
    # same under --dry-run (its lookups are queries).
    settings = Settings.from_env(args.env, yes=args.yes, dry_run=args.dry_run)
    ports = for_run(settings, args.ports(settings))
    # git ls-remote runs in an empty folder made for this run, outside any repository (pins.check), removed after it
    with tempfile.TemporaryDirectory(prefix="spark-llm-pins-") as folder:
        statuses = pins.check(pins.collect(Registry.load()), ports.http, ports.commands, settings.env,
                              folder=Path(folder))  # fmt: skip
    for line in pins.report(statuses):
        ports.console.info(line)
    return pins.exit_status(statuses)


def _menu(args: argparse.Namespace) -> int:
    """No command: the interactive menu (menu.py; the oracle's `case "$ACTION" in "") menu`). Each action it picks is
    a run of the command line of its own (_again), as the oracle's `self` runs the script again, with the global
    options passed on: --yes and --dry-run, as `self` passes them, and --no-wait."""
    ctx, _ = _context(args)
    options = (("--yes", args.yes), ("--dry-run", args.dry_run), ("--no-wait", args.no_wait))
    passed = [option for option, given in options if given]
    return menu.menu(ctx, app.engines(ctx), lambda argv: _again(args, [*passed, *argv]))


def _again(args: argparse.Namespace, arguments: list[str]) -> int:
    """A run of the command line `arguments` inside this one (a menu's action), on the same environment and adapters'
    factory: its errors shown and its exit status returned as main returns them. An exception it does not expect (a
    bug) ends that run as it would end a process of its own, its traceback on stderr and status 1, and the menu goes
    on, as the oracle's menu goes on after a child that failed any way. Ctrl-C goes on up: it ends the menu too,
    whatever the action's programs did with it. The oracle's menu ends only when its child died of the SIGINT, and goes
    on after one that handled it and exited (or whose program never got it, in a process group of its own), which an
    action run in this process cannot tell apart (differences.toml, menu-interrupt)."""
    try:
        return _run(arguments, args.env, args.ports)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        return 1


def _dispatch(args: argparse.Namespace) -> int:
    if getattr(args, "step", None) is not None:  # a benchmark's own subcommand
        return _benchmark(args)
    handler: Handler | None = getattr(args, "handler", None)
    if handler is None:  # no command
        return _menu(args)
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
    `args.ports`. Ctrl-C ends the process by SIGINT, with nothing printed (_raise_sigint)."""
    _set_collation(env)
    arguments = sys.argv[1:] if argv is None else list(argv)
    try:
        return _run(arguments, os.environ if env is None else env, real_ports if ports is None else ports)
    except KeyboardInterrupt:
        # Ctrl-C, once what the run holds is let go on the way out (the lock's `finally`; a program it runs finishes
        # its own SIGINT first: Commands): no traceback and no message, as the oracle prints nothing beyond the
        # terminal's ^C, and the process ends by SIGINT so a calling shell sees what it sees for bash (checkpoint 4,
        # F7); 130 (128 + SIGINT) only where the signal cannot end it.
        _raise_sigint()
        return 130


def _run(arguments: list[str], env: Mapping[str, str], ports: PortsFactory) -> int:
    """One run of the command line `arguments`: parsed, dispatched, and the error that ends it turned into its exit
    status and its one message. Ctrl-C (KeyboardInterrupt) is the caller's: main's, which ends the process."""
    parser = build_parser()
    try:
        try:
            args = parser.parse_args(arguments)
        except SystemExit as exc:  # --help and --version, which print and end the parse
            return exc.code if isinstance(exc.code, int) else 0
        args.argv = arguments
        args.env = env
        args.ports = ports
        return _dispatch(args)
    except CommandFailed as exc:
        # A failed program ends the run as `set -e` ends the oracle: with its own status and only its own message,
        # printed here when it was captured and nobody has seen it yet.
        if exc.stderr and not exc.shown:
            sys.stderr.write(exc.stderr)
            sys.stderr.flush()
        return exc.returncode
    except Reported as exc:  # its message is on the terminal already
        return exc.exit_code
    except SparkLlmError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except OSError as exc:
        # A file the run cannot make, write or remove (a file where a folder goes, a full disk, a read-only state
        # folder) ends it as `set -e` ends the oracle after the failing tool's own line: one line, status 1, never a
        # traceback (the wording is the package's: differences.toml, file-error-message).
        print(f"error: {_os_error_text(exc)}", file=sys.stderr)
        return 1


def _raise_sigint() -> None:
    """End this process by SIGINT: what it printed flushed, SIGINT's default action put back, then SIGINT sent to
    itself. Returns only where that cannot end it (outside the main thread, or the signal blocked)."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(OSError, ValueError):
            stream.flush()
    try:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    except ValueError:  # not the main thread: only it may set a handler
        return
    signal.raise_signal(signal.SIGINT)


def _os_error_text(exc: OSError) -> str:
    """`<reason>: <path>` (and `-> <second path>` for a rename or link), or the error's own text when it names no
    reason."""
    if exc.strerror is None:
        return str(exc)
    paths = [str(path) for path in (exc.filename, exc.filename2) if path is not None]
    return ": ".join([exc.strerror, " -> ".join(paths)] if paths else [exc.strerror])
