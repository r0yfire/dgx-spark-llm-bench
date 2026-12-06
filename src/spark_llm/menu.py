"""The interactive menu: what `spark-llm` with no command opens (spark-llm.sh menu, 1856-1885).

It shows the active model, every build by number in registry order (the oracle's MODELS order) and the letters, then
reads one choice a line. A build's number installs the build when a start of it needs something that is not there
(Engine.missing; a start needs no free disk space, an install does), then starts it; s stops every server, t shows the
status, p runs the speed test, c sets Cybench up, r runs Cybench on its first 10 tasks, x cleans up (cleanup asks for
its level), and q or Q quits. Anything else prints `?`. The end of the input ends the menu as q does, with status 0.

Each action is a run of the command line of its own (`run`, which cli.py gives: the oracle's `self` runs the script
again as a new process, with --yes and --dry-run passed on), so a failed action does not end the menu: it says which
action failed and with what status, and the menu shows again; an install that fails skips the start. The oracle's
failure line names the action by its own flags (`--install M --engine E`), and so does this one, as the package's
other messages that name a command do (`run --install M --engine E`).

A number is read as the decimal number typed, where the oracle's arithmetic reads one with a leading zero as octal
(differences.toml, menu-number-leading-zero)."""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from spark_llm.core.context import Ctx
from spark_llm.core.state import ActiveState
from spark_llm.errors import SparkLlmError
from spark_llm.schema import Build

# Runs an action's command line (the package's command and its arguments, without the global options) as a run of its
# own, and returns its exit status.
type Run = Callable[[Sequence[str]], int]

HEADER = " DGX Spark model manager      [active: {active}]"
LETTERS_SHOWN = (
    "   s) Stop running model       t) Status          p) Speed test (tok/s)",
    "   c) Set up Cybench           r) Run Cybench on the running model (10-task subset)",
    "   x) Clean up                 q) Quit",
)
QUIT = ("q", "Q")
_NUMBER = re.compile(r"[0-9]+")  # ASCII digits only, as bash's `[0-9]*` and test's -ge read them


class Engine(Protocol):
    """What the menu asks of an engine (core.engine.Engine): its name, and what a start of a build needs that is not
    there."""

    @property
    def name(self) -> str: ...

    def missing(self, build: Build) -> list[str]: ...


@dataclass(frozen=True)
class Action:
    """An action of the menu: the package's command line for it, and the oracle's flags for it, which name it in its
    failure line."""

    argv: tuple[str, ...]
    flags: str


LETTERS: Mapping[str, Action] = {
    "s": Action(("stop",), "--stop"),
    "t": Action(("status",), "--status"),
    "p": Action(("speed",), "--speed"),
    "c": Action(("cybench", "setup"), "--cybench-setup"),
    "r": Action(("cybench", "run", "10"), "--cybench-run 10"),
    "x": Action(("cleanup",), "--cleanup"),
}


def menu(ctx: Ctx, engines: Sequence[Engine], run: Run) -> int:
    """Show the menu and do what each line of the input picks, until q, Q or the end of the input: status 0."""
    builds = ctx.registry.builds()
    by_name = {engine.name: engine for engine in engines}
    while True:
        _show(ctx, builds)
        try:
            choice = ctx.console.ask("> ")
        except EOFError:  # read -r -p "> " c || exit 0
            return 0
        if choice in QUIT:
            return 0
        if choice in LETTERS:
            _do(ctx, run, LETTERS[choice])
            continue
        build = _numbered(choice, builds)
        if build is None:
            ctx.console.info("?")
            continue
        model, engine = build.model, build.engine
        if _missing(ctx, by_name[engine], build):
            install = Action(("install", model, "--engine", engine), f"--install {model} --engine {engine}")
            if not _do(ctx, run, install):
                continue
        _do(ctx, run, Action(("start", model, "--engine", engine), f"--start {model} --engine {engine}"))


def _show(ctx: Ctx, builds: Sequence[Build]) -> None:
    console = ctx.console
    console.info("")
    console.info(HEADER.format(active=ActiveState(ctx).shown()))
    for number, build in enumerate(builds, 1):
        console.info(f"  {number:2d}) {build.title:<48} {build.engine}")  # printf '  %2d) %-48s %s\n'
    for line in LETTERS_SHOWN:
        console.info(line)


def _numbered(choice: str, builds: Sequence[Build]) -> Build | None:
    """The build whose number `choice` is (ASCII digits only, read as a decimal number), or None. A number with more
    digits than the last build's (leading zeros aside) is none, as the oracle's test answers a number beyond its
    integers: it is never converted, so no length of line can make int() refuse it (review of Task 26, F1)."""
    if _NUMBER.fullmatch(choice) is None:
        return None
    digits = choice.lstrip("0")
    if len(digits) > len(str(len(builds))):
        return None
    number = int(digits or "0")
    return builds[number - 1] if 1 <= number <= len(builds) else None


def _missing(ctx: Ctx, engine: Engine, build: Build) -> bool:
    """Whether a start of `build` needs something that is not there. The oracle asks `$(missing_for M E)`, so a die in
    it prints its message and leaves its answer empty: nothing is installed, and the start refuses on its own."""
    try:
        return bool(engine.missing(build))
    except SparkLlmError as error:
        ctx.console.warn(f"error: {error}")
        return False


def _do(ctx: Ctx, run: Run, action: Action) -> bool:
    """menu_do: run `action`; when it fails, say so, naming it as the oracle does. True when it succeeded."""
    status = run(action.argv)
    if status != 0:
        ctx.console.info(f"  ({action.flags} failed with exit status {status}; see the messages above)")
    return status == 0
