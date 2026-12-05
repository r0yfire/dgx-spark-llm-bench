"""A run's context (core.context.Ctx) built from the fakes, for the unit tests of the shared building blocks: one
in-memory machine whose fakes share their files, as cli would build the real one (cli.for_run wraps it for --dry-run).
"""

import functools
from dataclasses import dataclass
from pathlib import Path

from spark_llm import cli
from spark_llm.core.context import Ctx
from spark_llm.paths import StatePaths
from spark_llm.registry import Registry
from spark_llm.settings import Settings
from tests.fakes import FakeClock, FakeCommands, FakeConsole, FakeHttp, FakeProcesses, MemoryFiles

USER = Path("/home/ada")
HOME = USER / "spark-llm"


@functools.cache
def registry() -> Registry:
    return Registry.load()


@dataclass
class Machine:
    files: MemoryFiles
    commands: FakeCommands
    processes: FakeProcesses
    http: FakeHttp
    clock: FakeClock
    console: FakeConsole
    ctx: Ctx


def machine(
    env: dict[str, str] | None = None, *, dry_run: bool = False, which: dict[str, str] | None = None
) -> Machine:
    """A machine with an empty state folder HOME (its logs/ folder made) and a run whose environment is `env` on top of
    HOME and SPARK_LLM_HOME. `which` lists the programs installed (FakeCommands.which), none by default."""
    clock = FakeClock()
    files = MemoryFiles(clock=clock)
    files.add_dir(HOME / "logs")
    console = FakeConsole()
    commands = FakeCommands(which=which, files=files, console=console)  # what a program shows goes there too
    processes = FakeProcesses(files=files, console=console, dry_run=dry_run)
    http = FakeHttp()
    settings = Settings.from_env(
        {"HOME": str(USER), "SPARK_LLM_HOME": str(HOME), **(env or {})}, yes=False, dry_run=dry_run
    )
    ports = cli.for_run(settings, cli.Ports(commands, files, http, clock, console, processes))
    ctx = Ctx.build(settings, StatePaths(settings.home), ports, registry())
    return Machine(files, commands, processes, http, clock, console, ctx)
