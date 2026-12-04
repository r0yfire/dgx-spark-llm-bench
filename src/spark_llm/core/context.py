"""What a run gets: its settings, its state paths, its ports and the registry, in one value that the shared building
blocks, the engines and the benchmarks receive."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from spark_llm.paths import StatePaths
from spark_llm.ports import Clock, Commands, Console, Files, Http, Processes
from spark_llm.registry import Registry
from spark_llm.settings import Settings

if TYPE_CHECKING:
    from spark_llm.cli import Ports


@dataclass(frozen=True, slots=True, eq=False)
class Ctx:
    """A run's settings, state paths, ports (named short: cmd, procs) and registry. Made only by `build`."""

    settings: Settings
    paths: StatePaths
    cmd: Commands
    files: Files
    procs: Processes
    http: Http
    clock: Clock
    console: Console
    registry: Registry = field(repr=False)  # its repr is every declaration the package has

    @classmethod
    def build(cls, settings: Settings, paths: StatePaths, ports: Ports, registry: Registry) -> Ctx:
        """The one place a Ctx is made. `ports` are the adapters as the run uses them (cli.for_run's: under --dry-run
        the commands only print and the files only read), and `paths` are those of the settings' state folder."""
        if paths.home != settings.home:
            raise ValueError(f"the state paths of {paths.home} are not those of the state folder {settings.home}")
        return cls(
            settings=settings,
            paths=paths,
            cmd=ports.commands,
            files=ports.files,
            procs=ports.processes,
            http=ports.http,
            clock=ports.clock,
            console=ports.console,
            registry=registry,
        )
