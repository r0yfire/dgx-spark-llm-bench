"""The benchmarks, and the contract each one keeps: set up, run against the server that serves, summarize a results
folder (design, Benchmarks), and its part in `cleanup containers`.

A benchmark is a folder, benchmarks/<folder>/ (its name with "-" as "_"), holding its benchmark.toml (the registry
reads it: its settings, images and pins), its data files, and a plugin.py that names its class BENCHMARK (app finds it
by the folder, as it finds an engine's). The command line builds it for the run with its declaration and, for a run
that holds the benchmark lock, that lock (core.lock). The benchmark takes it (`take_lock`) no earlier than the state
folder exists (the lock must never create it: the oracle makes nothing before its own first change of the folder),
and before the run reads state a start could replace (.active); every program it runs with the run's own environment
gets the lock's holder (`held_env`; through the run's Commands, app.LockedRunCommands, for a program given no
environment of its own).

`run` returns where its results are, as the same benchmark's `summarize` takes them: a run folder (Cybench, Aider), or
the results' name, a prefix of each file it wrote (speed); None when it wrote none (a dry run).

Cleanup (Lifecycle.cleanup, `containers` and the levels above it) calls every benchmark's two hooks at the oracle's
points (spark-llm.sh 1845-1847): `cleanup_containers` (its containers and networks) before any image is removed, and
`cleanup_images` (the images it pulled or built) with the engines' images, after them.

Its commands are its own too: the command line asks every declared benchmark's class for its subcommands
(`add_commands`, in registry order), each of which names the Step it runs; the command line then builds the run's
context, the lock when the step holds it, and the benchmark, and runs the step (cli; checkpoint 5, F3)."""

import argparse
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from spark_llm.core.context import Ctx
from spark_llm.core.lock import BenchLock
from spark_llm.schema import BenchmarkSpec

# The command line's subcommands, as `add_commands` gets them to add a benchmark's own
type Subcommands = argparse._SubParsersAction[Any]


class Benchmark(ABC):
    """One benchmark, built for a run (`ctx`) from its declaration (`spec`), with the run's benchmark lock when the run
    takes one (`lock`; None for a run that does not: a cleanup)."""

    def __init__(self, ctx: Ctx, spec: BenchmarkSpec, *, lock: BenchLock | None = None) -> None:
        self.ctx = ctx
        self.spec = spec
        self._lock = lock

    @property
    def name(self) -> str:
        return self.spec.name

    def setting(self, name: str) -> str:
        """The value of a declared setting as the oracle reads it (its default when unset or, mostly, empty)."""
        return self.ctx.registry.setting(name).value_in(self.ctx.settings.env)

    def take_lock(self) -> None:
        """Take the run's benchmark lock, if it has one (BenchLock: nothing under --dry-run)."""
        if self._lock is not None:
            self._lock.acquire()

    def held_env(self) -> dict[str, str]:
        """What a program this benchmark runs with the run's own environment gets besides it: the lock's holder
        (SPARK_LLM_LOCK_HELD) while the run holds the lock, else nothing."""
        return {} if self._lock is None else self._lock.held_env()

    def setup(self) -> None:  # noqa: B027 - a hook speed leaves empty
        """Get what the benchmark needs before its first run (a checkout, an image). Nothing by default."""

    @abstractmethod
    def run(self, args: Sequence[str]) -> Path | None:
        """Run the benchmark against the server that serves, with the command's own arguments `args`; returns where
        its results are, as `summarize` takes them (None under --dry-run, which writes none)."""

    @abstractmethod
    def summarize(self, path: Path) -> None:
        """Print the summary of the results at `path` (what `run` returned, or a folder of results)."""

    def cleanup_containers(self) -> None:  # noqa: B027 - a hook a benchmark without containers leaves empty
        """Remove the containers and networks the benchmark started (cleanup, before the images). Nothing by
        default."""

    def cleanup_images(self) -> list[str]:
        """The images the benchmark pulled or built, for cleanup to remove with the engines' (none by default)."""
        return []

    @classmethod  # noqa: B027 - a hook a benchmark without commands of its own leaves empty
    def add_commands(cls, commands: Subcommands) -> None:
        """Add the benchmark's subcommands (and their own actions and arguments) to the command line's `commands`:
        every parser that runs something sets the default `step` to what it runs (`cls.step(...)`). Called for every
        declared benchmark, in registry order, when the command line is built. Nothing by default."""

    @classmethod
    def step(cls, call: Callable[[Self, argparse.Namespace], object], *, locked: bool = True) -> Step[Self]:
        """What one of this benchmark's subcommands runs: `call`, with the benchmark built for the run and the parsed
        command line; `locked` (setup and the runs) when the run holds the benchmark lock, which the benchmark takes
        itself (take_lock), not for one that only reads (a summary, a report)."""
        return Step(cls, call, locked)


@dataclass(frozen=True)
class Step[B: Benchmark]:
    """One subcommand of a benchmark (Benchmark.add_commands, Benchmark.step): the benchmark class it runs on, what it
    runs, and whether the run holds the benchmark lock."""

    owner: type[B]
    call: Callable[[B, argparse.Namespace], object]
    locked: bool = True
