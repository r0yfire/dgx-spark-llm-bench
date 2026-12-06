"""The benchmark contract (spark_llm.benchmarks.Benchmark) and how the package finds a benchmark: a folder
benchmarks/<folder>/ with its benchmark.toml (the registry) and its plugin.py naming the class BENCHMARK (app), as an
engine is found by its folder. A benchmark's part in `cleanup containers` is two hooks the Lifecycle calls at the
oracle's points (spark-llm.sh 1845-1847): its containers and networks before the engine images, its images with them."""

import argparse
import os
import re
import types
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import pytest

import spark_llm
from spark_llm import app, cli
from spark_llm.benchmarks import Benchmark, Step, Subcommands
from spark_llm.benchmarks.aider.plugin import Aider
from spark_llm.benchmarks.cybench.plugin import Cybench
from spark_llm.benchmarks.speed.plugin import SCRIPT, Speed
from spark_llm.core.lifecycle import BenchmarkCleanup
from spark_llm.core.lock import HELD_VARIABLE
from spark_llm.errors import SparkLlmError
from spark_llm.schema import BenchmarkSpec
from tests.unit.machine import HOME, machine, registry
from tests.unit.test_speed_benchmark import STAMP, common, ports_of, serving

ENV = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(HOME), "PATH": "/usr/bin"}

PACKAGE = Path(spark_llm.__file__).parent


class Minimal(Benchmark):
    """A benchmark with only what it must have: run and summarize."""

    def run(self, args: Sequence[str]) -> Path:
        return HOME / "results" / "minimal"

    def summarize(self, path: Path) -> None:
        self.ctx.console.info(f"summary of {path}")


def test_a_benchmark_must_run_and_summarize() -> None:
    assert Benchmark.__abstractmethods__ == frozenset({"run", "summarize"})


def test_a_benchmark_gets_its_run_and_its_declaration() -> None:
    m = machine({"SPEED_RUNS": "7"})
    spec = registry().benchmarks["speed"]

    found = Minimal(m.ctx, spec)

    assert (found.ctx, found.spec, found.name) == (m.ctx, spec, "speed")
    assert found.setting("SPEED_RUNS") == "7" and found.setting("SPEED_NEEDLE") == "0"  # a declared default
    assert found.run([]) == HOME / "results" / "minimal"


def test_the_defaults_set_up_nothing_and_clean_up_nothing() -> None:
    # speed needs no setup and leaves no container, network or image of its own
    m = machine()
    found = Minimal(m.ctx, registry().benchmarks["speed"])

    found.setup()
    found.cleanup_containers()

    assert found.cleanup_images() == []
    assert m.commands.calls == [] and m.console.lines == []


def test_a_benchmark_is_what_cleanup_calls() -> None:
    cleanup: BenchmarkCleanup = Minimal(machine().ctx, registry().benchmarks["speed"])  # mypy checks the shape

    assert callable(cleanup.cleanup_containers) and callable(cleanup.cleanup_images)


def test_without_a_lock_a_benchmark_takes_none_and_passes_no_holder() -> None:
    found = Minimal(machine().ctx, registry().benchmarks["speed"])

    found.take_lock()

    assert found.held_env() == {}


# ---------------------------------------------------------------- finding them


def test_every_benchmark_folder_has_its_plugin_naming_its_class() -> None:
    folders = {path.parent.name for path in (PACKAGE / "benchmarks").glob("*/benchmark.toml")}

    assert (
        folders
        == {spec.name.replace("-", "_") for spec in registry().benchmarks.values()}
        == {"aider", "cybench", "speed"}
    )
    for spec in registry().benchmarks.values():
        folder = PACKAGE / "benchmarks" / spec.name.replace("-", "_")
        assert (folder / "plugin.py").is_file() and (folder / "__init__.py").is_file(), spec.name
        found = app.benchmark_class(spec)
        assert issubclass(found, Benchmark) and found is not Benchmark, spec.name
        assert found.__module__ == app.benchmark_module(spec) == f"spark_llm.benchmarks.{folder.name}.plugin"
    assert app.benchmark_class(registry().benchmarks["speed"]) is Speed
    assert app.benchmark_class(registry().benchmarks["cybench"]) is Cybench


def test_a_plugin_without_its_class_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = registry().benchmarks["speed"]
    monkeypatch.setattr(app.importlib, "import_module", lambda name: types.ModuleType(name))

    with pytest.raises(
        SparkLlmError, match=r"^internal: spark_llm\.benchmarks\.speed\.plugin names no Benchmark class"
    ):
        app.benchmark_class(spec)


def test_a_declared_benchmark_without_its_plugin_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = registry().benchmarks["speed"]

    def missing(name: str) -> types.ModuleType:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(app.importlib, "import_module", missing)

    with pytest.raises(SparkLlmError) as raised:
        app.benchmark_class(spec)
    assert str(raised.value) == (
        "internal: benchmark 'speed' has no spark_llm.benchmarks.speed.plugin (benchmarks/speed/plugin.py naming "
        "BENCHMARK)"
    )


def test_a_missing_module_inside_a_plugin_is_raised_as_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(name: str) -> types.ModuleType:
        raise ModuleNotFoundError("No module named 'yaml'", name="yaml")

    monkeypatch.setattr(app.importlib, "import_module", broken)

    with pytest.raises(ModuleNotFoundError, match="yaml"):
        app.benchmark_class(registry().benchmarks["speed"])


def test_benchmarks_are_built_for_the_run_in_registry_order() -> None:
    m = machine()

    found = app.benchmarks(m.ctx)

    assert [type(b) for b in found] == [Aider, Cybench, Speed] and found[0].ctx is m.ctx
    assert isinstance(app.benchmark(m.ctx, "speed"), Speed)
    with pytest.raises(SparkLlmError, match=r"^internal: no benchmark 'nope'"):
        app.benchmark(m.ctx, "nope")


def test_the_lifecycle_gets_every_benchmark_for_cleanup() -> None:
    # Every declared benchmark is handed to the Lifecycle, whose cleanup calls their two hooks (Cybench's part,
    # spark-llm.sh 1845-1847, is wired: no level refuses any more)
    lifecycle = app.lifecycle(machine().ctx)

    assert [type(b) for b in lifecycle._benchmarks] == [Aider, Cybench, Speed]
    assert not hasattr(app, "UNWIRED_CLEANUP") and not hasattr(lifecycle, "_check_complete")


# ---------------------------------------------------------------- run and summarize (review of Task 21, F2)


def test_what_speed_runs_is_what_its_summarize_takes() -> None:
    # `run` returns the results' name, a prefix of each file it wrote (<name>.json, <name>-needle.json); `summarize`
    # takes that prefix (only this run's files) as well as a folder (every result in it)
    m = machine({"SPEED_NEEDLE": "100"})
    serving(m)
    speed = app.benchmark(m.ctx, "speed")
    out = speed.run(["speed"])
    assert out == HOME / "speed" / f"flashnext-abl-velogb10-{STAMP}"
    for name in (f"{out.name}.json", f"{out.name}-needle.json", "other-run.json"):
        m.files.add_file(out.parent / name, "{}")
    m.commands.answer(["python3", str(SCRIPT), "--table", f"{out}-needle.json", f"{out}.json"], "| x |\n")

    speed.summarize(out)

    assert [q.argv[3:] for q in m.commands.queries] == [[f"{out}-needle.json", f"{out}.json"]]
    assert m.commands.runs[0].argv[: len(common())] == common()


def test_a_dry_run_returns_no_results() -> None:
    m = machine(dry_run=True)
    serving(m)

    assert app.benchmark(m.ctx, "speed").run(["speed"]) is None


# ---------------------------------------------------------------- the command line (checkpoint 5, F3)


def subcommands(owner: type[Benchmark]) -> dict[str, argparse.ArgumentParser]:
    """The commands `owner.add_commands` adds to a command line of its own."""
    parser = cli._Parser(prog="t")
    commands = parser.add_subparsers(dest="command")
    owner.add_commands(commands)
    return dict(commands.choices)


def leaves(parser: argparse.ArgumentParser) -> list[argparse.ArgumentParser]:
    """The parsers under `parser` that run something: itself, or its subcommands' (one level of actions)."""
    nested = [action for action in parser._actions if isinstance(action, argparse._SubParsersAction)]
    return [leaf for action in nested for leaf in action.choices.values()] if nested else [parser]


def test_every_benchmark_adds_its_own_commands_to_the_command_line() -> None:
    # The command line builds every benchmark's subcommands through the contract's hook, in registry order, and each
    # command runs a step of the class that added it
    names: list[str] = []
    for spec in registry().benchmarks.values():
        owner = app.benchmark_class(spec)
        added = subcommands(owner)
        names += added
        for parser in added.values():
            for leaf in leaves(parser):
                step = leaf.get_default("step")
                assert isinstance(step, Step) and step.owner is owner, (spec.name, leaf.prog)
    built = cli.build_parser()._subparsers
    assert built is not None
    [top] = [action for action in built._actions if isinstance(action, argparse._SubParsersAction)]
    core = ["list", "install", "start", "stop", "status"]
    assert list(top.choices) == [*core, *names, "cleanup", "pins"]
    assert names == ["aider", "cybench", "speed", "parity"]
    assert subcommands(Minimal) == {}  # nothing by default


def test_the_command_line_names_no_benchmark_plugin() -> None:
    source = (PACKAGE / "cli.py").read_text()
    assert "spark_llm.benchmarks." not in source  # no plugin module imported by name
    assert not re.search(r"\b(Aider|Cybench|Speed)\b", source)  # nor any plugin's class (an isinstance cast)


class Planted(Minimal):
    """A benchmark whose command `planted [X]` takes the run's lock and records the benchmark it ran on, its X and the
    lock's holder; `planted-report` only records."""

    seen: ClassVar[list[tuple[object, ...]]] = []

    @classmethod
    def add_commands(cls, commands: Subcommands) -> None:
        planted = commands.add_parser("planted", help="a planted benchmark")
        planted.add_argument("x", nargs="?")
        planted.set_defaults(step=cls.step(lambda found, args: found.measure(args.x)))
        commands.add_parser("planted-report").set_defaults(
            step=cls.step(lambda found, _args: found.measure(None), locked=False)
        )

    def measure(self, x: str | None) -> None:
        self.take_lock()
        self.seen.append((type(self), x, self.held_env()))


def test_a_benchmarks_command_runs_its_step_on_the_benchmark_built_for_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    m = machine()
    found = app.benchmark_class

    def planted(spec: BenchmarkSpec) -> type[Benchmark]:
        return Planted if spec.name == "speed" else found(spec)

    monkeypatch.setattr(app, "benchmark_class", planted)
    Planted.seen.clear()

    assert cli.main(["planted", "7"], env=ENV, ports=ports_of(m)) == 0
    assert cli.main(["planted-report"], env=ENV, ports=ports_of(m)) == 0

    held = {HELD_VARIABLE: str(os.getpid())}
    # a locked step's benchmark has the run's lock (let go at its end), a step that only reads has none
    assert Planted.seen == [(Planted, "7", held), (Planted, None, {})]
    assert m.files.read_text(HOME / ".bench.lock") == ""
