"""The application the command line runs: the engines and benchmarks the registry declares, each built from its own
folder's class, and the run's commands as the lock needs them.

A plugin's class is found by its folder (design: discovery by folder, no entry points): `engines/<folder>/engine.py`
names it `ENGINE`, for every engine the registry declares, and `benchmarks/<folder>/plugin.py` names it `BENCHMARK`,
for every benchmark."""

import importlib
import re
from pathlib import Path

from spark_llm.benchmarks import Benchmark
from spark_llm.core.context import Ctx
from spark_llm.core.engine import Engine
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.core.lock import BenchLock
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from spark_llm.ports import CommandResult, Commands, Quiet
from spark_llm.schema import BenchmarkSpec, EngineSpec

ENGINES_PACKAGE = "spark_llm.engines"
BENCHMARKS_PACKAGE = "spark_llm.benchmarks"


def engine_module(spec: EngineSpec) -> str:
    """The module that holds an engine's class: `spark_llm.engines.<its name with - as _>.engine`."""
    return f"{ENGINES_PACKAGE}.{spec.name.replace('-', '_')}.engine"


def _named(module_name: str, attribute: str, what: str, file: str) -> object:
    """What the plugin module `module_name` (the plugin's `file`) names as `attribute` (None when it names nothing). A
    declared plugin (`what`) without its module is a broken package (SparkLlmError `internal: ...`); a module missing
    inside a plugin's own code is raised as it is."""
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        raise SparkLlmError(f"internal: {what} has no {module_name} ({file} naming {attribute})") from None
    return getattr(module, attribute, None)


def engine_class(spec: EngineSpec) -> type[Engine]:
    """The class of the engine `spec` declares: its module's ENGINE. A declared engine without its engine.py, or one
    that names no Engine class, is a broken package (SparkLlmError `internal: ...`); a module missing inside an
    engine's own code is raised as it is."""
    name = engine_module(spec)
    found = _named(name, "ENGINE", f"engine '{spec.name}'", f"engines/{spec.name.replace('-', '_')}/engine.py")
    if not (isinstance(found, type) and issubclass(found, Engine)):
        raise SparkLlmError(f"internal: {name} names no Engine class as ENGINE")
    return found


def engines(ctx: Ctx) -> list[Engine]:
    """Every engine the registry declares, in registry order, built for this run."""
    return [engine_class(spec)(ctx, spec) for spec in ctx.registry.engines.values()]


def benchmark_module(spec: BenchmarkSpec) -> str:
    """The module that holds a benchmark's class: `spark_llm.benchmarks.<its name with - as _>.plugin`."""
    return f"{BENCHMARKS_PACKAGE}.{spec.name.replace('-', '_')}.plugin"


def benchmark_class(spec: BenchmarkSpec) -> type[Benchmark]:
    """The class of the benchmark `spec` declares: its plugin module's BENCHMARK, refused as engine_class refuses."""
    name = benchmark_module(spec)
    found = _named(name, "BENCHMARK", f"benchmark '{spec.name}'", f"benchmarks/{spec.name.replace('-', '_')}/plugin.py")
    if not (isinstance(found, type) and issubclass(found, Benchmark)):
        raise SparkLlmError(f"internal: {name} names no Benchmark class as BENCHMARK")
    return found


def benchmarks(ctx: Ctx, *, lock: BenchLock | None = None) -> list[Benchmark]:
    """Every benchmark the registry declares, in registry order, built for this run (with its lock, if it holds one)."""
    return [benchmark_class(spec)(ctx, spec, lock=lock) for spec in ctx.registry.benchmarks.values()]


def benchmark(ctx: Ctx, name: str, *, lock: BenchLock | None = None) -> Benchmark:
    """The benchmark `name`, built for this run (with its lock, if it holds one)."""
    spec = ctx.registry.benchmarks.get(name)
    if spec is None:
        raise SparkLlmError(f"internal: no benchmark '{name}' is declared")
    return benchmark_class(spec)(ctx, spec, lock=lock)


def benchmark_of[B: Benchmark](ctx: Ctx, owner: type[B], *, lock: BenchLock | None = None) -> B:
    """The declared benchmark whose class is `owner` (the class that added a subcommand: Benchmark.add_commands),
    built for this run (with its lock, if it holds one)."""
    for spec in ctx.registry.benchmarks.values():
        if benchmark_class(spec) is owner:
            return owner(ctx, spec, lock=lock)
    raise SparkLlmError(f"internal: no declared benchmark has the class {owner.__qualname__}")


def lifecycle(ctx: Ctx, *, lock: BenchLock | None = None) -> Lifecycle:
    """The shared flows over every engine, with every benchmark's part in cleanup (Cybench's containers, network and
    image: spark-llm.sh 1845-1847)."""
    return Lifecycle(ctx, engines(ctx), lock=lock, benchmarks=benchmarks(ctx))


class LockedRunCommands:
    """The run's Commands, giving each program that gets the run's own environment (no `env` given) the lock's
    `held_env` as well (SPARK_LLM_LOCK_HELD, while the run holds the benchmark lock), so a spark-llm run started under
    it does not wait for its own lock (core.lock). A program given an explicit environment gets it exactly as given,
    with no SPARK_LLM_LOCK_HELD: an allow-list (a recipe script's), or the run's own environment plus a key (the vLLM
    docker run: the run's environment plus VLLM_API_KEY). A benchmark that gives its program the run's own environment
    with something changed (speedtest.py's PATH, the docker that runs Aider's benchmark container with the key) adds
    the holder itself (Benchmark.held_env); Cybench's programs (git, docker, run_task.sh) and Aider's others (git, the
    image build, the stats container) get the run's own, so they get it here. The native servers are started by
    Processes, never through here."""

    def __init__(self, inner: Commands, env: Environment) -> None:
        self._inner = inner
        self._env = env
        self._lock: BenchLock | None = None

    def hold(self, lock: BenchLock) -> None:
        """Take `held_env` from `lock` from now on (nothing until it is acquired)."""
        self._lock = lock

    def _env_for(self, env: Environment | None) -> Environment | None:
        held = self._lock.held_env() if self._lock is not None and env is None else {}
        return self._env.with_(**held) if held else env

    def query(
        self,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: Environment | None = None,
        input: str | None = None,
        timeout: float | None = None,
        stderr_to_stdout: bool = False,
        input_file: Path | None = None,
        show_stdout: bool = False,
        show_stderr: bool = False,
    ) -> CommandResult:
        return self._inner.query(
            argv,
            cwd=cwd,
            env=self._env_for(env),
            input=input,
            timeout=timeout,
            stderr_to_stdout=stderr_to_stdout,
            input_file=input_file,
            show_stdout=show_stdout,
            show_stderr=show_stderr,
        )

    def run(
        self,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: Environment | None = None,
        input: str | None = None,
        input_file: Path | None = None,
        log: Path | None = None,
        append: bool = False,
        quiet: Quiet = Quiet.NONE,
        stdout_to_stderr: bool = False,
        check: bool = True,
        show_matching: re.Pattern[bytes] | None = None,
    ) -> int:
        return self._inner.run(
            argv,
            cwd=cwd,
            env=self._env_for(env),
            input=input,
            input_file=input_file,
            log=log,
            append=append,
            quiet=quiet,
            stdout_to_stderr=stdout_to_stderr,
            check=check,
            show_matching=show_matching,
        )

    def describe(self, text: str) -> None:
        self._inner.describe(text)

    def which(self, name: str) -> str | None:
        return self._inner.which(name)
