"""The application the command line runs: the engines the registry declares, each built from its own folder's class,
and the run's commands as the lock needs them.

An engine's class is found by its folder (design: discovery by folder, no entry points): `engines/<folder>/engine.py`
names it `ENGINE`. An engine whose engine.py is not written yet is an UnwiredEngine (core.engine)."""

import importlib
from pathlib import Path

from spark_llm.core.context import Ctx
from spark_llm.core.engine import Engine, UnwiredEngine
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.core.lock import BenchLock
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from spark_llm.ports import CommandResult, Commands, Quiet
from spark_llm.schema import EngineSpec

ENGINES_PACKAGE = "spark_llm.engines"


def engine_module(spec: EngineSpec) -> str:
    """The module that holds an engine's class: `spark_llm.engines.<its name with - as _>.engine`."""
    return f"{ENGINES_PACKAGE}.{spec.name.replace('-', '_')}.engine"


def engine_class(spec: EngineSpec) -> type[Engine]:
    """The class of the engine `spec` declares: its module's ENGINE, or UnwiredEngine when it has no engine.py."""
    name = engine_module(spec)
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        return UnwiredEngine
    found = getattr(module, "ENGINE", None)
    if not (isinstance(found, type) and issubclass(found, Engine)):
        raise SparkLlmError(f"internal: {name} names no Engine class as ENGINE")
    return found


def engines(ctx: Ctx) -> list[Engine]:
    """Every engine the registry declares, in registry order, built for this run."""
    return [engine_class(spec)(ctx, spec) for spec in ctx.registry.engines.values()]


def lifecycle(ctx: Ctx, *, lock: BenchLock | None = None) -> Lifecycle:
    """The shared flows over every engine (no benchmark adds to cleanup yet: Task 21)."""
    return Lifecycle(ctx, engines(ctx), lock=lock)


class LockedRunCommands:
    """The run's Commands, giving each program that gets the run's own environment (no `env` given) the lock's
    `held_env` as well (SPARK_LLM_LOCK_HELD, while the run holds the benchmark lock), so a spark-llm run started under
    it does not wait for its own lock (core.lock). A program given an explicit environment gets it exactly as given,
    with no SPARK_LLM_LOCK_HELD: an allow-list (a recipe script's), or the run's own environment plus a key (the vLLM
    docker run: the run's environment plus VLLM_API_KEY). The native servers are started by Processes, never through
    here."""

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
        check: bool = True,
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
            check=check,
        )

    def describe(self, text: str) -> None:
        self._inner.describe(text)

    def which(self, name: str) -> str | None:
        return self._inner.which(name)
