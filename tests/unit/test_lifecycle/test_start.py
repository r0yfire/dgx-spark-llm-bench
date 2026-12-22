"""The Lifecycle's start (spark-llm.sh start_model 1521-1566), in the oracle's order."""

from collections.abc import Callable
from pathlib import Path

import pytest

from spark_llm.core import lifecycle as lifecycle_module
from spark_llm.core.engine import Launch, Prepared
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.errors import SparkLlmError
from spark_llm.schema import Build
from tests.fakes import ConsoleLine
from tests.unit.machine import HOME, machine, registry
from tests.unit.test_lifecycle.helpers import (
    BUILDS,
    Spy,
    SpyLock,
    oracle_steps,
    package_steps,
    spies,
    with_implicit_steps,
)

# ---------------------------------------------------------------- start


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize(("model", "engine"), BUILDS)
def test_start_order_matches_oracle(model: str, engine: str, dry_run: bool, steps: list[str], tmp_path: Path) -> None:
    m = machine(dry_run=dry_run)
    events = steps

    Lifecycle(m.ctx, spies(m, events), lock=SpyLock(events)).start(model, engine)
    status, _, oracle = oracle_steps(f"DRY={int(dry_run)}; start_model {model} {engine}", tmp_path)

    assert status == 0
    assert package_steps(events) == with_implicit_steps(oracle)


def test_start_calls_every_engines_settings_check_in_registry_order(steps: list[str]) -> None:
    m = machine()

    Lifecycle(m.ctx, spies(m, steps), lock=SpyLock(steps)).start("cybertiel", "llamacpp")

    checks = [event.removeprefix("check_options ") for event in steps if event.startswith("check_options ")]
    assert checks == list(registry().engines)
    assert steps.index("context") < steps.index("need_docker") < steps.index("check_options polystrata")


def test_start_takes_the_lock_once_the_state_folder_is_made(steps: list[str]) -> None:
    # The oracle first makes the state folder at make_dirs (1543): the lock (which makes {BASE}/.bench.lock) comes
    # no earlier, so a start refused before it leaves no state folder behind.
    m = machine()

    Lifecycle(m.ctx, spies(m, steps), lock=SpyLock(steps)).start("flashnext-abl", "velogb10")

    assert steps[steps.index("make_dirs") + 1 : steps.index("make_dirs") + 3] == ["lock", "ensure_key"]


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_start_checks_the_key_file_before_anything_is_made_or_stopped(dry_run: bool, steps: list[str]) -> None:
    # ApiKey.check, a read of the key file that refuses one that is not UTF-8 text, comes with the checks before
    # anything is made, locked, stopped or launched: after the settings checks and the missing verdict, before
    # make_dirs, and so in a real run before the lock and ensure_key
    m = machine(dry_run=dry_run)

    Lifecycle(m.ctx, spies(m, steps), lock=SpyLock(steps)).start("flashnext-abl", "velogb10")

    assert steps.count("check_key") == 1
    assert steps.index("check_options polystrata") < steps.index("set_model_args") < steps.index("check_key")
    assert steps.index("check_key") + 1 == steps.index("make_dirs") < steps.index("stop_all")
    assert ("lock" in steps) == ("ensure_key" in steps) == (not dry_run)


@pytest.mark.parametrize(("model", "engine"), [("cybertiel", "llamacpp"), ("flashnext-abl", "velogb10")])
def test_missing_fails_before_stop_all(model: str, engine: str, steps: list[str], tmp_path: Path) -> None:
    m = machine()
    missing = ("weights (/x)", "image y")

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, spies(m, steps, missing), lock=SpyLock(steps)).start(model, engine)
    status, output, oracle = oracle_steps(f"start_model {model} {engine}", tmp_path, {"MISSING": "\n".join(missing)})

    assert f"error: {raised.value}" == output
    assert str(raised.value) == f"cannot start {model} on {engine}, missing: weights (/x); image y (run --install " \
        f"{model} --engine {engine})"  # fmt: skip
    assert (status, package_steps(steps)) == (1, oracle)
    assert "stop_all" not in steps and "make_dirs" not in steps and "lock" not in steps


@pytest.mark.parametrize(("model", "engine"), [("cybertiel", "llamacpp"), ("flashnext-abl", "velogb10")])
def test_dry_run_missing_message(model: str, engine: str, steps: list[str], tmp_path: Path) -> None:
    m = machine(dry_run=True)
    missing = ("GGUF weights (/x)", "image y")

    Lifecycle(m.ctx, spies(m, steps, missing)).start(model, engine)
    status, output, oracle = oracle_steps(
        f"DRY=1; say(){{ printf '%s\\n' \"$*\"; }}; start_model {model} {engine}",
        tmp_path,
        {"MISSING": "\n".join(missing)},
    )

    assert m.console.lines == [ConsoleLine("say", output)]
    assert output == f"(dry run: {model} on {engine} is not installed yet; missing: GGUF weights (/x); image y)"
    assert (status, package_steps(steps)) == (0, oracle)


def test_start_passes_context_and_model_args_to_the_run_config_and_active_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = machine()
    seen: dict[str, object] = {}

    class ActiveState:
        def __init__(self, ctx: object) -> None: ...

        def write(self, build: Build, context: str, run_config: Callable[[], dict[str, str]]) -> None:
            seen.update(build=build, context=context, config=run_config())

    def wait_ready(ctx: object, **kwargs: object) -> None:
        seen.update(kwargs)

    class Engine(Spy):
        def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
            return {"context": prepared.context, "args": " ".join(prepared.model_args), "c": str(launch.container)}

    monkeypatch.setattr(lifecycle_module, "ActiveState", ActiveState)
    monkeypatch.setattr(lifecycle_module, "wait_ready", wait_ready)
    monkeypatch.setattr(Lifecycle, "stop_all", lambda self: None)
    events: list[str] = []
    m.files.add_file(HOME / ".api_key", "sk-local-x\n", mode=0o600)

    Lifecycle(m.ctx, [Engine(m, name, events) for name in registry().engines]).start("flashnext-abl", "velogb10")

    assert seen["context"] == "4096"
    assert seen["config"] == {"context": "4096", "args": "--flag", "c": "llm-x"}
    assert (seen["model"], seen["served"], seen["engine_name"]) == ("flashnext-abl", "Qwen3.8-Flash-Next-Uncensored",
                                                                    "velogb10")  # fmt: skip
    assert seen["must_refuse"] == registry().engines["velogb10"].must_refuse_extra
