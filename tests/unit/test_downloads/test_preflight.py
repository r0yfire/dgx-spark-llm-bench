"""The disk preflight and the state folders (spark-llm.sh make_dirs and preflight 249-256)."""

from pathlib import Path

import pytest

from spark_llm.core.downloads import Downloads, make_dirs
from spark_llm.errors import CommandFailed, SparkLlmError
from tests.fakes import ConsoleLine
from tests.unit.machine import HOME, USER, machine, registry
from tests.unit.oracle_shell import run_bash

# ---------------------------------------------------------------- disk preflight and the state folders


def df_argv(folder: Path) -> list[str]:
    return ["df", "-BG", "--output=avail", str(folder)]


def test_preflight_measures_nearest_parent() -> None:
    # spark-llm.sh 253: a dry run creates nothing, so df measures the nearest existing parent of the state folder.
    new_home = USER / "new" / "spark-llm"
    m = machine({"SPARK_LLM_HOME": str(new_home)}, dry_run=True)
    m.commands.answer(df_argv(USER), "Avail\n   12G\n")

    with pytest.raises(SparkLlmError) as raised:
        Downloads(m.ctx).preflight(registry().engines["tensorfold"], 115)

    assert str(raised.value) == f"need ~115 GB free in {new_home} (have 12 GB)"
    assert not m.files.exists(new_home)
    assert [query.argv for query in m.commands.queries] == [df_argv(USER)]


def test_preflight_makes_the_state_folders_then_measures_them() -> None:
    m = machine()
    m.commands.answer(df_argv(HOME), "Avail\n  900G\n")

    Downloads(m.ctx).preflight(registry().engines["velogb10"], 75)

    assert all(m.files.is_dir(HOME / name) for name in ("models", "logs", "results", "speed"))
    assert m.commands.unused() == []


@pytest.mark.parametrize("engine", ["vllm", None])
def test_preflight_checks_docker_first_for_docker_engines_and_none(engine: str | None) -> None:
    m = machine({"USER": "ada"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "info"], returncode=1)

    with pytest.raises(SparkLlmError, match=r"^cannot talk to Docker \(is ada in the docker group\?\)$"):
        Downloads(m.ctx).preflight(None if engine is None else registry().engines[engine], 80)

    assert not m.files.exists(HOME / "models")  # before make_dirs and df


@pytest.mark.parametrize(
    "output",
    ["Avail\n 120G\n", "", "Avail\n", "Avail\n 007G\n", "Avail\n80G", "Avail\n80G\n\n", " Avail\n1.5T 80G\n"],
)
def test_preflight_reads_df_as_tail_and_tr_do(output: str) -> None:
    # free=$(df -BG --output=avail "$d" | tail -1 | tr -dc 0-9): the digits of the last line, "?" when it has none.
    result = run_bash('printf %s "$OUT" | tail -1 | tr -dc 0-9', {"OUT": output})
    free = result.stdout
    m = machine()
    m.commands.answer(df_argv(HOME), output)
    preflight = Downloads(m.ctx).preflight

    if free and int(free) >= 80:
        preflight(registry().engines["tensorfold"], 80)
    else:
        with pytest.raises(SparkLlmError) as raised:
            preflight(registry().engines["tensorfold"], 80)
        assert str(raised.value) == f"need ~80 GB free in {HOME} (have {free or '?'} GB)"


def test_preflight_ends_the_run_when_df_fails() -> None:
    # Under pipefail the assignment fails with df's status, and set -e ends the script with df's own message.
    m = machine()
    m.commands.answer(df_argv(HOME), stderr="df: /home/ada/spark-llm: Input/output error\n", returncode=1)

    with pytest.raises(CommandFailed) as raised:
        Downloads(m.ctx).preflight(registry().engines["tensorfold"], 80)

    # df's stderr is on the terminal, as df wrote it (the oracle reads only its stdout): shown, not printed again
    assert (raised.value.argv, raised.value.returncode, raised.value.shown) == (df_argv(HOME), 1, True)
    assert m.commands.queries[-1].show_stderr
    assert m.console.lines[-1] == ConsoleLine("err", "df: /home/ada/spark-llm: Input/output error\n")


def test_make_dirs_skips_under_dry_run() -> None:
    real, dry = machine(), machine(dry_run=True)

    make_dirs(real.ctx)
    make_dirs(dry.ctx)

    assert [real.files.is_dir(HOME / n) for n in ("models", "logs", "results", "speed")] == [True] * 4
    assert [dry.files.is_dir(HOME / n) for n in ("models", "results", "speed")] == [False] * 3
