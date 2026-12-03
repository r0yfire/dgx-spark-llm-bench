"""The state folder's layout: the names spark-llm.sh uses (compared with the oracle where it names them in a
variable), and the package's own lock file."""

import dataclasses
from pathlib import Path

import pytest

from spark_llm.paths import StatePaths
from spark_llm.registry import Registry
from tests.unit.oracle_shell import BASE, oracle_variables
from tests.unit.test_allowlists import ORACLE_SCRIPT, oracle_function

HOME = Path("/srv/state")


def test_paths_names() -> None:
    paths = StatePaths(HOME)

    assert paths.home == HOME
    assert paths.key_file == HOME / ".api_key"
    assert paths.active == HOME / ".active"
    assert paths.active_meta == HOME / ".active.json"
    assert paths.models == HOME / "models"
    assert paths.logs == HOME / "logs"
    assert paths.results == HOME / "results"
    assert paths.speed == HOME / "speed"
    assert paths.venv == HOME / "venv"


def test_paths_are_the_oracle_names() -> None:
    oracle = oracle_variables(["KEYFILE", "ACTIVE", "ACTIVE_META"])
    paths = StatePaths(Path(BASE))

    assert (str(paths.key_file), str(paths.active), str(paths.active_meta)) == (
        oracle["KEYFILE"],
        oracle["ACTIVE"],
        oracle["ACTIVE_META"],
    )
    # make_dirs: mkdir -p "$BASE/models" "$BASE/logs" "$BASE/results" "$BASE/speed"
    made = [f'"$BASE/{path.name}"' for path in (paths.models, paths.logs, paths.results, paths.speed)]
    assert f"mkdir -p {' '.join(made)};" in oracle_function("make_dirs")


def test_the_lock_is_the_package_own() -> None:
    # Not an oracle name: the gate (and, later, the package's benchmarks) take it; spark-llm.sh never does.
    assert StatePaths(HOME).lock == HOME / ".bench.lock"
    assert ".bench.lock" not in ORACLE_SCRIPT.read_text()


def test_pid_file_names_come_only_from_the_engine_declarations() -> None:
    # One source: each engine.toml's [paths] (checked against the oracle's *_PID variables by test_declarations).
    assert not hasattr(StatePaths, "pid_file")
    declared = {
        key: name for engine in Registry.load().engines.values() for key, name in engine.paths.items() if "pid" in key
    }
    assert declared
    assert all(name.startswith(".") and name.endswith(".pid") and "/" not in name for name in declared.values())


def test_paths_follow_the_home_they_are_given(tmp_path: Path) -> None:
    paths = StatePaths(tmp_path)

    assert paths.key_file.parent == tmp_path
    assert paths.models.parent == tmp_path


def test_paths_are_frozen() -> None:
    paths = StatePaths(HOME)

    with pytest.raises(dataclasses.FrozenInstanceError):
        paths.home = Path("/elsewhere")  # type: ignore[misc]
