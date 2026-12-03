"""The state folder's layout: every name is the one spark-llm.sh uses."""

import dataclasses
from pathlib import Path

import pytest

from spark_llm.paths import StatePaths

HOME = Path("/srv/state")


def test_paths_names() -> None:
    paths = StatePaths(HOME)

    assert paths.home == HOME
    assert paths.key_file == HOME / ".api_key"
    assert paths.active == HOME / ".active"
    assert paths.active_meta == HOME / ".active.json"
    assert paths.lock == HOME / ".bench.lock"
    assert paths.models == HOME / "models"
    assert paths.logs == HOME / "logs"
    assert paths.results == HOME / "results"
    assert paths.speed == HOME / "speed"
    assert paths.venv == HOME / "venv"


@pytest.mark.parametrize(
    ("name", "file_name"),
    [
        ("polystrata", ".polystrata.pid"),
        ("velogb10-proxy", ".velogb10-proxy.pid"),
        ("sglang-proxy", ".sglang-proxy.pid"),
    ],
)
def test_pid_file_is_dot_name_dot_pid(name: str, file_name: str) -> None:
    assert StatePaths(HOME).pid_file(name) == HOME / file_name


def test_paths_follow_the_home_they_are_given(tmp_path: Path) -> None:
    paths = StatePaths(tmp_path)

    assert paths.key_file.parent == tmp_path
    assert paths.models.parent == tmp_path
    assert paths.pid_file("strata").parent == tmp_path


def test_paths_are_frozen() -> None:
    paths = StatePaths(HOME)

    with pytest.raises(dataclasses.FrozenInstanceError):
        paths.home = Path("/elsewhere")  # type: ignore[misc]
