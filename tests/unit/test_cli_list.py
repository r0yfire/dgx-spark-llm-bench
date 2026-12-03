"""`spark-llm list`: the models and the engines each runs on, as the Bash `--list` prints them."""

import subprocess
import sys
from pathlib import Path

import pytest

from spark_llm import cli
from tests.unit.oracle_shell import oracle_calls


@pytest.fixture(scope="module")
def oracle_list() -> str:
    ((status, output),) = oracle_calls(["list_models"])
    assert status == 0
    return output + "\n"


def test_list_prints_the_oracle_list(capsys: pytest.CaptureFixture[str], oracle_list: str) -> None:
    assert cli.main(["list"]) == 0
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == (oracle_list, "")


def test_list_without_docker(tmp_path: Path, oracle_list: str) -> None:
    # No docker (an empty PATH), no HOME and no SPARK_LLM_HOME: list reads only the packaged files.
    empty = tmp_path / "empty"
    empty.mkdir()

    result = subprocess.run(
        [sys.executable, "-m", "spark_llm", "list"],
        env={"PATH": str(empty)},
        cwd=empty,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert (result.returncode, result.stdout, result.stderr) == (0, oracle_list, "")
    assert list(empty.iterdir()) == []  # no state folder, nothing written
