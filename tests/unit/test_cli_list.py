"""`spark-llm list`: the models and the engines each runs on, as the Bash `--list` prints them (the lines themselves
are checked against the oracle by test_registry.py's test_list_lines_match_oracle_format)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.registry import Registry


@pytest.fixture(scope="module")
def listing() -> str:
    return "".join(f"{line}\n" for line in Registry.load().list_lines())


def test_list_prints_the_registry_list(capsys: pytest.CaptureFixture[str], listing: str) -> None:
    assert cli.main(["list"]) == 0
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == (listing, "")


def test_list_without_docker(tmp_path: Path, listing: str) -> None:
    # No docker (an empty PATH), no HOME and no SPARK_LLM_HOME: list reads only the packaged files. PYTHONPATH, when
    # set, is kept so the child imports the same package as this process.
    empty = tmp_path / "empty"
    empty.mkdir()
    keep = {"PYTHONPATH": os.environ["PYTHONPATH"]} if "PYTHONPATH" in os.environ else {}

    result = subprocess.run(
        [sys.executable, "-m", "spark_llm", "list"],
        env={"PATH": str(empty), **keep},
        cwd=empty,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert (result.returncode, result.stdout, result.stderr) == (0, listing, "")
    assert list(empty.iterdir()) == []  # no state folder, nothing written
