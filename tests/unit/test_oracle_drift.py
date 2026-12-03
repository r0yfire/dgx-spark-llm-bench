"""tools/oracle_drift.py: a change on main to one of the Bash tools fails the gate until tests/oracle/ follows."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools" / "oracle_drift.py"
FILES = ("spark-llm.sh", "aider-polyglot.sh", "auth-proxy.py", "speedtest.py", "aider-subset-60.txt")
# Git with no user or system configuration (no hooks, no signing), identical on every machine.
GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def git(repo: Path, *args: str) -> None:
    command = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
    subprocess.run(command, env=GIT_ENV, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A scratch repository whose committed tools match its tests/oracle/ copy."""
    repo = tmp_path / "repo"
    (repo / "tests" / "oracle").mkdir(parents=True)
    for name in FILES:
        for path in (repo / name, repo / "tests" / "oracle" / name):
            path.write_text(f"the {name} of the scratch repo\n")
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "tools")
    return repo


def drift(repo: Path, ref: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(TOOL), "--repo", str(repo), "--against", ref]
    return subprocess.run(command, env=GIT_ENV, capture_output=True, text=True, timeout=60)


def test_no_drift_passes(repo: Path) -> None:
    result = drift(repo, "main")

    assert (result.returncode, result.stderr) == (0, "")
    assert result.stdout == "oracle drift: tests/oracle/ matches main\n"


def test_oracle_drift_detects_change(repo: Path) -> None:
    (repo / "spark-llm.sh").write_text("a fix on main\n")
    (repo / "aider-subset-60.txt").write_text("another list\n")
    git(repo, "commit", "-q", "-am", "a fix on main")

    result = drift(repo, "main")

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == (
        "oracle drift: spark-llm.sh at main differs from tests/oracle/spark-llm.sh\n"
        "oracle drift: aider-subset-60.txt at main differs from tests/oracle/aider-subset-60.txt\n"
        "oracle drift: port the change, then copy the files from main into tests/oracle/ "
        "(git show main:<file>) and update tests/oracle/ORACLE_COMMIT\n"
    )
    assert drift(repo, "main~1").returncode == 0  # the commit before the fix still matches


def test_drift_in_the_copy_is_found_too(repo: Path) -> None:
    (repo / "tests" / "oracle" / "speedtest.py").write_text("edited in place\n")

    result = drift(repo, "main")

    assert result.returncode == 1
    assert "oracle drift: speedtest.py at main differs from tests/oracle/speedtest.py\n" in result.stderr


def test_a_tool_no_longer_on_the_ref_is_skipped(repo: Path) -> None:
    git(repo, "rm", "-q", "aider-polyglot.sh")
    git(repo, "commit", "-q", "-m", "drop it")

    result = drift(repo, "main")

    assert (result.returncode, result.stderr) == (0, "")
    assert result.stdout == (
        "oracle drift: aider-polyglot.sh is not in main: not compared\noracle drift: tests/oracle/ matches main\n"
    )


def test_an_unknown_ref_is_an_error(repo: Path) -> None:
    result = drift(repo, "origin/main")  # the scratch repo has no remote, and the tool never fetches

    assert result.returncode == 2
    assert result.stderr == "oracle drift: unknown ref 'origin/main' (the gate does not fetch: git fetch first)\n"


def test_a_missing_copy_is_an_error(repo: Path) -> None:
    (repo / "tests" / "oracle" / "auth-proxy.py").unlink()

    result = drift(repo, "main")

    assert result.returncode == 1
    assert "oracle drift: tests/oracle/auth-proxy.py is missing\n" in result.stderr
