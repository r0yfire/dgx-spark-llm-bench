"""tools/oracle_drift.py: tests/oracle/ is the Bash tools as they are at the commit ORACLE_COMMIT names, and the ref the
gate compares with (origin/main) has not changed them since in a commit this checkout lacks; else the gate fails until
the change is ported and tests/oracle/ follows. The repository's root holds only the wrappers now (Task 27), so the
root's files are never what the oracle is compared with."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools" / "oracle_drift.py"
FILES = ("spark-llm.sh", "aider-polyglot.sh", "auth-proxy.py", "speedtest.py", "aider-subset-60.txt")
MOVED = ("auth-proxy.py", "speedtest.py", "aider-subset-60.txt")  # into the package: gone from the root
# Git with no user or system configuration (no hooks, no signing), identical on every machine.
GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def git(repo: Path, *args: str) -> str:
    command = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
    return subprocess.run(command, env=GIT_ENV, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A scratch repository as this one is: main holds the Bash tools at its root (its tip is the oracle's commit);
    the branch `work`, checked out, has their copy in tests/oracle/ with ORACLE_COMMIT, then the wrappers at the root
    and the other three removed."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    for name in FILES:
        (repo / name).write_text(f"the {name} of the Bash tool\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "tools")
    oracle_commit = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-q", "-c", "work")
    (repo / "tests" / "oracle").mkdir(parents=True)
    for name in FILES:
        (repo / "tests" / "oracle" / name).write_bytes((repo / name).read_bytes())
    (repo / "tests" / "oracle" / "ORACLE_COMMIT").write_text(f"{oracle_commit}\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "the oracle")
    for name in ("spark-llm.sh", "aider-polyglot.sh"):
        (repo / name).write_text("exec uv run --frozen ...\n")
    git(repo, "rm", "-q", *MOVED)
    git(repo, "commit", "-q", "-am", "the wrappers")
    return repo


def drift(repo: Path, ref: str = "main") -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(TOOL), "--repo", str(repo), "--against", ref]
    return subprocess.run(command, env=GIT_ENV, capture_output=True, text=True, timeout=60)


def oracle_commit(repo: Path) -> str:
    return (repo / "tests" / "oracle" / "ORACLE_COMMIT").read_text().strip()


def fix_on_main(repo: Path, name: str = "spark-llm.sh") -> str:
    """A later fix on main to one of the Bash tools: its commit."""
    git(repo, "switch", "-q", "main")
    (repo / name).write_text("a fix on main\n")
    git(repo, "commit", "-q", "-am", "a fix on main")
    fix = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-q", "work")
    return fix


def test_no_drift_passes_though_the_root_holds_the_wrappers(repo: Path) -> None:
    result = drift(repo)

    commit = oracle_commit(repo)
    assert (result.returncode, result.stderr) == (0, "")
    assert result.stdout == (
        f"oracle drift: tests/oracle/ matches ORACLE_COMMIT {commit[:12]}, and main has not changed its files since\n"
    )


def test_a_copy_edited_in_place_is_drift(repo: Path) -> None:
    (repo / "tests" / "oracle" / "speedtest.py").write_text("edited in place\n")

    result = drift(repo)

    commit = oracle_commit(repo)
    assert (result.returncode, result.stdout) == (1, "")
    assert result.stderr == (
        f"oracle drift: tests/oracle/speedtest.py differs from speedtest.py at ORACLE_COMMIT {commit[:12]}\n"
        "oracle drift: tests/oracle/ must hold the files as they are at the commit tests/oracle/ORACLE_COMMIT names "
        "(git show <commit>:<file>)\n"
    )


def test_a_missing_copy_is_drift(repo: Path) -> None:
    (repo / "tests" / "oracle" / "auth-proxy.py").unlink()

    result = drift(repo)

    assert result.returncode == 1
    assert "oracle drift: tests/oracle/auth-proxy.py is missing\n" in result.stderr


def test_a_file_the_oracles_commit_lacks_is_drift(repo: Path) -> None:
    # ORACLE_COMMIT moved to a commit without the Bash tools (the wrappers' own): the copies are no longer its files
    (repo / "tests" / "oracle" / "ORACLE_COMMIT").write_text(f"{git(repo, 'rev-parse', 'HEAD')}\n")

    result = drift(repo)

    commit = git(repo, "rev-parse", "HEAD")
    assert result.returncode == 1
    assert f"oracle drift: aider-subset-60.txt is not in ORACLE_COMMIT {commit[:12]}\n" in result.stderr
    assert f"oracle drift: tests/oracle/spark-llm.sh differs from spark-llm.sh at ORACLE_COMMIT {commit[:12]}\n" in (
        result.stderr
    )


def test_a_later_fix_on_main_is_drift_until_ported(repo: Path) -> None:
    fix = fix_on_main(repo)

    result = drift(repo)

    commit = oracle_commit(repo)
    assert (result.returncode, result.stdout) == (1, "")
    assert result.stderr == (
        f"oracle drift: main changes spark-llm.sh after ORACLE_COMMIT {commit[:12]}, in a commit this checkout lacks: "
        f"{fix[:12]}\n"
        "oracle drift: port the change, then copy the files from main into tests/oracle/ (git show main:<file>) and "
        "write main's commit into tests/oracle/ORACLE_COMMIT\n"
    )

    # ported: the copies are main's files and ORACLE_COMMIT names main's commit
    for name in FILES:
        (repo / "tests" / "oracle" / name).write_text(git(repo, "show", f"main:{name}") + "\n")
    (repo / "tests" / "oracle" / "ORACLE_COMMIT").write_text(f"{fix}\n")
    assert drift(repo).returncode == 0


def test_main_once_it_holds_the_wrappers_is_no_drift(repo: Path) -> None:
    # After the merge, main's root holds the wrappers and no longer the other three: its commits that changed them are
    # this checkout's own
    git(repo, "switch", "-q", "main")
    git(repo, "merge", "-q", "--ff-only", "work")

    result = drift(repo)

    assert (result.returncode, result.stderr) == (0, "")


def test_each_moved_file_is_watched_on_main_too(repo: Path) -> None:
    fix = fix_on_main(repo, "aider-subset-60.txt")

    result = drift(repo)

    assert result.returncode == 1
    assert f"main changes aider-subset-60.txt after ORACLE_COMMIT {oracle_commit(repo)[:12]}" in result.stderr
    assert fix[:12] in result.stderr


def test_an_unknown_ref_is_an_error(repo: Path) -> None:
    result = drift(repo, "origin/main")  # the scratch repo has no remote, and the tool never fetches

    assert result.returncode == 2
    assert result.stderr == "oracle drift: unknown ref 'origin/main' (the gate does not fetch: git fetch first)\n"


@pytest.mark.parametrize("text", ["", "not a commit\n", "0" * 40 + "\n"])
def test_an_oracle_commit_this_checkout_cannot_read_is_an_error(repo: Path, text: str) -> None:
    (repo / "tests" / "oracle" / "ORACLE_COMMIT").write_text(text)

    result = drift(repo)

    assert result.returncode == 2
    assert result.stderr.startswith("oracle drift: tests/oracle/ORACLE_COMMIT ")
