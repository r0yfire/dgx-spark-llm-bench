"""tools/oracle_drift.py: tests/oracle/ is the Bash tools as they are at the commit ORACLE_COMMIT names, and the ref the
gate compares with (main) holds the same Bash tools: else the gate fails until the change is ported (ORACLE_COMMIT and
tests/oracle/ moved to it). The Bash tools are followed on main: at the root of each of its own commits (its
first-parent line) until main holds the wrappers (a commit with tests/oracle/ORACLE_COMMIT), in tests/oracle/ after.
So a fix on main is drift whether or not main has been merged into the branch, and an edit of a wrapper is never."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools" / "oracle_drift.py"
FILES = ("spark-llm.sh", "aider-polyglot.sh", "auth-proxy.py", "speedtest.py", "aider-subset-60.txt")
WRAPPERS = ("spark-llm.sh", "aider-polyglot.sh")
MOVED = ("auth-proxy.py", "speedtest.py", "aider-subset-60.txt")  # into the package: gone from the root
# Git with no user or system configuration (no hooks, no signing), identical on every machine.
GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def git(repo: Path, *args: str) -> str:
    command = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
    return subprocess.run(command, env=GIT_ENV, check=True, capture_output=True, text=True).stdout.strip()


def tool_text(name: str) -> str:
    return "".join(f"line {n} of the Bash tool's {name}\n" for n in range(1, 21))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A scratch repository as this one is: main holds the Bash tools at its root (its tip is the oracle's commit);
    the branch `work`, checked out, has their copy in tests/oracle/ with ORACLE_COMMIT, then the wrappers at the root
    and the other three removed."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    for name in FILES:
        (repo / name).write_text(tool_text(name))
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
    for name in WRAPPERS:
        (repo / name).write_text(f'#!/usr/bin/env bash\n# the {name} wrapper\nuv run --frozen --project "$D" ...\n')
    git(repo, "rm", "-q", *MOVED)
    git(repo, "commit", "-q", "-am", "the wrappers")
    return repo


def drift(repo: Path, ref: str = "main") -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(TOOL), "--repo", str(repo), "--against", ref]
    return subprocess.run(command, env=GIT_ENV, capture_output=True, text=True, timeout=60)


def oracle_commit(repo: Path) -> str:
    return (repo / "tests" / "oracle" / "ORACLE_COMMIT").read_text().strip()


def commit_on(repo: Path, branch: str, edits: dict[str, str], message: str) -> str:
    """A commit on `branch` that appends a line to each file of `edits`; `work` checked out again after it."""
    git(repo, "switch", "-q", branch)
    for name, line in edits.items():
        with (repo / name).open("a") as file:
            file.write(f"{line}\n")
    git(repo, "commit", "-q", "-am", message)
    made = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-q", "work")
    return made


def fix_on_main(repo: Path, name: str = "spark-llm.sh") -> str:
    """A later fix on main to one of the Bash tools (a line added): its commit."""
    return commit_on(repo, "main", {name: "a fix on main"}, "a fix on main")


def merge_main_into_work(repo: Path) -> None:
    """main merged into the branch (GitHub's "Update branch"), each conflict settled by keeping the branch's side: the
    wrappers stay at the root, and a file the branch removed stays removed (a fix git's rename detection carries along
    lands where it carries it)."""
    try:
        git(repo, "merge", "-q", "--no-edit", "main")
    except subprocess.CalledProcessError:
        for path in git(repo, "diff", "--name-only", "--diff-filter=U").split():
            if git(repo, "ls-tree", "--name-only", "HEAD", "--", path):
                git(repo, "checkout", "--ours", "--", path)
                git(repo, "add", "--", path)
            else:
                git(repo, "rm", "-q", "--", path)
        git(repo, "commit", "-q", "--no-edit")


def merge_work_into_main(repo: Path) -> None:
    """The pull request merged into main (a merge commit), each conflict settled for the branch; `work` checked out
    again after it."""
    git(repo, "switch", "-q", "main")
    git(repo, "merge", "-q", "--no-ff", "--no-edit", "-X", "theirs", "work")
    git(repo, "switch", "-q", "work")


def port(repo: Path, commit: str) -> None:
    """The port of main's change: tests/oracle/ copied from `commit`'s Bash tools, ORACLE_COMMIT moved to it."""
    for name in FILES:
        (repo / "tests" / "oracle" / name).write_text(git(repo, "show", f"{commit}:{name}") + "\n")
    (repo / "tests" / "oracle" / "ORACLE_COMMIT").write_text(f"{commit}\n")


def change_message(name: str, commit: str, fixes: list[str], ref: str = "main") -> str:
    return (
        f"oracle drift: {ref} changes {name} after ORACLE_COMMIT {commit[:12]}: "
        + " ".join(fix[:12] for fix in fixes)
        + "\n"
    )


def port_advice(last: str, ref: str = "main") -> str:
    return (
        f"oracle drift: port the change, then copy the Bash tools as {ref} has them at {last[:12]} into tests/oracle/ "
        f"(git show {last[:12]}:<file>) and write that commit into tests/oracle/ORACLE_COMMIT\n"
    )


# ---------------------------------------------------------------- tests/oracle/ against ORACLE_COMMIT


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
    # ORACLE_COMMIT moved to a commit of main whose Bash tools are not the copies: one file gone, one changed
    git(repo, "switch", "-q", "main")
    git(repo, "rm", "-q", "aider-subset-60.txt")
    (repo / "spark-llm.sh").write_text("another spark-llm.sh\n")
    git(repo, "commit", "-q", "-am", "main without the subset")
    commit = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-q", "work")
    (repo / "tests" / "oracle" / "ORACLE_COMMIT").write_text(f"{commit}\n")

    result = drift(repo)

    assert result.returncode == 1
    assert f"oracle drift: aider-subset-60.txt is not in ORACLE_COMMIT {commit[:12]}\n" in result.stderr
    assert f"oracle drift: tests/oracle/spark-llm.sh differs from spark-llm.sh at ORACLE_COMMIT {commit[:12]}\n" in (
        result.stderr
    )


# ---------------------------------------------------------------- main's Bash tools against ORACLE_COMMIT


def test_a_later_fix_on_main_is_drift_until_ported(repo: Path) -> None:
    fix = fix_on_main(repo)

    result = drift(repo)

    assert (result.returncode, result.stdout) == (1, "")
    assert result.stderr == change_message("spark-llm.sh", oracle_commit(repo), [fix]) + port_advice(fix)

    port(repo, fix)
    assert drift(repo).returncode == 0


@pytest.mark.parametrize("name", FILES)
def test_a_later_fix_on_main_merged_into_the_branch_is_still_drift_until_ported(repo: Path, name: str) -> None:
    # Merging main into the branch puts the fix into HEAD's history, while the conflict on the root keeps the wrapper
    # (or, for a file the branch moved, git carries the fix where its rename detection says): the fix is still not in
    # the oracle until it is ported (review of Task 27, F1)
    commit = oracle_commit(repo)
    fix = fix_on_main(repo, name)
    merge_main_into_work(repo)

    result = drift(repo)

    assert (result.returncode, result.stdout) == (1, "")
    assert change_message(name, commit, [fix]) in result.stderr

    port(repo, fix)
    assert (drift(repo).returncode, drift(repo).stderr) == (0, "")


def test_each_change_on_main_is_named_with_its_commits(repo: Path) -> None:
    commit = oracle_commit(repo)
    first = fix_on_main(repo, "aider-subset-60.txt")
    second = commit_on(repo, "main", {"aider-subset-60.txt": "and another", "auth-proxy.py": "a proxy fix"}, "fixes")

    result = drift(repo)

    assert result.returncode == 1
    assert result.stderr == (
        change_message("auth-proxy.py", commit, [second])
        + change_message("aider-subset-60.txt", commit, [second, first])
        + port_advice(second)
    )


def test_a_file_main_removes_is_drift(repo: Path) -> None:
    git(repo, "switch", "-q", "main")
    git(repo, "rm", "-q", "speedtest.py")
    git(repo, "commit", "-q", "-m", "no speed test")
    removal = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-q", "work")

    result = drift(repo)

    assert result.returncode == 1
    assert (
        f"oracle drift: main removes speedtest.py after ORACLE_COMMIT {oracle_commit(repo)[:12]}: {removal[:12]}\n"
        in (result.stderr)
    )


# ---------------------------------------------------------------- once main holds the wrappers


def test_main_once_it_holds_the_wrappers_is_no_drift(repo: Path) -> None:
    git(repo, "switch", "-q", "main")
    git(repo, "merge", "-q", "--ff-only", "work")  # main's line is the branch's: its oracle commit, then the wrappers

    result = drift(repo)

    assert (result.returncode, result.stderr) == (0, "")


@pytest.mark.parametrize("checked_out", ["work", "main"])
def test_a_wrapper_only_edit_on_main_after_the_merge_is_no_drift(repo: Path, checked_out: str) -> None:
    # Once main holds the wrappers, its root files are the wrappers, never the Bash tools: an edit of one is not drift,
    # in a checkout that has it or one that does not yet
    merge_work_into_main(repo)
    commit_on(repo, "main", {name: "# a wrapper fix" for name in WRAPPERS}, "a wrapper fix")
    git(repo, "switch", "-q", checked_out)

    result = drift(repo)

    assert (result.returncode, result.stderr) == (0, "")


def test_a_fix_lost_when_main_merged_the_branch_is_drift(repo: Path) -> None:
    # main had a fix to the Bash tool, then merged the branch with the conflict settled for the wrapper, the fix never
    # ported: main's last commit with the Bash tools at its root still differs from ORACLE_COMMIT's
    commit = oracle_commit(repo)
    fix = fix_on_main(repo)
    merge_work_into_main(repo)
    git(repo, "switch", "-q", "main")

    result = drift(repo)

    assert result.returncode == 1
    assert change_message("spark-llm.sh", commit, [fix]) in result.stderr


def test_mains_own_oracle_copy_changed_after_the_merge_is_drift(repo: Path) -> None:
    # After the merge the Bash tools on main are its tests/oracle/: a change there, which this checkout lacks, is drift
    merge_work_into_main(repo)
    commit_on(repo, "main", {"tests/oracle/speedtest.py": "changed on main"}, "an oracle edit")

    result = drift(repo)

    assert result.returncode == 1
    assert (
        f"oracle drift: main's tests/oracle/speedtest.py differs from speedtest.py at ORACLE_COMMIT "
        f"{oracle_commit(repo)[:12]}\n"
    ) in result.stderr


# ---------------------------------------------------------------- what cannot be checked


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


def test_an_oracle_commit_off_mains_own_line_cannot_be_followed(repo: Path) -> None:
    # A commit main reached only through a merge (or not at all): its Bash tools cannot be followed along main's own
    # commits, so the tool says so and stops
    git(repo, "switch", "-q", "-c", "side", "main")
    (repo / "unrelated").write_text("x\n")
    git(repo, "add", "unrelated")
    git(repo, "commit", "-q", "-m", "a side commit")
    side = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-q", "work")
    (repo / "tests" / "oracle" / "ORACLE_COMMIT").write_text(f"{side}\n")

    result = drift(repo)

    assert result.returncode == 2
    assert result.stderr == (
        f"oracle drift: ORACLE_COMMIT {side[:12]} is not one of main's own commits (git rev-list --first-parent "
        "main): its Bash tools cannot be followed there\n"
    )


def test_an_oracle_commit_that_holds_the_wrappers_is_drift(repo: Path) -> None:
    wrappers = git(repo, "rev-parse", "HEAD")
    (repo / "tests" / "oracle" / "ORACLE_COMMIT").write_text(f"{wrappers}\n")

    result = drift(repo)

    assert result.returncode == 1
    assert (
        f"oracle drift: ORACLE_COMMIT {wrappers[:12]} holds the wrappers, not the Bash tools, at its root\n"
        in result.stderr
    )
