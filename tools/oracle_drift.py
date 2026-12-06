"""Fail when tests/oracle/ is not the Bash tools as they are at ORACLE_COMMIT, or a git ref holds other Bash tools.

    uv run python tools/oracle_drift.py --against origin/main [--repo PATH]

The parity tests read tests/oracle/: the Bash tools (spark-llm.sh, aider-polyglot.sh and the files beside them) at the
commit tests/oracle/ORACLE_COMMIT names. Two checks:

- each copy in tests/oracle/ is that file as it is at ORACLE_COMMIT, byte for byte (a copy edited in place, missing,
  or a file the commit lacks is drift);
- the ref (main) holds the same Bash tools as ORACLE_COMMIT. They are followed along the ref's own commits (its
  first-parent line, on which ORACLE_COMMIT must be): at each commit's root until the first one that holds the
  wrappers (the first with tests/oracle/ORACLE_COMMIT, where this branch is merged), in that commit's tests/oracle/
  from there on. So the ref's last commit with the Bash tools at its root must hold ORACLE_COMMIT's files (a later fix
  there is drift until it is ported: tests/oracle/ copied from that commit and ORACLE_COMMIT moved to it, whether or
  not the ref has been merged into this branch, review of Task 27, F1), and once the ref holds the wrappers, its
  tests/oracle/ must too; an edit of a wrapper at its root is never drift.

Exit status 1 names each problem, 0 when there is none, 2 for an unknown ref or an ORACLE_COMMIT this checkout cannot
read or follow on the ref. Reads only what the repository already has: it never fetches.
"""

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

FILES = ("spark-llm.sh", "aider-polyglot.sh", "auth-proxy.py", "speedtest.py", "aider-subset-60.txt")
ORACLE = Path("tests") / "oracle"
COMMIT_FILE = ORACLE / "ORACLE_COMMIT"


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False)


def is_commit(repo: Path, ref: str) -> bool:
    return git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode == 0


def oracle_commit(repo: Path) -> str | None:
    """The commit ORACLE_COMMIT names, when it is one full hash of a commit this checkout has; else None, said."""
    path = repo / COMMIT_FILE
    text = path.read_text() if path.is_file() else ""
    commit = text.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        print(f"oracle drift: {COMMIT_FILE} does not hold a commit's full hash ({text!r})", file=sys.stderr)
        return None
    if not is_commit(repo, commit):
        print(
            f"oracle drift: {COMMIT_FILE} names {commit}, which this checkout lacks (git fetch first)", file=sys.stderr
        )
        return None
    return commit


def copy_problems(repo: Path, commit: str) -> list[str]:
    """Each copy in tests/oracle/ that is not its file at `commit`."""
    short = commit[:12]
    problems = []
    for name in FILES:
        copy = repo / ORACLE / name
        blob = git(repo, "cat-file", "blob", f"{commit}:{name}")
        if blob.returncode != 0:
            problems.append(f"{name} is not in ORACLE_COMMIT {short}")
        elif not copy.is_file():
            problems.append(f"{ORACLE / name} is missing")
        elif blob.stdout != copy.read_bytes():
            problems.append(f"{ORACLE / name} differs from {name} at ORACLE_COMMIT {short}")
    return problems


def blob(repo: Path, commit: str, path: str | Path) -> bytes | None:
    """The bytes of `path` at `commit`, None when it has no such file."""
    found = git(repo, "cat-file", "blob", f"{commit}:{path}")
    return found.stdout if found.returncode == 0 else None


def own_commits(repo: Path, ref: str) -> list[str]:
    """The ref's own commits (its first-parent line), oldest first."""
    return git(repo, "rev-list", "--first-parent", "--reverse", ref).stdout.decode().split()


@dataclass(frozen=True)
class Followed:
    """Where the ref's Bash tools are: `last`, its last own commit with them at its root, and `switch`, its first own
    commit that holds the wrappers (None while it holds none)."""

    last: str
    switch: str | None


def follow(repo: Path, commit: str, ref: str) -> Followed | None:
    """The ref's Bash tools after `commit` (None, said, when `commit` is not one of the ref's own commits)."""
    line = own_commits(repo, ref)
    if commit not in line:
        print(
            f"oracle drift: ORACLE_COMMIT {commit[:12]} is not one of {ref}'s own commits (git rev-list "
            f"--first-parent {ref}): its Bash tools cannot be followed there",
            file=sys.stderr,
        )
        return None
    last = commit
    for later in line[line.index(commit) + 1 :]:
        if blob(repo, later, COMMIT_FILE) is not None:
            return Followed(last, later)
        last = later
    return Followed(last, None)


def ref_problems(repo: Path, commit: str, ref: str, followed: Followed) -> tuple[list[str], list[str]]:
    """What differs between the ref's Bash tools and `commit`'s: at the root of its last commit that holds them there
    (each file with the own commits that changed it since), then, once it holds the wrappers, in its tests/oracle/."""
    at_root, in_oracle = [], []
    for name in FILES:
        theirs = blob(repo, followed.last, name)
        if theirs != blob(repo, commit, name):
            listed = git(repo, "rev-list", "--first-parent", f"{commit}..{followed.last}", "--", name)
            changes = " ".join(change[:12] for change in listed.stdout.decode().split()) or followed.last[:12]
            verb = "removes" if theirs is None else "changes"
            at_root.append(f"{ref} {verb} {name} after ORACLE_COMMIT {commit[:12]}: {changes}")
    if followed.switch is not None:
        for name in FILES:
            if blob(repo, ref, ORACLE / name) != blob(repo, commit, name):
                in_oracle.append(f"{ref}'s {ORACLE / name} differs from {name} at ORACLE_COMMIT {commit[:12]}")
    return at_root, in_oracle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--against", required=True, help="the git ref whose Bash tools tests/oracle/ must hold")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1], help="the repository")
    args = parser.parse_args(argv)
    ref: str = args.against

    if not is_commit(args.repo, ref):
        print(f"oracle drift: unknown ref '{ref}' (the gate does not fetch: git fetch first)", file=sys.stderr)
        return 2
    commit = oracle_commit(args.repo)
    if commit is None:
        return 2
    copies = copy_problems(args.repo, commit)
    if blob(args.repo, commit, COMMIT_FILE) is not None:
        copies.append(f"ORACLE_COMMIT {commit[:12]} holds the wrappers, not the Bash tools, at its root")
        at_root: list[str] = []
        in_oracle: list[str] = []
        followed = None
    else:
        followed = follow(args.repo, commit, ref)
        if followed is None:
            return 2
        at_root, in_oracle = ref_problems(args.repo, commit, ref, followed)
    for problem in [*copies, *at_root, *in_oracle]:
        print(f"oracle drift: {problem}", file=sys.stderr)
    if copies:
        print(
            f"oracle drift: {ORACLE}/ must hold the files as they are at the commit {COMMIT_FILE} names "
            "(git show <commit>:<file>)",
            file=sys.stderr,
        )
    if at_root and followed is not None:
        last = followed.last[:12]
        print(
            f"oracle drift: port the change, then copy the Bash tools as {ref} has them at {last} into {ORACLE}/ "
            f"(git show {last}:<file>) and write that commit into {COMMIT_FILE}",
            file=sys.stderr,
        )
    if in_oracle:
        print(
            f"oracle drift: {ref} holds other Bash tools in {ORACLE}/ than this checkout: merge {ref} in",
            file=sys.stderr,
        )
    if copies or at_root or in_oracle:
        return 1
    print(f"oracle drift: {ORACLE}/ matches ORACLE_COMMIT {commit[:12]}, and {ref} has not changed its files since")
    return 0


if __name__ == "__main__":
    sys.exit(main())
