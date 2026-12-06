"""Fail when tests/oracle/ is not the Bash tools as they are at ORACLE_COMMIT, or a git ref changed them since.

    uv run python tools/oracle_drift.py --against origin/main [--repo PATH]

The parity tests read tests/oracle/: the Bash tools (spark-llm.sh, aider-polyglot.sh and the files beside them) at the
commit tests/oracle/ORACLE_COMMIT names. The repository's root no longer holds them (spark-llm.sh and
aider-polyglot.sh are wrappers around the package; the other three moved into it), so two checks, neither of which
reads the root's files:

- each copy in tests/oracle/ is that file as it is at ORACLE_COMMIT, byte for byte (a copy edited in place, missing,
  or a file the commit lacks is drift);
- the ref (main) has not changed one of them after ORACLE_COMMIT in a commit this checkout lacks: a later fix on main
  must be noticed and ported, then the copies taken from main's commit and ORACLE_COMMIT moved to it. Commits this
  checkout has are never drift: once main holds this branch, its own commits that made the wrappers are among them.

Exit status 1 names each problem, 0 when there is none, 2 for an unknown ref or an ORACLE_COMMIT this checkout cannot
read. Reads only what the repository already has: it never fetches.
"""

import argparse
import re
import subprocess
import sys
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


def ref_problems(repo: Path, commit: str, ref: str) -> list[str]:
    """Each file `ref` changed after `commit` in commits HEAD lacks, with those commits."""
    problems = []
    for name in FILES:
        listed = git(repo, "rev-list", ref, f"^{commit}", "^HEAD", "--", name)
        changes = " ".join(change[:12] for change in listed.stdout.decode().split())
        if listed.returncode != 0:
            problems.append(f"cannot list {ref}'s commits that change {name}: {listed.stderr.decode().strip()}")
        elif changes:
            problems.append(
                f"{ref} changes {name} after ORACLE_COMMIT {commit[:12]}, in a commit this checkout lacks: {changes}"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--against", required=True, help="the git ref that must not have changed the tools since")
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
    changes = ref_problems(args.repo, commit, ref)
    for problem in [*copies, *changes]:
        print(f"oracle drift: {problem}", file=sys.stderr)
    if copies:
        print(
            f"oracle drift: {ORACLE}/ must hold the files as they are at the commit {COMMIT_FILE} names "
            "(git show <commit>:<file>)",
            file=sys.stderr,
        )
    if changes:
        print(
            f"oracle drift: port the change, then copy the files from {ref} into {ORACLE}/ (git show {ref}:<file>) "
            f"and write {ref}'s commit into {COMMIT_FILE}",
            file=sys.stderr,
        )
    if copies or changes:
        return 1
    print(f"oracle drift: {ORACLE}/ matches ORACLE_COMMIT {commit[:12]}, and {ref} has not changed its files since")
    return 0


if __name__ == "__main__":
    sys.exit(main())
