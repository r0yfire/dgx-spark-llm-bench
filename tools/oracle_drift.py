"""Fail when the Bash tools on a git ref differ from their oracle copy in tests/oracle/.

    uv run python tools/oracle_drift.py --against origin/main [--repo PATH]

The parity tests read tests/oracle/: a later fix on main to one of these files must be noticed and ported. Exit status
1 names each file that differs (or whose copy is missing), 0 when they match, 2 for an unknown ref. A file the ref no
longer has is not compared (the check holds while the repo-root files exist). Reads only what the repository already
has: it never fetches.
"""

import argparse
import subprocess
import sys
from pathlib import Path

FILES = ("spark-llm.sh", "aider-polyglot.sh", "auth-proxy.py", "speedtest.py", "aider-subset-60.txt")
ORACLE = Path("tests") / "oracle"


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--against", required=True, help="the git ref whose files tests/oracle/ must match")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1], help="the repository")
    args = parser.parse_args(argv)
    ref: str = args.against

    if git(args.repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode != 0:
        print(f"oracle drift: unknown ref '{ref}' (the gate does not fetch: git fetch first)", file=sys.stderr)
        return 2
    drifted = []
    for name in FILES:
        if git(args.repo, "cat-file", "-e", f"{ref}:{name}").returncode != 0:
            print(f"oracle drift: {name} is not in {ref}: not compared")
            continue
        copy = args.repo / ORACLE / name
        if not copy.is_file():
            drifted.append(f"{ORACLE / name} is missing")
            continue
        blob = git(args.repo, "cat-file", "blob", f"{ref}:{name}")
        if blob.returncode != 0 or blob.stdout != copy.read_bytes():
            drifted.append(f"{name} at {ref} differs from {ORACLE / name}")
    if drifted:
        for problem in drifted:
            print(f"oracle drift: {problem}", file=sys.stderr)
        print(
            f"oracle drift: port the change, then copy the files from {ref} into {ORACLE}/ (git show {ref}:<file>) "
            f"and update {ORACLE}/ORACLE_COMMIT",
            file=sys.stderr,
        )
        return 1
    print(f"oracle drift: {ORACLE}/ matches {ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
