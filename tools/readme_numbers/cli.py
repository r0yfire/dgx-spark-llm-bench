"""The guard's command line: `python -I tools/readme_numbers [--repo PATH] [--old FILE]`, with the README at
ORACLE_COMMIT as the old README unless FILE is given (see the package's docstring)."""

import argparse
import re
import subprocess
import sys
from pathlib import Path

from .check import Check
from .markdown import plural, tables
from .pinned import (
    COMPARISONS,
    CORRECTED_PHRASES,
    NEW_RESULTS_CLAIMS,
    NEW_RESULTS_LINES,
    NEW_SUMMARY,
    README,
    RESULTS_FILE,
    SUMMARY,
)

COMMIT_FILE = Path("tests") / "oracle" / "ORACLE_COMMIT"
DESCRIPTION = (
    "Fail when a result, a table row or a number of the Bash tool's README is missing or changed in the README and "
    "docs/."
)


def old_readme(repo: Path) -> tuple[str, str] | None:
    """The README at ORACLE_COMMIT and how to name it, or None, said, when it cannot be read."""
    path = repo / COMMIT_FILE
    commit = path.read_text().strip() if path.is_file() else ""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        print(
            f"readme_numbers: cannot read the README at ORACLE_COMMIT: {COMMIT_FILE} holds {commit!r}", file=sys.stderr
        )
        return None
    found = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "blob", f"{commit}:README.md"], capture_output=True, check=False
    )
    if found.returncode != 0:
        print(
            f"readme_numbers: cannot read the README at ORACLE_COMMIT {commit[:12]} (git: "
            f"{found.stderr.decode(errors='replace').strip()})",
            file=sys.stderr,
        )
        return None
    return found.stdout.decode("utf-8"), f"at ORACLE_COMMIT {commit[:12]}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2], help="the repository")
    parser.add_argument("--old", type=Path, help="the old README (default: README.md at ORACLE_COMMIT)")
    args = parser.parse_args(argv)
    repo: Path = args.repo

    if args.old is not None:
        old, named = args.old.read_text(encoding="utf-8"), f"in {args.old}"
    else:
        read = old_readme(repo)
        if read is None:
            return 2
        old, named = read
    paths = [path for path in [repo / README, *sorted((repo / "docs").rglob("*.md"))] if path.is_file()]
    check = Check(old, {path.relative_to(repo).as_posix(): path.read_text(encoding="utf-8") for path in paths})
    check.run()

    for text in check.problems:
        print(f"readme_numbers: {text}", file=sys.stderr)
    if check.problems:
        print(
            f"readme_numbers: {plural(len(check.problems), 'problem')}: every result, table row and number of the "
            f"README {named} must appear, unchanged and in its own sentence, in README.md or docs/",
            file=sys.stderr,
        )
        return 1
    on_purpose = ", ".join(f"{name} {cell}" for name, cell in sorted(check.changed_on_purpose))
    print(
        f"readme_numbers: the README {named}: its results line for line and in order in README.md and {RESULTS_FILE}, "
        f"with the {plural(len(NEW_RESULTS_LINES), 'line')} of their own the tool names (none with a number), "
        f"{plural(len(NEW_RESULTS_CLAIMS), 'line')} with numbers that a row of the new section holds and "
        f"{plural(len(CORRECTED_PHRASES), 'phrase')} corrected on purpose; its "
        f"{plural(len(check.old_tables), 'results table')} whole in {RESULTS_FILE} above its new section, and the "
        f"README's summary the {plural(len(SUMMARY), 'table')} the tool pins and "
        f"{plural(len(NEW_SUMMARY), 'table')} of the models added since, row by row from that section, and the "
        f"published values of that section's {plural(len(COMPARISONS), 'comparison table')} those of the old rows "
        "they name; "
        f"{plural(sum(len(t) for t in tables(old)), 'table row')}, "
        "each a row of README.md or docs/ cell by cell, and no row elsewhere that names what an old row names but "
        "differs from it"
        + (f" (on purpose: {on_purpose})" if on_purpose else "")
        + f"; {plural(check.number_count, 'number')} in {plural(check.sentence_count, 'sentence')}, each on one line "
        f"with its neighbors ({plural(len(paths), 'file')})"
        + (f"; left out on purpose: {', '.join(check.left_out)}" if check.left_out else "")
    )
    return 0
