"""Fail when a table row or a number of the Bash tool's README is missing from the README and docs/.

    uv run python tools/readme_numbers.py [--repo PATH] [--old FILE]

The old README is README.md at the commit tests/oracle/ORACLE_COMMIT names (the Bash tool's last README, which holds
the owner's measured results), or FILE. The new text is the checkout's README.md and every Markdown file under docs/.

- Every table row of the old README (a line outside fenced code that starts with `|`, but for the `|---|` rows that
  only separate a header) must be a line of the new text, at least as many times as before.
- Every number of the old README, anywhere in it (a run of digits, with `,ddd` groups and a `.d` fraction:
  `1,048,576`, `88.7`, the `27` of `Qwen3.8-27B`), must be a number of the new text at least as many times as before.

A link inside the repository may point elsewhere once its text has moved, so its target (`](#anchor)`,
`](docs/results.md)`) is neither compared nor counted; a link to another site is compared as it is.

Exit status 0 when everything is there, 1 naming each missing row and number with its old line, 2 when the old README
cannot be read. Reads only what the repository already has: it never fetches.
"""

import argparse
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

COMMIT_FILE = Path("tests") / "oracle" / "ORACLE_COMMIT"
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
INTERNAL_TARGET = re.compile(r"\]\((?![a-zA-Z][a-zA-Z0-9+.-]*:)[^)]*\)")
SEPARATOR = re.compile(r"^\|(?:\s*:?-+:?\s*\|)+$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


def plain(line: str) -> str:
    """The line with the target of every link inside the repository taken out."""
    return INTERNAL_TARGET.sub("]()", line.strip())


def rows(text: str) -> Iterator[tuple[int, str]]:
    """Each table row outside fenced code, with its line number, as `plain` gives it (separator rows left out)."""
    fence: str | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        opened = FENCE.match(line)
        if fence is not None:
            if opened and opened.group(1)[0] == fence[0] and len(opened.group(1)) >= len(fence):
                fence = None
            continue
        if opened:
            fence = opened.group(1)
            continue
        row = plain(line)
        if row.startswith("|") and not SEPARATOR.match(row):
            yield number, row


def numbers(text: str) -> Iterator[tuple[int, str]]:
    for number, line in enumerate(text.splitlines(), start=1):
        for found in NUMBER.finditer(plain(line)):
            yield number, found.group(0)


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


def plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1], help="the repository")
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
    new_files = [path for path in [repo / "README.md", *sorted((repo / "docs").rglob("*.md"))] if path.is_file()]
    new_rows: Counter[str] = Counter()
    new_numbers: Counter[str] = Counter()
    for path in new_files:
        text = path.read_text(encoding="utf-8")
        new_rows.update(plain(line) for line in text.splitlines())
        new_numbers.update(found for _, found in numbers(text))

    old_rows = list(rows(old))
    old_numbers: dict[str, list[int]] = defaultdict(list)
    for line, found in numbers(old):
        old_numbers[found].append(line)

    problems: list[str] = []
    wanted_rows = Counter(row for _, row in old_rows)
    for line, row in old_rows:
        if new_rows[row] < wanted_rows[row]:
            original = old.splitlines()[line - 1].strip()
            problems.append(f"the table row at line {line} of the old README is missing: {original}")
            wanted_rows[row] = 0  # said once
    for found, lines in old_numbers.items():
        if new_numbers[found] < len(lines):
            where = ("lines " if len(lines) > 1 else "line ") + ", ".join(str(line) for line in lines)
            problems.append(
                f"{found} appears {plural(len(lines), 'time')} in the old README ({where}) and "
                f"{plural(new_numbers[found], 'time')} in README.md and docs/"
            )
    for text in problems:
        print(f"readme_numbers: {text}", file=sys.stderr)
    if problems:
        print(
            f"readme_numbers: {len(problems)} missing: every table row and number of the README {named} must appear, "
            "unchanged and at least as often, in README.md or docs/",
            file=sys.stderr,
        )
        return 1
    total = sum(len(lines) for lines in old_numbers.values())
    print(
        f"readme_numbers: the README {named}: {len(old_rows)} table rows and {total} numbers ({len(old_numbers)} "
        f"distinct), each found at least as often in README.md and docs/ ({plural(len(new_files), 'file')})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
