"""Fail when a table row or a number of the Bash tool's README is missing or changed in the README and docs/.

    uv run python tools/readme_numbers.py [--repo PATH] [--old FILE]

The old README is README.md at the commit tests/oracle/ORACLE_COMMIT names (the Bash tool's last README, which holds
the owner's measured results), or FILE. The new text is the checkout's README.md and every Markdown file under docs/.

- Rows. Every table row of the old README (a line outside fenced code that starts with `|`, but for the `|---|` rows
  that only separate a header) is a row of the new text, cell by cell, with only white space normalized, at least as
  many times as before.
- Results tables. Every table of the old `## Results` section is in docs/results.md whole: its header and its rows,
  in order, cell by cell. Every table there is one of them, whole, and every table under README.md's `## Results` is a
  selection of one: its header, then some of its rows, in order. So a result there cannot change in any way (a cell,
  its formatting, a cell or column added, a row swapped, replaced or dropped) while a copy of it stays elsewhere.
- Rows, the other way. Every other table row of the new text whose first cell is an old row's, formatting aside
  (`**`, `_`, backticks, links), is one of the old rows with that first cell, cell by cell. CHANGED_ROWS names the rows
  changed on purpose, by file and first cell, with the one cell that may differ and the reason.
- Numbers. Every sentence of the old README (outside its table rows, code included) that holds a number (a run of
  digits, with `,ddd` groups and a `.d` fraction: `1,048,576`, `88.7`, the `27` of `Qwen3.8-27B`) is on one line of
  the new text: each of its numbers, in order, with the word or number on each side of it (at the sentence's own ends,
  any). The target of a link inside the repository (`](#anchor)`, `](docs/results.md)`) is not compared, since a link
  points elsewhere once its text has moved. UNCHANGED_EXCEPT names the old lines left out on purpose, with the reason.
- Results, the other way. Every line that holds a number in README.md's `## Results` section and in docs/results.md
  (where the results are; table rows aside) is a line of the old `## Results` section: the same numbers with the same
  neighbors, in order. So a result there cannot change while a copy of it stays elsewhere, and a line of one's own
  there holds no number.

Exit status 0 when everything is there, 1 naming each problem with its old line (or new file and line), 2 when the old
README cannot be read. Reads only what the repository already has: it never fetches.
"""

import argparse
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

COMMIT_FILE = Path("tests") / "oracle" / "ORACLE_COMMIT"
TOKEN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|[A-Za-z]+")
INTERNAL_TARGET = re.compile(r"\]\((?![a-zA-Z][a-zA-Z0-9+.-]*:)[^)]*\)")
SEPARATOR_CELL = re.compile(r":?-+:?")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
SENTENCE_END = re.compile(r"[.!?;:]\s+(?=[A-Z`\[(*~])")
RESULTS = "## Results"
RESULTS_FILE = "docs/results.md"

# Rows changed on purpose: (file, first cell) -> (the index of the one cell that differs from the old row, and why).
PINNED_DEFAULT = "its default is pinned by digest (review of Task 24, F7); docs/from-the-bash-tool.md keeps the old row"
CHANGED_ROWS = {
    ("README.md", "`VLLM_IMAGE`"): (1, PINNED_DEFAULT),
    ("README.md", "`LLAMA_IMAGE`"): (1, PINNED_DEFAULT),
}
# A first cell's formatting: a link's target, an HTML tag, `*`, backticks, brackets, and `_` but inside a word
MARKUP = re.compile(r"\]\([^)]*\)|<[^>]*>|[*`\[\]]|(?<![A-Za-z0-9])_+|_+(?![A-Za-z0-9])")
# Old lines (outside table rows) whose numbers are left out on purpose: the line, stripped, and why.
UNCHANGED_EXCEPT = {
    "3) CyberTiel 35B-A3B UD-Q4_K_XL                     polystrata": "the menu example's third line was wrong: the "
    "menu numbers every build as `spark-llm list` lists them (the Bash tool's too), so CyberTiel is 5), and the README "
    "shows the menu as it is",
}

type Window = tuple[str | None, str, str | None]  # a number and its neighbors; None: the sentence's end, any


@dataclass(frozen=True)
class Sentence:
    line: int
    text: str
    windows: list[Window]


def outside_fences(text: str) -> Iterator[tuple[int, str]]:
    """Each line outside fenced code blocks, with its number."""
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
        yield number, line


def cells(line: str) -> tuple[str, ...]:
    """A table row's cells, white space normalized."""
    row = line.strip()
    row = row[1:] if row.startswith("|") else row
    row = row[:-1] if row.endswith("|") else row
    return tuple(" ".join(cell.split()) for cell in row.split("|"))


def key(row: tuple[str, ...]) -> str:
    """A row's first cell without its formatting: a bold, code or linked name is still the same row's."""
    return " ".join(MARKUP.sub("", row[0]).split())


def tables(text: str, lines: set[int] | None = None) -> list[list[tuple[int, tuple[str, ...]]]]:
    """Each table outside fenced code (its consecutive rows, the separator left out) that starts in `lines` (all when
    None), as its rows with their line numbers."""
    found: list[list[tuple[int, tuple[str, ...]]]] = []
    last = -1
    for number, row in rows(text, separators=True):
        if number != last + 1:
            found.append([])
        last = number
        if not all(SEPARATOR_CELL.fullmatch(cell) for cell in row):
            found[-1].append((number, row))
    return [table for table in found if table and (lines is None or table[0][0] in lines)]


def selection(table: list[tuple[str, ...]], whole: list[tuple[str, ...]]) -> bool:
    """Whether `table` is `whole`'s header and some of its rows, in order, none twice."""
    if not table or table[0] != whole[0]:
        return False
    rest = iter(whole[1:])
    return all(any(row == other for other in rest) for row in table[1:])


def rows(text: str, *, separators: bool = False) -> Iterator[tuple[int, tuple[str, ...]]]:
    """Each table row outside fenced code, with its line number (separator rows left out, unless `separators`)."""
    for number, line in outside_fences(text):
        if line.lstrip().startswith("|"):
            found = cells(line)
            if separators or not all(SEPARATOR_CELL.fullmatch(cell) for cell in found):
                yield number, found


def sentences(line: str) -> list[tuple[str, list[Window]]]:
    """The sentences of a line that hold numbers, each with its numbers and their neighbors (within the sentence)."""
    text = INTERNAL_TARGET.sub("]()", line)
    tokens = [(found.start(), found.group(0).lower()) for found in TOKEN.finditer(text)]
    ends = [found.start() for found in SENTENCE_END.finditer(text)] + [len(text)]
    which = [next(index for index, end in enumerate(ends) if start <= end) for start, _ in tokens]
    found: dict[int, list[Window]] = defaultdict(list)
    for i, (_, token) in enumerate(tokens):
        if token[0].isdigit():
            before = tokens[i - 1][1] if i > 0 and which[i - 1] == which[i] else None
            after = tokens[i + 1][1] if i + 1 < len(tokens) and which[i + 1] == which[i] else None
            found[which[i]].append((before, token, after))
    starts = [0, *(end + 1 for end in ends[:-1])]
    return [(text[starts[k] : ends[k] + 1].strip(), found[k]) for k in sorted(found)]


def line_windows(line: str) -> list[Window]:
    return [window for _, windows in sentences(line) for window in windows]


def same(old: Window, new: Window) -> bool:
    return old[1] == new[1] and old[0] in (None, new[0]) and old[2] in (None, new[2])


def holds(line: list[Window], sentence: list[Window]) -> bool:
    """Whether `line` holds the sentence's numbers and neighbors, in order."""
    rest = iter(line)
    return all(any(same(window, other) for other in rest) for window in sentence)


def shown(windows: list[Window]) -> str:
    return "; ".join(" ".join(part for part in window if part is not None) for window in windows)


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


def results_lines(text: str) -> set[int]:
    """The line numbers of the `## Results` section (its heading to the next `## ` heading), outside fenced code."""
    inside, found = False, set()
    for number, line in outside_fences(text):
        if line.startswith("## "):
            inside = line.strip() == RESULTS
        if inside:
            found.add(number)
    return found


def shown_row(row: tuple[str, ...]) -> str:
    return "| " + " | ".join(row) + " |"


def differs_only_at(row: tuple[str, ...], old: tuple[str, ...], index: int) -> bool:
    return len(row) == len(old) and all(a == b for i, (a, b) in enumerate(zip(row, old, strict=True)) if i != index)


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
    new_rows: list[tuple[str, int, tuple[str, ...]]] = []
    new_lines: list[tuple[str, int, list[Window]]] = []
    new_results: list[tuple[str, int, str]] = []  # the lines of the results, table rows aside
    new_tables: dict[str, list[list[tuple[int, tuple[str, ...]]]]] = {}  # the results' tables, by file
    for path in new_files:
        text = path.read_text(encoding="utf-8")
        name = path.relative_to(repo).as_posix()
        new_rows += [(name, number, row) for number, row in rows(text)]
        new_lines += [(name, number, line_windows(line)) for number, line in enumerate(text.splitlines(), start=1)]
        lines = text.splitlines()
        places = (
            range(1, len(lines) + 1) if name == RESULTS_FILE else results_lines(text) if name == "README.md" else ()
        )
        new_results += [(name, n, lines[n - 1]) for n in sorted(places) if not lines[n - 1].lstrip().startswith("|")]
        if places:
            new_tables[name] = tables(text, set(places))

    problems: list[str] = []
    old_lines = old.splitlines()
    old_rows = list(rows(old))
    found_rows = Counter(row for _, _, row in new_rows)
    wanted_rows = Counter(row for _, row in old_rows)
    for number, row in old_rows:
        if found_rows[row] < wanted_rows[row]:
            problems.append(
                f"the table row at line {number} of the old README is missing: {old_lines[number - 1].strip()}"
            )
            wanted_rows[row] = 0  # said once
    in_results = results_lines(old)
    old_tables = [[row for _, row in table] for table in tables(old, in_results)]
    whole = [[row for _, row in table] for table in new_tables.get(RESULTS_FILE, [])]
    for table in tables(old, in_results):
        if [row for _, row in table] not in whole:
            problems.append(f"the table at line {table[0][0]} of the old README is not whole in {RESULTS_FILE}")
    for name, found in new_tables.items():
        for table in found:
            written = [row for _, row in table]
            if written in old_tables if name == RESULTS_FILE else any(selection(written, o) for o in old_tables):
                continue
            how = (
                "whole"
                if name == RESULTS_FILE
                else "or a selection of one (its header, then some of its rows, in order)"
            )
            problems.append(
                f"{name}:{table[0][0]}: a table of the results that is no table of the old README's results, {how}"
            )
            problems += [
                f"{name}:{number}: not an old row: {shown_row(row)}" for number, row in table if row not in wanted_rows
            ]

    old_by_key: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for _, row in old_rows:
        old_by_key[key(row)].append(row)
    in_results_tables = {(name, number) for name, found in new_tables.items() for table in found for number, _ in table}
    changed_on_purpose = set()
    for name, number, row in new_rows:
        if (name, number) in in_results_tables or key(row) not in old_by_key or row in old_by_key[key(row)]:
            continue
        allowed = CHANGED_ROWS.get((name, row[0]))
        if allowed and any(differs_only_at(row, old_row, allowed[0]) for old_row in old_by_key[key(row)]):
            changed_on_purpose.add((name, row[0]))
        else:
            problems.append(
                f"{name}:{number}: a row with an old row's first cell ('{key(row)}') is none of them: {shown_row(row)}"
            )

    table_lines = {number for number, _ in old_rows}
    old_results = {
        tuple(line_windows(old_lines[n - 1])) for n in in_results if not old_lines[n - 1].lstrip().startswith("|")
    }
    for name, number, line in new_results:
        windows = line_windows(line)
        if windows and tuple(windows) not in old_results:
            excerpt = line.strip() if len(line.strip()) <= 100 else line.strip()[:97] + "..."
            problems.append(
                f"{name}:{number}: a line of the results that is no line of the old README's results (a number or a "
                f"neighbor changed?): {excerpt!r}"
            )
    count = numbers = 0
    left_out = []
    for number, line in enumerate(old_lines, start=1):
        if number in table_lines or line.lstrip().startswith("|"):
            continue
        found_sentences = sentences(line)
        if not found_sentences:
            continue
        if line.strip() in UNCHANGED_EXCEPT:
            left_out.append(f"line {number} ({UNCHANGED_EXCEPT[line.strip()]})")
            continue
        for text, windows in found_sentences:
            count += 1
            numbers += len(windows)
            if not any(holds(held, windows) for _, _, held in new_lines):
                excerpt = text if len(text) <= 100 else text[:97] + "..."
                problems.append(
                    f"line {number} of the old README, {excerpt!r}: its numbers are on no line of README.md or docs/ "
                    f"with the same neighbors ({shown(windows)})"
                )
    for text in problems:
        print(f"readme_numbers: {text}", file=sys.stderr)
    if problems:
        print(
            f"readme_numbers: {plural(len(problems), 'problem')}: every table row and number of the README {named} "
            "must appear, unchanged and in its own sentence, in README.md or docs/",
            file=sys.stderr,
        )
        return 1
    print(
        f"readme_numbers: the README {named}: {plural(len(old_rows), 'table row')}, each a row of README.md or docs/ "
        f"cell by cell; its {plural(len(old_tables), 'results table')} whole in {RESULTS_FILE}, and the README's a "
        f"selection of them; no other row with an old row's first cell changed"
        + (
            f" (on purpose: {', '.join(f'{f} {c}' for f, c in sorted(changed_on_purpose))})"
            if changed_on_purpose
            else ""
        )
        + f"; {plural(numbers, 'number')} in {plural(count, 'sentence')}, each on one line with its neighbors; every "
        f"line with a number in the results an old one ({plural(len(new_files), 'file')})"
        + (f"; left out on purpose: {', '.join(left_out)}" if left_out else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
