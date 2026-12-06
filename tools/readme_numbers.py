"""Fail when a result, a table row or a number of the Bash tool's README is missing or changed in the README and docs/.

    uv run python tools/readme_numbers.py [--repo PATH] [--old FILE]

The old README is README.md at the commit tests/oracle/ORACLE_COMMIT names (the Bash tool's last README, which holds
the owner's measured results), or FILE. The new text is the checkout's README.md and every Markdown file under docs/.

The results (the old README's `## Results` section) are in two places of the new text: docs/results.md, and README.md
from its `Results` heading on, through every heading the old section has (at any level) and the README's own
`Summary`, to the first other heading. In those places:

- Lines. Every line there, fenced code included, is a line of the old section: its words exactly, with only white
  space, a heading's level and the target of a link inside the repository (`](#anchor)`, `](docs/results.md)`)
  normalized. Table rows outside fenced code are left to the next check. NEW_RESULTS_LINES names the few lines of the
  new text's own there, by file and exact text, with the reason; none holds a number. And every line of the old section
  is in one of the two places. So no result changes its wording, its numbers or its place.
- Tables. Every table of the old section is in docs/results.md whole (its header and its rows, in order, cell by cell
  after white space normalization; the `|---|` row aside), and every table there is one of them. Every table in the
  README's results is a selection of one (its header, then some of its rows, in order, none twice), and so is every
  table elsewhere in the new text whose header is one of theirs, formatting aside.

Elsewhere:

- Rows. Every table row of the old README (outside fenced code, but for the separator rows) is a row of the new text,
  cell by cell after white space normalization, at least as many times as before.
- Copies of old tables. A new table whose header is an old table's, formatting aside (`**`, `_`, backticks, links,
  trailing empty cells), is a copy of it: each of its rows whose first cell is one of that table's (formatting aside)
  is one of that table's rows with that first cell, cell by cell. So a bold or code-marked first cell, or a hidden
  trailing cell, cannot hide a changed value, while a new table of its own is not held to the old rows. CHANGED_ROWS
  names the rows changed on purpose, by file and first cell, with the one cell that may differ and the reason.
- Numbers. Every sentence of the old README (outside its table rows, code included) that holds a number (a run of
  digits, with `,ddd` groups and a `.d` fraction: `1,048,576`, `88.7`, the `27` of `Qwen3.8-27B`) is on one line of
  the new text: each of its numbers, in order, with the word or number on each side of it (at the sentence's own ends,
  any), link targets inside the repository aside. UNCHANGED_EXCEPT names the old lines left out on purpose, with the
  reason.

Exit status 0 when everything is there, 1 naming each problem with its old line (or new file and line), 2 when the old
README cannot be read. Reads only what the repository already has: it never fetches.
"""

import argparse
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

COMMIT_FILE = Path("tests") / "oracle" / "ORACLE_COMMIT"
TOKEN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|[A-Za-z]+")
INTERNAL_TARGET = re.compile(r"\]\((?![a-zA-Z][a-zA-Z0-9+.-]*:)[^)]*\)")
SEPARATOR_CELL = re.compile(r":?-+:?")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
SENTENCE_END = re.compile(r"[.!?;:]\s+(?=[A-Z`\[(*~])")
README = "README.md"
RESULTS_FILE = "docs/results.md"
RESULTS = "Results"  # the old section's heading text, and the README's

# The lines of the new text's own in the results, by file and exact text (stripped), and why each is there. None holds
# a number, and none rewords an old line.
NEW_RESULTS_LINES = {
    (README, "### Summary"): "the heading of the summary the README gives of docs/results.md",
    (
        README,
        "Measured on one DGX Spark with the Bash tool, which ran the same measuring code. [docs/results.md]"
        "(docs/results.md) has every table, when and how each was measured, and what the numbers show.",
    ): "the summary's lead: where the whole results are",
    (README, "The build with the fastest decode for each model, and the recommended one:"): "the summary's first "
    "table's caption",
    (README, "Quality, on the Cybench and Aider Polyglot subsets:"): "the summary's second table's caption",
    (RESULTS_FILE, "# Results"): "the page's title",
    (
        RESULTS_FILE,
        "Measured on one DGX Spark with the Bash tool this package replaces ([Moving from the Bash tool]"
        '(from-the-bash-tool.md)). On this page, "the script" is that tool, and `--speed`, `--cybench-run` and the '
        "other flags are its options (each maps to a `spark-llm` command: see the [README](../README.md#commands)). "
        "The package runs the same measuring code (`speedtest.py`, the Cybench subset and its patches, the Aider "
        "subset and its settings), so new runs compare with these. The recommendation drawn from them is in the "
        "[README](../README.md#recommendation-for-ctf-and-coding-agents).",
    ): "the page's note: who measured, and what the old text's script and flags are",
    (RESULTS_FILE, "- [Single prompts](#single-prompts)"): "the page's contents",
    (RESULTS_FILE, "- [Agent loop](#agent-loop)"): "the page's contents",
    (
        RESULTS_FILE,
        "- [Quality: Cybench and Aider Polyglot](#quality-cybench-and-aider-polyglot)",
    ): "the page's contents",
}
# Rows changed on purpose: (file, first cell) -> (the index of the one cell that differs from the old row, and why).
PINNED_DEFAULT = "its default is pinned by digest (review of Task 24, F7); docs/from-the-bash-tool.md keeps the old row"
CHANGED_ROWS = {
    (README, "`VLLM_IMAGE`"): (1, PINNED_DEFAULT),
    (README, "`LLAMA_IMAGE`"): (1, PINNED_DEFAULT),
}
# Old lines (outside table rows) whose numbers are left out on purpose: the line, stripped, and why.
UNCHANGED_EXCEPT = {
    "3) CyberTiel 35B-A3B UD-Q4_K_XL                     polystrata": "the menu example's third line was wrong: the "
    "menu numbers every build as `spark-llm list` lists them (the Bash tool's too), so CyberTiel is 5), and the README "
    "shows the menu as it is",
}
# A cell's formatting: a link's target, an HTML tag, `*`, backticks, brackets, and `_` but inside a word
MARKUP = re.compile(r"\]\([^)]*\)|<[^>]*>|[*`\[\]]|(?<![A-Za-z0-9])_+|_+(?![A-Za-z0-9])")

type Row = tuple[str, ...]
type Table = list[tuple[int, Row]]  # its rows with their line numbers, the separator left out
type Window = tuple[str | None, str, str | None]  # a number and its neighbors; None: the sentence's end, any


def lines_with_fences(text: str) -> Iterator[tuple[int, str, bool]]:
    """Each line with its number, and whether it is fenced code (a fence's own lines included)."""
    fence: str | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        opened = FENCE.match(line)
        if fence is not None:
            if opened and opened.group(1)[0] == fence[0] and len(opened.group(1)) >= len(fence):
                fence = None
            yield number, line, True
        elif opened:
            fence = opened.group(1)
            yield number, line, True
        else:
            yield number, line, False


def is_row(line: str) -> bool:
    return line.lstrip().startswith("|")


def cells(line: str) -> Row:
    """A table row's cells, white space normalized."""
    row = line.strip()
    row = row[1:] if row.startswith("|") else row
    row = row[:-1] if row.endswith("|") else row
    return tuple(" ".join(cell.split()) for cell in row.split("|"))


def plain(cell: str) -> str:
    """A cell without its formatting: a bold, code or linked name is still the same name."""
    return " ".join(MARKUP.sub("", cell).split())


def plain_row(row: Row) -> Row:
    """A row's cells without their formatting, trailing empty cells dropped (GitHub hides them)."""
    found = [plain(cell) for cell in row]
    while found and not found[-1]:
        found.pop()
    return tuple(found)


def tables(text: str) -> list[Table]:
    """Each table outside fenced code: its consecutive rows, the separator row left out."""
    found: list[Table] = []
    last = -1
    for number, line, fenced in lines_with_fences(text):
        if fenced or not is_row(line):
            continue
        if number != last + 1:
            found.append([])
        last = number
        row = cells(line)
        if not all(SEPARATOR_CELL.fullmatch(cell) for cell in row):
            found[-1].append((number, row))
    return [table for table in found if table]


def selection(table: list[Row], whole: list[Row]) -> bool:
    """Whether `table` is `whole`'s header and some of its rows, in order, none twice."""
    if not table or table[0] != whole[0]:
        return False
    rest = iter(whole[1:])
    return all(any(row == other for other in rest) for row in table[1:])


def heading(line: str) -> str | None:
    found = HEADING.match(line)
    return found.group(1).strip() if found else None


def normal(line: str) -> str:
    """A line as the results compare it: white space, a heading's level and link targets inside the repo aside."""
    text = " ".join(INTERNAL_TARGET.sub("]()", line).split())
    title = heading(text)
    return f"# {title}" if title is not None else text


def section(text: str, titles: set[str]) -> set[int]:
    """The line numbers of the results in `text`: from its `Results` heading (outside fenced code), through the
    headings named in `titles`, at any level, to the first other heading. Empty when it has no `Results` heading."""
    inside, found = False, set()
    for number, line, fenced in lines_with_fences(text):
        title = None if fenced else heading(line)
        if title is not None:
            inside = title == RESULTS or (inside and title in titles)
        if inside:
            found.add(number)
    return found


def old_section(text: str) -> set[int]:
    """The line numbers of the old README's results: its `Results` heading to the next heading of that level or
    higher (the old README is fixed text, so its levels are read as written)."""
    level, found = 0, set()
    for number, line, fenced in lines_with_fences(text):
        title = None if fenced else heading(line)
        if title is not None:
            depth = len(line.lstrip()) - len(line.lstrip().lstrip("#"))
            if title == RESULTS:
                level = depth
            elif level and depth <= level:
                level = 0
        if level:
            found.add(number)
    return found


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


def shown_row(row: Row) -> str:
    return "| " + " | ".join(row) + " |"


def excerpt(text: str) -> str:
    text = text.strip()
    return text if len(text) <= 100 else text[:97] + "..."


def differs_only_at(row: Row, old: Row, index: int) -> bool:
    return len(row) == len(old) and all(a == b for i, (a, b) in enumerate(zip(row, old, strict=True)) if i != index)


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


class Check:
    """The old README against the new text: `problems` once run."""

    def __init__(self, old: str, new: dict[str, str]) -> None:
        self.old = old
        self.old_lines = old.splitlines()
        self.new = new
        self.problems: list[str] = []
        self.changed_on_purpose: set[tuple[str, str]] = set()
        self.left_out: list[str] = []
        self.sentence_count = self.number_count = 0
        old_results = old_section(old)
        self.old_titles = {title for n in old_results if (title := heading(self.old_lines[n - 1])) is not None}
        own_titles = {title for (name, text), _ in NEW_RESULTS_LINES.items() if (title := heading(text)) is not None}
        self.old_section = old_results
        self.old_tables = [table for table in tables(old) if table[0][0] in old_results]
        self.places: dict[str, set[int]] = {}  # the line numbers of the results, by file
        if README in new:
            self.places[README] = section(new[README], self.old_titles | own_titles)
            if old_results and not self.places[README]:
                self.problems.append(f"{README} has no {RESULTS} heading: the results' summary starts there")
        if RESULTS_FILE in new:
            self.places[RESULTS_FILE] = set(range(1, len(new[RESULTS_FILE].splitlines()) + 1))

    def run(self) -> None:
        for number, text in NEW_RESULTS_LINES:
            if any(char.isdigit() for char in text):
                self.problems.append(f"NEW_RESULTS_LINES holds a number ({number}: {excerpt(text)!r}): it may not")
        self.results_lines()
        self.results_tables()
        self.rows()
        self.copies()
        self.numbers()

    def results_lines(self) -> None:
        """Every line of the results is an old results line or one of NEW_RESULTS_LINES; every old one is there."""
        wanted = {normal(self.old_lines[n - 1]) for n in self.old_section if self.old_lines[n - 1].strip()}
        found: set[str] = set()
        for name, numbers in self.places.items():
            for number, line, fenced in lines_with_fences(self.new[name]):
                if number not in numbers or not line.strip() or (is_row(line) and not fenced):
                    continue
                found.add(normal(line))
                if normal(line) not in wanted and (name, line.strip()) not in NEW_RESULTS_LINES:
                    self.problems.append(
                        f"{name}:{number}: a line of the results that is no line of the old README's results: "
                        f"{excerpt(line)!r}"
                    )
        for number in sorted(self.old_section):
            line = self.old_lines[number - 1]
            if line.strip() and not is_row(line) and normal(line) not in found:
                self.problems.append(
                    f"line {number} of the old README's results is in neither {README}'s results nor {RESULTS_FILE}: "
                    f"{excerpt(line)!r}"
                )

    def results_tables(self) -> None:
        """The old results tables whole in docs/results.md; the README's a selection of one; and any other table
        with one of their headers too."""
        old_tables = [[row for _, row in table] for table in self.old_tables]
        old_rows = {row for table in old_tables for row in table}
        whole = [[row for _, row in table] for table in tables(self.new.get(RESULTS_FILE, ""))]
        for table, rows_ in zip(self.old_tables, old_tables, strict=True):
            if rows_ not in whole:
                self.problems.append(
                    f"the table at line {table[0][0]} of the old README is not whole in {RESULTS_FILE}"
                )
        headers = {plain_row(table[0]): table for table in old_tables}
        for name, text in self.new.items():
            for table in tables(text):
                written = [row for _, row in table]
                if name == RESULTS_FILE:
                    if written in old_tables:
                        continue
                    how = "whole"
                elif table[0][0] in self.places.get(name, set()):
                    if any(selection(written, other) for other in old_tables):
                        continue
                    how = "or a selection of one (its header, then some of its rows, in order)"
                elif plain_row(written[0]) in headers:
                    if selection(written, headers[plain_row(written[0])]):
                        continue
                    how = "although its header is one of theirs (a selection of it: its header, then some of its rows)"
                else:
                    continue
                self.problems.append(
                    f"{name}:{table[0][0]}: a table of the results that is no table of the old README's results, {how}"
                )
                self.problems += [
                    f"{name}:{number}: not an old results row: {shown_row(row)}"
                    for number, row in table
                    if row not in old_rows
                ]

    def rows(self) -> None:
        """Every old table row is a new one, at least as often."""
        found = Counter(row for text in self.new.values() for table in tables(text) for _, row in table)
        wanted = Counter(row for table in tables(self.old) for _, row in table)
        said: set[Row] = set()
        for table in tables(self.old):
            for number, row in table:
                if found[row] < wanted[row] and row not in said:
                    said.add(row)
                    self.problems.append(
                        f"the table row at line {number} of the old README is missing: "
                        f"{self.old_lines[number - 1].strip()}"
                    )

    def copies(self) -> None:
        """A new table whose header is an old table's (formatting aside) keeps that table's rows, cell by cell."""
        old_by_header = {plain_row(table[0][1]): [row for _, row in table] for table in tables(self.old)}
        for name, text in self.new.items():
            for table in tables(text):
                if table[0][0] in self.places.get(name, set()) or name == RESULTS_FILE:
                    continue  # the results' own rules
                old_rows = old_by_header.get(plain_row(table[0][1]))
                if old_rows is None:
                    continue  # a table of the new text's own
                by_key: dict[str, list[Row]] = defaultdict(list)
                for row in old_rows:
                    by_key[plain(row[0])].append(row)
                for number, row in table:
                    candidates = by_key.get(plain(row[0]), [])
                    if not candidates or row in candidates:
                        continue
                    allowed = CHANGED_ROWS.get((name, row[0]))
                    if allowed and any(differs_only_at(row, old_row, allowed[0]) for old_row in candidates):
                        self.changed_on_purpose.add((name, row[0]))
                        continue
                    self.problems.append(
                        f"{name}:{number}: a row with an old row's first cell ('{plain(row[0])}') is none of them: "
                        f"{shown_row(row)}"
                    )

    def numbers(self) -> None:
        """Every old sentence with a number is on one new line with each number's neighbors, in order."""
        new_lines = [line_windows(line) for text in self.new.values() for line in text.splitlines()]
        table_lines = {number for table in tables(self.old) for number, _ in table}
        for number, line in enumerate(self.old_lines, start=1):
            if number in table_lines or is_row(line):
                continue
            found_sentences = sentences(line)
            if not found_sentences:
                continue
            if line.strip() in UNCHANGED_EXCEPT:
                self.left_out.append(f"line {number} ({UNCHANGED_EXCEPT[line.strip()]})")
                continue
            for text, windows in found_sentences:
                self.sentence_count += 1
                self.number_count += len(windows)
                if not any(holds(held, windows) for held in new_lines):
                    self.problems.append(
                        f"line {number} of the old README, {excerpt(text)!r}: its numbers are on no line of README.md "
                        f"or docs/ with the same neighbors ({shown(windows)})"
                    )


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
        f"readme_numbers: the README {named}: its results line for line in README.md and {RESULTS_FILE} (and up to "
        f"{plural(len(NEW_RESULTS_LINES), 'line')} of their own, none with a number), their "
        f"{plural(len(check.old_tables), 'table')} whole in {RESULTS_FILE} and a selection in README.md; "
        f"{plural(sum(len(t) for t in tables(old)), 'table row')}, each a row of README.md or docs/ cell by cell, "
        "and no copy of an old table with a changed row"
        + (f" (on purpose: {on_purpose})" if on_purpose else "")
        + f"; {plural(check.number_count, 'number')} in {plural(check.sentence_count, 'sentence')}, each on one line "
        f"with its neighbors ({plural(len(paths), 'file')})"
        + (f"; left out on purpose: {', '.join(check.left_out)}" if check.left_out else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
