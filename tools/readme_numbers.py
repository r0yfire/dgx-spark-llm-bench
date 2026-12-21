"""Fail when a result, a table row or a number of the Bash tool's README is missing or changed in the README and docs/.

    uv run python tools/readme_numbers.py [--repo PATH] [--old FILE]

The old README is README.md at the commit tests/oracle/ORACLE_COMMIT names (the Bash tool's last README, which holds
the owner's measured results), or FILE. The new text is the checkout's README.md and every Markdown file under docs/.

A table is read as GitHub reads one: a header row, a `|---|` row with as many cells, then rows (their outer pipes
optional) to a blank line, a heading or fenced code. Inside a blockquote or an alert (`> [!NOTE]`), at any depth, it
is read the same: it ends where the depth changes, and its `|---|` row is at its header's depth. Lines that start with
`|` outside a table are read as rows too (GitHub shows them as text). Cells are compared after white space
normalization; a `|---|` row holds nothing.

The results (the old README's `## Results` section) are in two places of the new text: docs/results.md, and README.md
from its `Results` heading on, through every heading the old section has (at any level) and the README's own
`Summary`, to the first other heading. In those places:

- Lines. Every line there, fenced code included, is a line of the old section: its words exactly, with only white
  space, a heading's level and the target of a link inside the repository (`](#anchor)`, `](docs/results.md)`)
  normalized. Table rows outside fenced code are left to the next check. NEW_RESULTS_LINES names the lines of the new
  text's own there, by file and exact text, with the reason: none holds a number, and each is in its place. Every line
  of the old section is in one of the two places, and in each place the old lines come in the old order (in
  docs/results.md each table too, by its header; the README's summary tables go where their captions are). So no
  result changes its wording, its numbers or its place.
- Tables. Every table of the old section is in docs/results.md whole (its header and its rows, in order), and every
  table there is one of them, but for one table of builds added since, which no run has measured yet
  (UNMEASURED_HEADER). That table comes after the last old table, directly under UNMEASURED_HEADING and
  UNMEASURED_CAPTION, and its rows are exactly UNMEASURED_ROWS', in order: each pins a build's and an engine's cells,
  with its reason, and every other cell is NOT_MEASURED. No pinned build starts with an old results row's first cell,
  as GitHub shows it, and no pinned engine cell holds a number. The README's results hold only its summary's tables:
  under each caption SUMMARY names
  (a line of NEW_RESULTS_LINES), the lines of the old README it names, in order (an old table's header, then the rows
  chosen). So the summary cannot drop, swap or add a row under a caption that says what its rows are.

Elsewhere (the rest of README.md and docs/):

- Rows. Every table row of the old README is a row of the new text, cell by cell, at least as many times as before.
- Rows like old ones. A row that names what an old row names is that row. A first cell is read as GitHub shows it
  (backslash escapes and HTML entities decoded, invisible characters dropped, any space a space) and without its
  formatting (`**`, `_`, backticks, links, HTML tags). A row whose first cell is that of a row of the old results (a
  build, a task) is one of
  their rows with it, cell by cell, and in a table it sits under that row's table's header (formatting aside). Any
  other row whose first cell and width are an old row's is one of the old rows with them: its width as GitHub shows
  it, formatting aside, its cells past the header's (which GitHub hides) and its trailing empty ones dropped. Under an
  old table's header, a row with one of that table's first cells is one of its rows. CHANGED_ROWS names the rows
  changed on purpose, by file and first cell, with the one cell that may differ and the reason.
- Numbers. Every sentence of the old README (outside its table rows, code included) that holds a number (a run of
  digits, with `,ddd` groups and a `.d` fraction: `1,048,576`, `88.7`, the `27` of `Qwen3.8-27B`) is on one line of
  the new text: each of its numbers, in order, with the word or number on each side of it (at the sentence's own ends,
  any), link targets inside the repository aside. UNCHANGED_EXCEPT names the old lines left out on purpose, with the
  reason.

Exit status 0 when everything is there, 1 naming each problem with its old line (or new file and line), 2 when the old
README cannot be read. Reads only what the repository already has: it never fetches.
"""

import argparse
import html
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

COMMIT_FILE = Path("tests") / "oracle" / "ORACLE_COMMIT"
TOKEN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|[A-Za-z]+")
INTERNAL_TARGET = re.compile(r"\]\((?![a-zA-Z][a-zA-Z0-9+.-]*:)[^)]*\)")
SEPARATOR_CELL = re.compile(r":?-+:?")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
QUOTE_MARK = re.compile(r" {0,3}> ?")
# What GitHub shows as one character: a backslash before ASCII punctuation, or an HTML entity (`&nbsp;`, `&#32;`)
SHOWN_AS = re.compile(r"\\([!-/:-@\[-`{-~])|&(?:#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")
SENTENCE_END = re.compile(r"[.!?;:]\s+(?=[A-Z`\[(*~])")
README = "README.md"
RESULTS_FILE = "docs/results.md"
RESULTS = "Results"  # the old section's heading text, and the README's

# The captions of the README's summary tables (lines of NEW_RESULTS_LINES; SUMMARY pins the rows under each).
FASTEST = "The build with the fastest decode for each model, and the recommended one:"
QUALITY = "Quality, on the Cybench and Aider Polyglot subsets:"
# The heading and caption the table of builds not yet measured sits directly under (lines of NEW_RESULTS_LINES).
UNMEASURED_HEADING = "## Not yet measured"
UNMEASURED_CAPTION = (
    "Builds added after these measurements, which no run here has measured yet, each named apart from the rows above:"
)
# The lines of the new text's own in the results, by file and exact text (stripped), and why each is there. None holds
# a number, none rewords an old line, and each must be in its place.
NEW_RESULTS_LINES = {
    (README, "### Summary"): "the heading of the summary the README gives of docs/results.md",
    (
        README,
        "Measured on one DGX Spark with the Bash tool, which ran the same measuring code. [docs/results.md]"
        "(docs/results.md) has every table, when and how each was measured, and what the numbers show.",
    ): "the summary's lead: where the whole results are",
    (README, FASTEST): "the summary's first table's caption",
    (README, QUALITY): "the summary's second table's caption",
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
    (RESULTS_FILE, "- [Not yet measured](#not-yet-measured)"): "the page's contents",
    (RESULTS_FILE, UNMEASURED_HEADING): "the heading of the builds added since, which no run has measured yet",
    (RESULTS_FILE, UNMEASURED_CAPTION): "the caption of the table of builds not yet measured (UNMEASURED_ROWS)",
}
# The README's summary: under each caption, the table it gives, as the lines of the old README it copies, in order
# (the old table's header, then the rows chosen). The old results never change, so neither does the choice: a caption
# says what its rows are, and these are the rows it is true of.
SUMMARY = {
    FASTEST: (57, 61, 63, 65, 67, 73, 76, 77, 78, 79),  # each model's fastest decode, and hibrid48 (76), recommended
    QUALITY: (121, 123, 124, 125, 126, 127, 128),  # every row of the quality table
}
# The table of builds added after the old README (Task 32, ruling R32-3), which docs/results.md lists as not yet
# measured: its header, cell by cell, and what each cell after a row's model and engine says. Its heading, caption and
# contents line are NEW_RESULTS_LINES.
UNMEASURED_HEADER = ("Model, build", "Engine", "Single prompts", "Agent loop", "Cybench", "Aider Polyglot")
NOT_MEASURED = "not yet measured"
# Its rows, in order, each a build's and an engine's cells exactly as written, and why it is there (review of Task 32,
# I2: a row of free text could dress a number as a build's name). A build measured later leaves this table.
QWEN4 = "Task 32: added after the old README, not yet installed or measured on the Spark (Task 33)"
DEEPSEEK_1214 = "Task 32 (R32-8): added after the old README, not yet installed or measured on the Spark (Task 33)"
UNMEASURED_ROWS = (
    ("Qwen4-35B-A3B (stock) UD-Q4_K_XL", "llama.cpp, MTP", QWEN4),
    ("Qwen4-35B-A3B (stock) UD-Q8_K_XL", "llama.cpp, MTP", QWEN4),
    ("Qwen4-35B-A3B (stock) NVFP4", "vLLM (AEON), MTP", QWEN4),
    ("Qwen4-35B-A3B (stock) IQ3_XXS (GSQ-RCO)", "PolyStrata (strata-poly), MTP", QWEN4),
    ("Qwen4-35B-A3B abliterated Mix-33G", "llama.cpp, MTP", QWEN4),
    ("Qwen4-35B-A3B abliterated Mix-31G", "llama.cpp, MTP", QWEN4),
    ("DeepSeek-V4.1-Flash-1214 IQ2_XXS (GSQ-RCO)", "Strata (its DeepSeek engine), DSpark", DEEPSEEK_1214),
)
# Rows changed on purpose: (file, first cell) -> (the index of the one cell that differs from the old row, and why).
PINNED_DEFAULT = "its default is pinned by digest (review of Task 24, F7); docs/from-the-bash-tool.md keeps the old row"
BUMPED = (
    "Task 31 moved the engine past the Bash tool's pin (tests/parity/differences.toml, bumped-engines); the cell names "
    "both, and docs/from-the-bash-tool.md keeps the old row"
)
CHANGED_ROWS = {
    (README, "`VLLM_IMAGE`"): (1, PINNED_DEFAULT),
    (README, "`LLAMA_IMAGE`"): (1, PINNED_DEFAULT),
    (README, "[PolyStrata](https://github.com/simplexai-labs/PolyStrata)"): (2, BUMPED),
    (README, "`PS_REPO` / `PS_REF`"): (1, BUMPED),
    (README, "`TF_VERSION` / `TF_SHA256`"): (1, BUMPED),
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


def is_separator(row: Row) -> bool:
    return all(SEPARATOR_CELL.fullmatch(cell) for cell in row)


def plain(cell: str) -> str:
    """A cell as GitHub shows it, without its formatting: backslash escapes and HTML entities decoded, invisible
    characters (zero-width ones, the soft hyphen) dropped, any space a space; a bold, code or linked name is still the
    same name."""
    text = SHOWN_AS.sub(lambda found: found.group(1) or html.unescape(found.group(0)), cell)
    text = "".join(char for char in text if unicodedata.category(char) != "Cf")
    return " ".join(MARKUP.sub("", text).split())


def unquoted(line: str) -> tuple[int, str]:
    """A line's blockquote depth (each `>` after up to three spaces) and its text inside the quotes."""
    depth = 0
    while (mark := QUOTE_MARK.match(line)) is not None:
        depth, line = depth + 1, line[mark.end() :]
    return depth, line


def plain_row(row: Row) -> Row:
    """A row's cells without their formatting, trailing empty cells dropped (GitHub hides them)."""
    found = [plain(cell) for cell in row]
    while found and not found[-1]:
        found.pop()
    return tuple(found)


def blocks(text: str) -> list[tuple[Table, bool]]:
    """Each table outside fenced code, and whether GitHub shows it as one (its first row the header): a line with a `|`
    followed by a `|---|` row of as many cells, then its rows, with or without outer pipes, to a blank line, fenced
    code or a heading. Inside blockquotes, at any depth, the same: a table ends where the depth changes, and its
    `|---|` row is at its header's depth. Lines that start with `|` outside a table are a block of their own (shown as
    text), each run of them at one depth one. A `|---|` row is left out."""
    found: list[tuple[Table, bool]] = []
    lines = [
        (number, *((0, line) if fenced else unquoted(line)), fenced) for number, line, fenced in lines_with_fences(text)
    ]
    table_depth: int | None = None  # the depth of the table being read, if one is
    last, last_depth = -1, 0
    for index, (number, depth, line, fenced) in enumerate(lines):
        ends = fenced or not line.strip() or HEADING.match(line) is not None
        if table_depth is not None and not ends and depth == table_depth:
            if not is_separator(cells(line)):
                found[-1][0].append((number, cells(line)))
            continue
        table_depth = None
        if ends or "|" not in line:
            continue
        following = lines[index + 1] if index + 1 < len(lines) else None
        if following is not None and not following[3] and following[1] == depth and "|" in following[2]:
            delimiter = cells(following[2])
            if is_separator(delimiter) and len(delimiter) == len(cells(line)):
                found.append(([(number, cells(line))], True))
                table_depth = depth
                continue
        if is_row(line):
            if number != last + 1 or depth != last_depth or found[-1][1]:
                found.append(([], False))
            last, last_depth = number, depth
            if not is_separator(cells(line)):
                found[-1][0].append((number, cells(line)))
    return [(table, header) for table, header in found if table]


def tables(text: str) -> list[Table]:
    return [table for table, _ in blocks(text)]


def shown_key(row: Row, width: int | None) -> tuple[str, int]:
    """A row as GitHub shows it, for matching an old one: its first cell without formatting, and how many cells it
    shows (none past its table's header's `width`, and no trailing empty ones)."""
    return plain(row[0]), len(plain_row(row[:width]))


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


def neighbor(lines: list[str], number: int, step: int) -> int | None:
    """The number of the first non-blank line before (`step` -1) or after (+1) line `number`, if any."""
    number += step
    while 1 <= number <= len(lines):
        if lines[number - 1].strip():
            return number
        number += step
    return None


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
    """The old README against the new text: `problems` once run. `own` and `summary` are NEW_RESULTS_LINES and SUMMARY
    (a test gives its own, for an old README of its own)."""

    def __init__(
        self,
        old: str,
        new: dict[str, str],
        *,
        own: Mapping[tuple[str, str], str] = NEW_RESULTS_LINES,
        summary: Mapping[str, tuple[int, ...]] = SUMMARY,
        unmeasured: Sequence[tuple[str, str, str]] = UNMEASURED_ROWS,
    ) -> None:
        self.old = old
        self.old_lines = old.splitlines()
        self.new = new
        self.own = own
        self.summary = summary
        self.unmeasured = unmeasured
        self.problems: list[str] = []
        self.changed_on_purpose: set[tuple[str, str]] = set()
        self.left_out: list[str] = []
        self.sentence_count = self.number_count = 0
        old_results = old_section(old)
        self.old_titles = {title for n in old_results if (title := heading(self.old_lines[n - 1])) is not None}
        own_titles = {title for (_, text) in own if (title := heading(text)) is not None}
        self.old_section = old_results
        self.old_blocks = blocks(old)
        self.old_tables = [table for table, _ in self.old_blocks if table[0][0] in old_results]
        self.places: dict[str, set[int]] = {}  # the line numbers of the results, by file
        if README in new:
            self.places[README] = section(new[README], self.old_titles | own_titles)
            if old_results and not self.places[README]:
                self.problems.append(f"{README} has no {RESULTS} heading: the results' summary starts there")
        if RESULTS_FILE in new:
            self.places[RESULTS_FILE] = set(range(1, len(new[RESULTS_FILE].splitlines()) + 1))

    def problem(self, text: str) -> None:
        self.problems.append(text)

    def run(self) -> None:
        for name, text in self.own:
            if any(char.isdigit() for char in text):
                self.problem(f"NEW_RESULTS_LINES holds a number ({name}: {excerpt(text)!r}): it may not")
        self.results_lines()
        self.results_order()
        self.results_tables()
        self.summary_tables()
        self.rows()
        self.copies()
        self.numbers()

    def in_place(self, name: str) -> Iterator[tuple[int, str, bool]]:
        """The non-blank lines of `name`'s results."""
        for number, line, fenced in lines_with_fences(self.new.get(name, "")):
            if number in self.places.get(name, set()) and line.strip():
                yield number, line, fenced

    def results_lines(self) -> None:
        """Every line of the results is an old results line or one of NEW_RESULTS_LINES; every old one is there, and
        so is each of NEW_RESULTS_LINES."""
        wanted = {normal(self.old_lines[n - 1]) for n in self.old_section if self.old_lines[n - 1].strip()}
        found: set[str] = set()
        for name in self.places:
            for number, line, fenced in self.in_place(name):
                if is_row(line) and not fenced:
                    continue
                found.add(normal(line))
                if normal(line) not in wanted and (name, line.strip()) not in self.own:
                    self.problem(
                        f"{name}:{number}: a line of the results that is no line of the old README's results: "
                        f"{excerpt(line)!r}"
                    )
        for number in sorted(self.old_section):
            line = self.old_lines[number - 1]
            if line.strip() and not is_row(line) and normal(line) not in found:
                self.problem(
                    f"line {number} of the old README's results is in neither {README}'s results nor {RESULTS_FILE}: "
                    f"{excerpt(line)!r}"
                )
        if not self.old_section:
            return
        for name, text in self.own:
            if not any(line.strip() == text and not fenced for _, line, fenced in self.in_place(name)):
                self.problem(f"{name}: a line of its own the results need is not in its results: {excerpt(text)!r}")

    def results_order(self) -> None:
        """In each place, the old lines (table rows aside; in docs/results.md, each table by its header) come in the
        old order: each maps to the first old line after the last one's."""
        where: dict[str, list[int]] = defaultdict(list)
        for number in sorted(self.old_section):
            line = self.old_lines[number - 1]
            if line.strip() and not is_row(line):
                where[normal(line)].append(number)
        headers = {table[0][1]: table[0][0] for table in self.old_tables}
        for name in self.places:
            heads = {table[0][0]: table[0][1] for table, header in blocks(self.new[name]) if header}
            last = 0
            for number, line, fenced in self.in_place(name):
                if (name, line.strip()) in self.own:
                    continue
                if is_row(line) and not fenced:
                    old = [headers[heads[number]]] if name == RESULTS_FILE and heads.get(number) in headers else []
                else:
                    old = where.get(normal(line), [])
                later = [n for n in old if n > last]
                if old and not later:
                    self.problem(
                        f"{name}:{number}: a line of the results out of the old order (it is old line {old[0]}, and "
                        f"comes after old line {last} there): {excerpt(line)!r}"
                    )
                    break
                last = later[0] if later else last

    def results_tables(self) -> None:
        """The old results tables whole in docs/results.md, and no other table there but the one of builds not yet
        measured (unmeasured_table)."""
        old_tables = [[row for _, row in table] for table in self.old_tables]
        old_rows = {row for table in old_tables for row in table}
        written = [
            (table, [row for _, row in table], header) for table, header in blocks(self.new.get(RESULTS_FILE, ""))
        ]
        whole = [rows_ for _, rows_, header in written if header]  # a table GitHub shows as one
        for table, rows_ in zip(self.old_tables, old_tables, strict=True):
            if rows_ not in whole:
                self.problem(f"the table at line {table[0][0]} of the old README is not whole in {RESULTS_FILE}")
        unmeasured: list[Table] = []
        for table, rows_, header in written:
            if header and rows_ in old_tables:
                continue
            if header and rows_[0] == UNMEASURED_HEADER:
                unmeasured.append(table)
                continue
            self.problem(f"{RESULTS_FILE}:{table[0][0]}: a table that is no table of the old README's results, whole")
            self.problems += [
                f"{RESULTS_FILE}:{number}: not an old results row: {shown_row(row)}"
                for number, row in table
                if row not in old_rows
            ]
        if self.old_section and RESULTS_FILE in self.new:
            last_old = max(
                (table[-1][0] for table, rows_, header in written if header and rows_ in old_tables), default=0
            )
            self.unmeasured_table(unmeasured, last_old)

    def unmeasured_table(self, found: list[Table], last_old: int) -> None:
        """The table of builds not yet measured: none when UNMEASURED_ROWS pins none, else exactly one, after the last
        old table (`last_old`, the line of its last row), directly under UNMEASURED_HEADING and UNMEASURED_CAPTION, its
        rows exactly the pinned ones in order, each the pin's build and engine and NOT_MEASURED in every other cell (as
        wide as its header). The pins themselves: no build starting with an old results row's first cell, as GitHub
        shows it, no number in an engine cell, and each its reason."""
        old_firsts = {plain(row[0]) for old in self.old_tables for _, row in old[1:]}
        for build, engine, why in self.unmeasured:
            if any(plain(build).startswith(first) for first in old_firsts):
                self.problem(f"UNMEASURED_ROWS pins {build!r}, which starts with an old result's name: it may not")
            if any(char.isdigit() for char in engine) or not why.strip():
                self.problem(
                    f"UNMEASURED_ROWS pins {build!r} with a number in its engine cell or no reason: it may not"
                )
        wanted = 1 if self.unmeasured else 0
        if len(found) != wanted:
            self.problem(
                f"{RESULTS_FILE}: {plural(len(found), 'table')} with the header of builds not yet measured, where the "
                f"tool takes {'one table of builds not yet measured' if wanted else 'none (UNMEASURED_ROWS pins none)'}"
            )
        if len(found) != 1:
            return
        table = found[0]
        start = table[0][0]
        lines = self.new[RESULTS_FILE].splitlines()
        above = [line.strip() for line in lines[: start - 1] if line.strip()][-2:]
        if above != [UNMEASURED_HEADING, UNMEASURED_CAPTION]:
            self.problem(
                f"{RESULTS_FILE}:{start}: the table of builds not yet measured is not directly under "
                f"{UNMEASURED_HEADING!r} and its caption"
            )
        if start < last_old:
            self.problem(
                f"{RESULTS_FILE}:{start}: the table of builds not yet measured comes before the last old table (line "
                f"{last_old}): it goes after the last old one"
            )
        pinned = [
            (build, engine, *[NOT_MEASURED] * (len(UNMEASURED_HEADER) - 2)) for build, engine, _ in self.unmeasured
        ]
        rows_ = table[1:]
        for index, (number, row) in enumerate(rows_):
            if index >= len(pinned) or row != pinned[index]:
                self.problem(
                    f"{RESULTS_FILE}:{number}: a row of builds not yet measured that is not the one UNMEASURED_ROWS "
                    f"pins there (its build, its engine, then {NOT_MEASURED!r} in every other cell): {shown_row(row)}"
                )
        for build, _, _ in self.unmeasured[len(rows_) :]:
            self.problem(f"{RESULTS_FILE}:{start}: the table of builds not yet measured has no row for {build!r}")

    def summary_tables(self) -> None:
        """Under each caption of SUMMARY in README.md, the table it names; no other table in the README's results."""
        if not self.old_section or README not in self.new:
            return
        rows_at = {number: row for table in self.old_tables for number, row in table}
        for caption, numbers in self.summary.items():
            table = next((table for table in self.old_tables if table[0][0] == numbers[0]), [])
            chosen = [number for number, _ in table[1:] if number in numbers[1:]]
            if (README, caption) not in self.own or not table or chosen != list(numbers[1:]):
                self.problem(
                    f"SUMMARY's table under {caption!r} is old lines {', '.join(map(str, numbers))}: they must be a "
                    "table's header, then rows of it in order, of the old README's results, under a caption "
                    "NEW_RESULTS_LINES names"
                )
        lines = self.new[README].splitlines()
        found = {table[0][0]: (table, header) for table, header in blocks(self.new[README])}
        for number, line, fenced in lines_with_fences(self.new[README]):
            if fenced or line.strip() not in self.summary:
                continue
            pinned = self.summary[line.strip()]
            table, header = found.get(neighbor(lines, number, 1) or 0, ([], False))
            if not header or [row for _, row in table] != [rows_at.get(n) for n in pinned]:
                self.problem(
                    f"{README}:{number}: under {excerpt(line)!r}, the table is not the one SUMMARY names: old lines "
                    f"{', '.join(map(str, pinned))} (the old table's header, then the rows chosen), cell by cell"
                )
        for first in sorted(found):
            before = neighbor(lines, first, -1)
            if first in self.places[README] and (before is None or lines[before - 1].strip() not in self.summary):
                self.problem(
                    f"{README}:{first}: a table in the README's results under no caption of SUMMARY: the README's "
                    "results hold only its summary's tables"
                )

    def rows(self) -> None:
        """Every old table row is a new one, at least as often."""
        found = Counter(row for text in self.new.values() for table in tables(text) for _, row in table)
        wanted = Counter(row for table in tables(self.old) for _, row in table)
        said: set[Row] = set()
        for table in tables(self.old):
            for number, row in table:
                if found[row] < wanted[row] and row not in said:
                    said.add(row)
                    self.problem(
                        f"the table row at line {number} of the old README is missing: "
                        f"{self.old_lines[number - 1].strip()}"
                    )

    def copies(self) -> None:
        """Outside the results, a row that names what an old row names is that row (see the module's docstring)."""
        results: dict[str, list[tuple[Row, Row]]] = defaultdict(list)  # first cell: (a results row, its header)
        for table in self.old_tables:
            for _, row in table[1:]:
                results[plain(row[0])].append((row, plain_row(table[0][1])))
        others: dict[tuple[str, int], list[Row]] = defaultdict(list)  # (first cell, width): the other old rows
        by_header: dict[Row, list[Row]] = defaultdict(list)  # an old table's header: its rows
        for table, header in self.old_blocks:
            if header:
                by_header[plain_row(table[0][1])] += [row for _, row in table[1:]]
            if header and table[0][0] not in self.old_section:
                for _, row in table[1:]:
                    others[shown_key(row, len(table[0][1]))].append(row)
        for name, text in self.new.items():
            for table, header in blocks(text):
                if name == RESULTS_FILE or table[0][0] in self.places.get(name, set()):
                    continue  # the results' own checks
                width = len(table[0][1]) if header else None
                title = plain_row(table[0][1]) if header else None
                for index, (number, row) in enumerate(table):
                    first = plain(row[0])
                    if first in results:
                        under = [old_header for old_row, old_header in results[first] if old_row == row]
                        if not under:
                            self.problem(
                                f"{name}:{number}: a row with an old results row's first cell ('{first}') is none of "
                                f"their rows: {shown_row(row)}"
                            )
                        elif header and index > 0 and title not in under:
                            self.problem(
                                f"{name}:{number}: an old results row under a header that is not its table's: "
                                f"{shown_row(row)}"
                            )
                        continue
                    candidates = [old for old in by_header.get(title or (), []) if plain(old[0]) == first]
                    candidates = candidates or others.get(shown_key(row, width), [])
                    if not candidates or row in candidates:
                        continue
                    allowed = CHANGED_ROWS.get((name, row[0]))
                    if allowed and any(differs_only_at(row, old_row, allowed[0]) for old_row in candidates):
                        self.changed_on_purpose.add((name, row[0]))
                        continue
                    self.problem(
                        f"{name}:{number}: a row with an old row's first cell ('{first}') is none of them (as wide as "
                        f"GitHub shows it): {shown_row(row)}"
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
                    self.problem(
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
        f"readme_numbers: the README {named}: its results line for line and in order in README.md and {RESULTS_FILE}, "
        f"with the {plural(len(NEW_RESULTS_LINES), 'line')} of their own the tool names (none with a number); its "
        f"{plural(len(check.old_tables), 'results table')} whole in {RESULTS_FILE}, and the README's summary the "
        f"{plural(len(SUMMARY), 'table')} the tool pins; {plural(sum(len(t) for t in tables(old)), 'table row')}, "
        "each a row of README.md or docs/ cell by cell, and no row elsewhere that names what an old row names but "
        "differs from it"
        + (f" (on purpose: {on_purpose})" if on_purpose else "")
        + f"; {plural(check.number_count, 'number')} in {plural(check.sentence_count, 'sentence')}, each on one line "
        f"with its neighbors ({plural(len(paths), 'file')})"
        + (f"; left out on purpose: {', '.join(check.left_out)}" if check.left_out else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
