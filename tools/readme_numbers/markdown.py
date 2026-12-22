"""How the guard reads Markdown, as GitHub shows it: fenced code, tables (inside blockquotes and alerts too, with or
without their outer pipes), a cell without its formatting, headings, the results' place in a text, and the numbers of
a sentence with the word or number on each side of them."""

import html
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterator

from .pinned import RESULTS

TOKEN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|[A-Za-z]+")
INTERNAL_TARGET = re.compile(r"\]\((?![a-zA-Z][a-zA-Z0-9+.-]*:)[^)]*\)")
SEPARATOR_CELL = re.compile(r":?-+:?")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
QUOTE_MARK = re.compile(r" {0,3}> ?")
# What GitHub shows as one character: a backslash before ASCII punctuation, or an HTML entity (`&nbsp;`, `&#32;`)
SHOWN_AS = re.compile(r"\\([!-/:-@\[-`{-~])|&(?:#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
SENTENCE_END = re.compile(r"[.!?;:]\s+(?=[A-Z`\[(*~])")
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


def plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"
