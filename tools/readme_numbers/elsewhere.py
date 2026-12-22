"""The checks of the rest of README.md and docs/: every table row of the old README is still a row, a row that names
what an old row names is that row (but for CHANGED_ROWS), and every old sentence with a number is on one line with
each number's neighbors (but for UNCHANGED_EXCEPT)."""

from collections import Counter, defaultdict

from .base import Base
from .markdown import (
    Row,
    blocks,
    differs_only_at,
    excerpt,
    holds,
    is_row,
    line_windows,
    plain,
    plain_row,
    sentences,
    shown,
    shown_key,
    shown_row,
    tables,
)
from .pinned import CHANGED_ROWS, RESULTS_FILE, UNCHANGED_EXCEPT


class Elsewhere(Base):
    """The checks of the rest of the new text, run by Check.run."""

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
