"""What every check of the guard reads: the old README and the new text, the places of the results in each, and what
the guard pins (a test gives its own)."""

from collections.abc import Iterator, Mapping, Sequence

from .markdown import Row, Table, blocks, heading, lines_with_fences, old_section, section
from .pinned import (
    COMPARISONS,
    CORRECTED_PHRASES,
    NEW_RESULTS_CLAIMS,
    NEW_RESULTS_LINES,
    NEW_SECTION,
    NEW_SUMMARY,
    README,
    README_ONLY,
    RESULTS,
    RESULTS_FILE,
    SUMMARY,
    UNMEASURED_ROWS,
)

type Claim = tuple[Row, str, str]  # the header of the table whose row a line quotes, the row's first cell, and why
type Corrected = tuple[str, str]  # the words that replace a phrase of an old line, and why


class Base:
    """The old README against the new text: `problems` once run. `own`, `summary`, `unmeasured`, `claims`,
    `new_summary`, `corrected` and `compared` are NEW_RESULTS_LINES, SUMMARY, UNMEASURED_ROWS, NEW_RESULTS_CLAIMS,
    NEW_SUMMARY, CORRECTED_PHRASES and COMPARISONS (a test gives its own, for an old README of its own)."""

    def __init__(
        self,
        old: str,
        new: dict[str, str],
        *,
        own: Mapping[tuple[str, str], str] = NEW_RESULTS_LINES,
        summary: Mapping[str, tuple[int, ...]] = SUMMARY,
        unmeasured: Sequence[tuple[str, str, str]] = UNMEASURED_ROWS,
        claims: Mapping[tuple[str, str], Claim] = NEW_RESULTS_CLAIMS,
        new_summary: Mapping[str, tuple[Row, Sequence[tuple[str, str]]]] = NEW_SUMMARY,
        corrected: Mapping[str, Corrected] = CORRECTED_PHRASES,
        readme_only: tuple[int, int] | None = README_ONLY,
        compared: Mapping[Row, tuple[Row, str]] = COMPARISONS,
    ) -> None:
        self.old = old
        self.old_lines = old.splitlines()
        self.new = new
        self.own = own
        self.claims = claims
        self.every_own = {*own, *claims}  # the lines of its own the results may hold
        self.summary = summary
        self.new_summary = new_summary
        self.corrected = corrected
        self.readme_only = readme_only
        self.compared = compared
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
        self.section_start: int | None = None  # the line of NEW_SECTION in docs/results.md, if it has one
        self.results_text = new.get(RESULTS_FILE, "")  # docs/results.md through that heading: the old results' place
        if RESULTS_FILE in new:
            lines = new[RESULTS_FILE].splitlines()
            for number, line, fenced in lines_with_fences(new[RESULTS_FILE]):
                if not fenced and line.strip() == NEW_SECTION:
                    self.section_start = number
                    break
            end = self.section_start or len(lines)
            self.results_text = "\n".join(lines[:end]) + "\n"
            self.places[RESULTS_FILE] = set(range(1, end + 1))

    def problem(self, text: str) -> None:
        self.problems.append(text)

    def old_text(self, number: int) -> str:
        """Line `number` of the old README as the new results hold it: with CORRECTED_PHRASES' words in place."""
        line = self.old_lines[number - 1]
        for phrase, (words, _) in self.corrected.items():
            line = line.replace(phrase, words)
        return line

    def section_tables(self) -> list[tuple[Table, bool]]:
        """The tables of the new section of docs/results.md (with their line numbers in the page), each with whether
        GitHub shows it as one."""
        if self.section_start is None:
            return []
        lines = self.new[RESULTS_FILE].splitlines()
        return blocks("\n" * self.section_start + "\n".join(lines[self.section_start :]))

    def in_place(self, name: str) -> Iterator[tuple[int, str, bool]]:
        """The non-blank lines of `name`'s results."""
        for number, line, fenced in lines_with_fences(self.new.get(name, "")):
            if number in self.places.get(name, set()) and line.strip():
                yield number, line, fenced
