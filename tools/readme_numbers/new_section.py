"""The checks of the new section of docs/results.md, the measurements made after the old README: its heading's
place, what the README repeats from it (the rows of NEW_SUMMARY and the numbers of NEW_RESULTS_CLAIMS), and the
published side of its comparisons with the old rows (COMPARISONS)."""

import re

from .base import Base
from .markdown import (
    INTERNAL_TARGET,
    NUMBER,
    blocks,
    cells,
    excerpt,
    is_row,
    lines_with_fences,
    neighbor,
    normal,
    plain,
    plural,
    shown_row,
)
from .pinned import NEW_SECTION, NOT_MEASURED, README, RESULTS_FILE, UNMEASURED_HEADER

# A comparison cell's difference, after its published side: `(-2%)`, `(-1% context)`
DIFFERENCE = re.compile(r"\s*\([^()]*\)$")


class NewSection(Base):
    """The checks of the new section, run by Check.run."""

    def section_place(self) -> None:
        """NEW_SECTION's place: the last line above its heading that is not blank must be the old results' last line,
        as the new text holds it (with CORRECTED_PHRASES' words; white space, a heading's level and link targets
        inside the repository aside), or, while UNMEASURED_ROWS pins rows, the last pinned row of their table, cell by
        cell. That one line is all it compares, so a copy of it there passes; that every other old line is above the
        heading is results_page's."""
        if self.section_start is None or not self.old_section:
            return
        last = max(n for n in self.old_section if self.old_lines[n - 1].strip())
        above = [line for line in self.results_text.splitlines()[: self.section_start - 1] if line.strip()]
        if self.unmeasured:
            build, engine, _ = self.unmeasured[-1]
            wanted = (build, engine, *[NOT_MEASURED] * (len(UNMEASURED_HEADER) - 2))
            held = bool(above) and is_row(above[-1]) and cells(above[-1]) == wanted
            under = f"the last row of the table of builds not yet measured ({build!r})"
        else:
            held = bool(above) and normal(above[-1]) == normal(self.old_text(last))
            under = f"the old results' last line ({excerpt(self.old_text(last))!r})"
        if not held:
            found = repr(excerpt(above[-1])) if above else "none"
            self.problem(
                f"{RESULTS_FILE}:{self.section_start}: {NEW_SECTION!r} is not directly under {under}: the line "
                f"directly above it, blank lines aside, is {found}"
            )

    def new_summary_tables(self) -> None:
        """Under each caption of NEW_SUMMARY in README.md, the table with the pinned header and the pinned rows (a
        build's cell and an engine's, in order), each row cell by cell the one row of the new section's tables under
        that header with that build and engine: a number is the same in the README and on the page."""
        if not self.old_section or README not in self.new:
            return
        lines = self.new[README].splitlines()
        found = {table[0][0]: (table, header) for table, header in blocks(self.new[README])}
        there = [table for table, header in self.section_tables() if header]
        for caption, (header, keys) in self.new_summary.items():
            at = [
                n for n, line, fenced in lines_with_fences(self.new[README]) if not fenced and line.strip() == caption
            ]
            if len(at) != 1:
                self.problem(
                    f"{README}: the caption of a table of the models added since is {'missing' if not at else 'twice'}"
                    f" (NEW_SUMMARY): {excerpt(caption)!r}"
                )
                continue
            table, shown_as_one = found.get(neighbor(lines, at[0], 1) or 0, ([], False))
            if not shown_as_one or table[0][1] != header:
                self.problem(
                    f"{README}:{at[0]}: under {excerpt(caption)!r}, the table is not one with the header NEW_SUMMARY "
                    f"pins: {shown_row(header)}"
                )
                continue
            if [row[:2] for _, row in table[1:]] != [tuple(key) for key in keys]:
                self.problem(
                    f"{README}:{at[0]}: under {excerpt(caption)!r}, the rows are not the builds NEW_SUMMARY pins, in "
                    f"order (a build's cell and an engine's): {'; '.join(' | '.join(key) for key in keys)}"
                )
            for number, row in table[1:]:
                same = [
                    other for rows_ in there if rows_[0][1] == header for _, other in rows_[1:] if other[:2] == row[:2]
                ]
                if len(same) != 1:
                    self.problem(
                        f"{README}:{number}: a row of the models added since that is {len(same)} rows, not one, of "
                        f"{RESULTS_FILE}'s new section under its header with this build and engine: {shown_row(row)}"
                    )
                elif same[0] != row:
                    self.problem(
                        f"{README}:{number}: a row of the models added since that is not, cell by cell, the row of "
                        f"{RESULTS_FILE}'s new section: {shown_row(row)} (the page has {shown_row(same[0])})"
                    )

    def claims_hold(self) -> None:
        """Each line of NEW_RESULTS_CLAIMS quotes the one row of the new section's table under its pinned header with
        its pinned first cell: every number of the line, in order, is a number of that row, read left to right."""
        if not self.old_section:
            return
        for (name, text), (header, build, _) in self.claims.items():
            rows_ = [
                row
                for table in (t for t, shown_as_one in self.section_tables() if shown_as_one)
                if table[0][1] == header
                for _, row in table[1:]
                if row[0] == build
            ]
            if len(rows_) != 1:
                self.problem(
                    f"NEW_RESULTS_CLAIMS pins a line of {name} to the row of {build!r} in {RESULTS_FILE}'s new "
                    f"section under the header {shown_row(header)}, and there are {len(rows_)} such rows, not one"
                )
                continue
            held = iter(NUMBER.findall(" ".join(plain(cell) for cell in rows_[0])))
            for number in NUMBER.findall(INTERNAL_TARGET.sub("]()", text)):
                if number not in held:  # consumes the row's numbers up to the one found
                    self.problem(
                        f"{name}: the number {number} of {excerpt(text)!r} is not a number of the row of {build!r} in "
                        f"{RESULTS_FILE}'s new section ({shown_row(rows_[0])}), or is out of its order"
                    )
                    break

    def comparisons(self) -> None:
        """Each table COMPARISONS pins is one table of the new section, under its pinned header. Each of its rows
        has the header's width, names, by its first two cells as GitHub shows them, one row of the old results' table
        under the pinned old header, and each cell after them is `new vs published` (a difference may follow, in
        parentheses): the published sides' numbers, read left to right across the row, are the numbers of that old row
        past its first two cells, all of them, in its order. The new sides are the section's own."""
        if not self.old_section:
            return
        there = [table for table, shown_as_one in self.section_tables() if shown_as_one]
        for header, (old_header, _) in self.compared.items():
            olds = [table for table in self.old_tables if table[0][1] == old_header]
            if len(olds) != 1:
                self.problem(
                    f"COMPARISONS compares a table with the old results' table under the header {shown_row(old_header)}"
                    f", and the old README has {plural(len(olds), 'such table')}, not one"
                )
                continue
            found = [table for table in there if table[0][1] == header]
            if len(found) != 1:
                self.problem(
                    f"COMPARISONS pins a table of {RESULTS_FILE}'s new section under the header {shown_row(header)}, "
                    f"and there are {len(found)} such tables, not one"
                )
                continue
            for number, row in found[0][1:]:
                if len(row) != len(header):
                    self.problem(
                        f"{RESULTS_FILE}:{number}: a row of a comparison with {len(row)} cells, where its header has "
                        f"{len(header)}: {shown_row(row)}"
                    )
                    continue
                named = [
                    old
                    for _, old in olds[0][1:]
                    if [plain(cell) for cell in old[:2]] == [plain(cell) for cell in row[:2]]
                ]
                if len(named) != 1:
                    self.problem(
                        f"{RESULTS_FILE}:{number}: a row of a comparison whose first two cells name {len(named)} rows "
                        f"of the old results' table under {shown_row(old_header)}, not one: {shown_row(row)}"
                    )
                    continue
                published: list[str] = []
                for cell in row[2:]:
                    sides = plain(cell).split(" vs ")
                    if len(sides) != 2:
                        self.problem(
                            f"{RESULTS_FILE}:{number}: a cell of a comparison that is not `new vs published`: {cell!r}"
                        )
                        break
                    published += NUMBER.findall(DIFFERENCE.sub("", sides[1]))
                else:
                    held = NUMBER.findall(" ".join(plain(cell) for cell in named[0][2:]))
                    if published != held:
                        pairs = enumerate(zip(published, held, strict=False))
                        at = next((i for i, (one, other) in pairs if one != other), min(len(published), len(held)))
                        if at == len(published):
                            apart = f"the old row's {held[at]} is not published"
                        elif at == len(held):
                            apart = f"the published value {published[at]} is not the old row's"
                        else:
                            apart = f"the published value {published[at]} where the old row has {held[at]}"
                        self.problem(
                            f"{RESULTS_FILE}:{number}: the published values of a comparison are not the numbers of the "
                            f"old row its first two cells name, all of them in order ({shown_row(named[0])}): {apart}: "
                            f"{shown_row(row)}"
                        )
