"""The checks of the old results' place: every line of the old README's `Results` section is in the README's results
or in docs/results.md above its new section, in the old order, its tables whole in docs/results.md, the README's
summary the rows the guard pins, and each phrase corrected on purpose in one old line."""

from collections import Counter, defaultdict

from .base import Base
from .markdown import (
    NUMBER,
    Table,
    blocks,
    excerpt,
    heading,
    is_row,
    lines_with_fences,
    neighbor,
    normal,
    plain,
    plural,
    shown_row,
)
from .pinned import (
    NOT_MEASURED,
    README,
    RESULTS_FILE,
    UNMEASURED_CAPTION,
    UNMEASURED_HEADER,
    UNMEASURED_HEADING,
)


class OldResults(Base):
    """The checks of the old results, run by Check.run."""

    def corrections(self) -> None:
        """Each phrase of CORRECTED_PHRASES is in exactly one line of the old README's results, so it is not stale and
        cannot reach another line."""
        if not self.old_section:
            return
        for phrase, (words, _) in self.corrected.items():
            wanted = iter(NUMBER.findall(words))
            if any(number not in wanted for number in NUMBER.findall(phrase)):
                self.problem(
                    f"CORRECTED_PHRASES replaces {excerpt(phrase)!r} with words that do not keep its numbers, in "
                    "order: a correction may not move a result"
                )
            holding = [n for n in sorted(self.old_section) if phrase in self.old_lines[n - 1]]
            if len(holding) != 1:
                self.problem(
                    f"CORRECTED_PHRASES pins {excerpt(phrase)!r}, which is in {plural(len(holding), 'line')} of the "
                    "old README's results, not one"
                )

    def results_page(self) -> None:
        """Every line of the old results but README_ONLY's (table rows aside) is in docs/results.md above its new
        section, as many times as the old README has it: the README's copies and the new section's text do not count,
        so no old line is held only by a place where it could be changed, or freed by where the heading sits."""
        if not self.old_section or RESULTS_FILE not in self.new:
            return
        span = range(0)  # the old lines the README alone may hold
        if self.readme_only is not None:
            first, last = self.readme_only
            span = range(first, last + 1)
            if (
                not span
                or any(n not in self.old_section for n in span)
                or any(heading(self.old_lines[n - 1]) is not None for n in span[1:])
            ):
                self.problem(
                    f"README_ONLY {first}-{last} is not lines of one old results subsection (inside the old results, "
                    "with no heading but its first line)"
                )
        wanted: dict[str, list[int]] = defaultdict(list)
        for number in sorted(self.old_section):
            line = self.old_lines[number - 1]
            if line.strip() and not is_row(line) and number not in span:
                wanted[normal(self.old_text(number))].append(number)
        have = Counter(normal(line) for _, line, fenced in self.in_place(RESULTS_FILE) if fenced or not is_row(line))
        for text, numbers in wanted.items():
            if have[text] < len(numbers):
                missing = numbers[have[text]]
                self.problem(
                    f"line {missing} of the old README's results is not in {RESULTS_FILE} above its new section"
                    f"{f' ({len(numbers)} times, {have[text]} there)' if len(numbers) > 1 else ''}: "
                    f"{excerpt(self.old_lines[missing - 1])!r}"
                )

    def results_lines(self) -> None:
        """Every line of the results is an old results line or one of NEW_RESULTS_LINES; every old one is there, and
        so is each of NEW_RESULTS_LINES."""
        wanted = {normal(self.old_text(n)) for n in self.old_section if self.old_lines[n - 1].strip()}
        found: set[str] = set()
        for name in self.places:
            for number, line, fenced in self.in_place(name):
                if is_row(line) and not fenced:
                    continue
                found.add(normal(line))
                if normal(line) not in wanted and (name, line.strip()) not in self.every_own:
                    self.problem(
                        f"{name}:{number}: a line of the results that is no line of the old README's results: "
                        f"{excerpt(line)!r}"
                    )
        for number in sorted(self.old_section):
            line = self.old_lines[number - 1]
            if line.strip() and not is_row(line) and normal(self.old_text(number)) not in found:
                self.problem(
                    f"line {number} of the old README's results is in neither {README}'s results nor {RESULTS_FILE}: "
                    f"{excerpt(line)!r}"
                )
        if not self.old_section:
            return
        for name, text in self.every_own:
            if not any(line.strip() == text and not fenced for _, line, fenced in self.in_place(name)):
                self.problem(f"{name}: a line of its own the results need is not in its results: {excerpt(text)!r}")

    def results_order(self) -> None:
        """In each place, the old lines (table rows aside; in docs/results.md, each table by its header) come in the
        old order: each maps to the first old line after the last one's."""
        where: dict[str, list[int]] = defaultdict(list)
        for number in sorted(self.old_section):
            line = self.old_lines[number - 1]
            if line.strip() and not is_row(line):
                where[normal(self.old_text(number))].append(number)
        headers = {table[0][1]: table[0][0] for table in self.old_tables}
        for name in self.places:
            text = self.results_text if name == RESULTS_FILE else self.new[name]
            heads = {table[0][0]: table[0][1] for table, header in blocks(text) if header}
            last = 0
            for number, line, fenced in self.in_place(name):
                if (name, line.strip()) in self.every_own:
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
        """The old results tables whole in docs/results.md above its new section, and no other table there but the
        one of builds not yet measured (unmeasured_table)."""
        old_tables = [[row for _, row in table] for table in self.old_tables]
        old_rows = {row for table in old_tables for row in table}
        written = [(table, [row for _, row in table], header) for table, header in blocks(self.results_text)]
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
        lines = self.results_text.splitlines()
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
            captions = {*self.summary, *self.new_summary}
            if first in self.places[README] and (before is None or lines[before - 1].strip() not in captions):
                self.problem(
                    f"{README}:{first}: a table in the README's results under no caption of SUMMARY or NEW_SUMMARY: "
                    "the README's results hold only its summary's tables"
                )
