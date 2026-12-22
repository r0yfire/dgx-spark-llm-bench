"""Fail when a result, a table row or a number of the Bash tool's README is missing or changed in the README and docs/.

    uv run python -I tools/readme_numbers [--repo PATH] [--old FILE]

The old README is README.md at the commit tests/oracle/ORACLE_COMMIT names (the Bash tool's last README, which holds
the owner's measured results), or FILE. The new text is the checkout's README.md and every Markdown file under docs/.

A table is read as GitHub reads one: a header row, a `|---|` row with as many cells, then rows (their outer pipes
optional) to a blank line, a heading or fenced code. Inside a blockquote or an alert (`> [!NOTE]`), at any depth, it
is read the same: it ends where the depth changes, and its `|---|` row is at its header's depth. Lines that start with
`|` outside a table are read as rows too (GitHub shows them as text). Cells are compared after white space
normalization; a `|---|` row holds nothing.

The results (the old README's `## Results` section) are in two places of the new text: docs/results.md, above its
new section (NEW_SECTION, the measurements made after the old README), and README.md from its `Results` heading on,
through every heading the old section has (at any level) and the README's own `Summary`, to the first other heading.
In those places:

- Lines. Every line there, fenced code included, is a line of the old section: its words exactly, with only white
  space, a heading's level and the target of a link inside the repository (`](#anchor)`, `](docs/results.md)`)
  normalized. Table rows outside fenced code are left to the next check. NEW_RESULTS_LINES names the lines of the new
  text's own there, by file and exact text, with the reason: none holds a number, and each is in its place.
  NEW_RESULTS_CLAIMS names the few of its own that do hold numbers: each is held to a row of the new section (below).
  CORRECTED_PHRASES names a phrase of an old line that is corrected on purpose, by the exact words that replace it
  (which keep the phrase's numbers, in order): the line is then the old line with those words, and nothing else
  changed. Every line of the old section is in one
  of these places, and in each place the old lines come in the old order (in docs/results.md each table too, by its
  header; the README's summary tables go where their captions are). Every old line but README_ONLY's (the README's
  recommendation subsection, which docs/results.md never had) is in docs/results.md above its new section, as many
  times as the old README has it: the README's copies and the new section's text do not count for it. So no result
  changes its wording, its numbers or its place, and none rests on where the new section's heading sits.
- Tables. Every table of the old section is in docs/results.md whole (its header and its rows, in order), above the
  new section, and every table there is one of them, but for one table of builds added since, which no run has
  measured yet (UNMEASURED_HEADER; none while UNMEASURED_ROWS is empty). That table comes after the last old table,
  directly under UNMEASURED_HEADING and UNMEASURED_CAPTION, and its rows are exactly UNMEASURED_ROWS', in order: each
  pins a build's and an engine's cells, with its reason, and every other cell is NOT_MEASURED. No pinned build starts
  with an old results row's first cell, as GitHub shows it, and no pinned engine cell holds a number. The README's
  results hold only its summary's tables: under each caption SUMMARY names (a line of NEW_RESULTS_LINES), the lines
  of the old README it names, in order (an old table's header, then the rows chosen). So the summary cannot drop, swap
  or add a row under a caption that says what its rows are.
- The new section. From its heading (a line of NEW_RESULTS_LINES, directly under the last line of the old results, or
  of the table of builds not yet measured) to the end of docs/results.md, it is the new text's own: prose and tables
  that may hold numbers, may name a build the old results name (its builds were measured again), and may say an old
  sentence again in other words. It is free text, which the checks above do not read; they hold the old lines above
  it, and it can neither supply nor replace one. What of it the README repeats is held to it, so a number cannot be
  wrong in one place only: under each caption NEW_SUMMARY names in README.md, the table has the pinned header and rows
  (a build's cell and an engine's, in order), and each row is, cell by cell, the one row of the new section's tables
  with that header, build and engine; and each line of NEW_RESULTS_CLAIMS holds only numbers its pinned row of the new
  section holds, in the row's order. So are the old numbers its tables of COMPARISONS say again: each such table is
  there once, under its pinned header, each of its rows has the header's width and names an old row by its first two
  cells (as GitHub shows them), and each cell after them is `new vs published`, whose published sides' numbers, read
  left to right, are all that old row's numbers, in its order. The rest of the section, prose that quotes an old
  number included, is not held.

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

from .base import Base, Claim, Corrected
from .check import Check
from .cli import COMMIT_FILE, DESCRIPTION, main, old_readme
from .elsewhere import Elsewhere
from .markdown import (
    FENCE,
    HEADING,
    INTERNAL_TARGET,
    MARKUP,
    NUMBER,
    QUOTE_MARK,
    SENTENCE_END,
    SEPARATOR_CELL,
    SHOWN_AS,
    TOKEN,
    Row,
    Table,
    Window,
    blocks,
    cells,
    differs_only_at,
    excerpt,
    heading,
    holds,
    is_row,
    is_separator,
    line_windows,
    lines_with_fences,
    neighbor,
    normal,
    old_section,
    plain,
    plain_row,
    plural,
    same,
    section,
    sentences,
    shown,
    shown_key,
    shown_row,
    tables,
    unquoted,
)
from .new_section import DIFFERENCE, NewSection
from .old_results import OldResults
from .pinned import (
    BUMPED,
    CHANGED_ROWS,
    COMPARED_LOOP_HEADER,
    COMPARED_SPEED_HEADER,
    COMPARISONS,
    CORRECTED_PHRASES,
    FASTEST,
    LOOP_HEADER,
    NEW_FASTEST,
    NEW_QUALITY,
    NEW_RESULTS_CLAIMS,
    NEW_RESULTS_LINES,
    NEW_SECTION,
    NEW_SUMMARY,
    NOT_MEASURED,
    PINNED_DEFAULT,
    QUALITY,
    QUALITY_HEADER,
    README,
    README_ONLY,
    RESULTS,
    RESULTS_FILE,
    SPEED_HEADER,
    SUMMARY,
    UNCHANGED_EXCEPT,
    UNMEASURED_CAPTION,
    UNMEASURED_HEADER,
    UNMEASURED_HEADING,
    UNMEASURED_ROWS,
)

__all__ = [
    "BUMPED",
    "CHANGED_ROWS",
    "COMMIT_FILE",
    "COMPARED_LOOP_HEADER",
    "COMPARED_SPEED_HEADER",
    "COMPARISONS",
    "CORRECTED_PHRASES",
    "DESCRIPTION",
    "DIFFERENCE",
    "FASTEST",
    "FENCE",
    "HEADING",
    "INTERNAL_TARGET",
    "LOOP_HEADER",
    "MARKUP",
    "NEW_FASTEST",
    "NEW_QUALITY",
    "NEW_RESULTS_CLAIMS",
    "NEW_RESULTS_LINES",
    "NEW_SECTION",
    "NEW_SUMMARY",
    "NOT_MEASURED",
    "NUMBER",
    "PINNED_DEFAULT",
    "QUALITY",
    "QUALITY_HEADER",
    "QUOTE_MARK",
    "README",
    "README_ONLY",
    "RESULTS",
    "RESULTS_FILE",
    "SENTENCE_END",
    "SEPARATOR_CELL",
    "SHOWN_AS",
    "SPEED_HEADER",
    "SUMMARY",
    "TOKEN",
    "UNCHANGED_EXCEPT",
    "UNMEASURED_CAPTION",
    "UNMEASURED_HEADER",
    "UNMEASURED_HEADING",
    "UNMEASURED_ROWS",
    "Base",
    "Check",
    "Claim",
    "Corrected",
    "Elsewhere",
    "NewSection",
    "OldResults",
    "Row",
    "Table",
    "Window",
    "blocks",
    "cells",
    "differs_only_at",
    "excerpt",
    "heading",
    "holds",
    "is_row",
    "is_separator",
    "line_windows",
    "lines_with_fences",
    "main",
    "neighbor",
    "normal",
    "old_readme",
    "old_section",
    "plain",
    "plain_row",
    "plural",
    "same",
    "section",
    "sentences",
    "shown",
    "shown_key",
    "shown_row",
    "tables",
    "unquoted",
]
