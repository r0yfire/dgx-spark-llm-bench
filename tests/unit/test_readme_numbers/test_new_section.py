"""The checks of the new section of docs/results.md, called in this process on small old READMEs: its heading sits
directly under the old results, what the README repeats from it (NEW_SUMMARY's rows, NEW_RESULTS_CLAIMS' numbers) is
held to it, and the published side of its comparisons (COMPARISONS) is held to the old rows, while its own text is
free."""

from collections.abc import Callable
from types import ModuleType

import pytest

from tests.unit.test_readme_numbers.helpers import (
    CORRECTION,
    N_CAPTION,
    N_CELLS,
    N_CLAIM,
    N_CLAIMS,
    N_ROW_A,
    N_ROW_B,
    N_TABLE,
    PINNED,
    QUALITY,
    RESULTS_LINES,
    ROWS_PINNED,
    TABLES_OLD,
    TABLES_SUMMARY,
    TWICE,
    corrected_files,
    new_edited,
    new_files,
    new_problems,
    unmeasured,
)


def test_the_new_section_and_the_readme_rows_and_claim_that_copy_it_pass(tool: ModuleType) -> None:
    assert new_problems(tool, new_files(tool)) == []


def test_the_tools_new_pins_are_the_real_new_text(tool: ModuleType) -> None:
    # the tool's own pins: a caption and a heading of its own (no number), its two tables' headers, and a claim
    assert tool.NEW_SECTION == "## Bumped engines and new models"
    assert ("docs/results.md", tool.NEW_SECTION) in tool.NEW_RESULTS_LINES
    assert set(tool.NEW_SUMMARY) == {tool.NEW_FASTEST, tool.NEW_QUALITY}
    for caption in tool.NEW_SUMMARY:
        assert ("README.md", caption) in tool.NEW_RESULTS_LINES
    assert [header for header, _ in tool.NEW_SUMMARY.values()] == [tool.SPEED_HEADER, tool.QUALITY_HEADER]
    assert all(why for _, _, why in tool.NEW_RESULTS_CLAIMS.values())
    assert all(why for _, why in tool.CORRECTED_PHRASES.values())
    for (name, text), (header, build, _) in tool.NEW_RESULTS_CLAIMS.items():
        assert name == "README.md" and (name, text) not in tool.NEW_RESULTS_LINES  # a claim holds numbers
        assert header == tool.QUALITY_HEADER and build in {key[0] for key in tool.NEW_SUMMARY[tool.NEW_QUALITY][1]}


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        # a number wrong in the README's copy of a row, in the row itself, or in a cell of either
        ("README.md", "90.0 / 90.6", "90.0 / 96.6"),
        ("docs/results.md", "90.0 / 90.6", "90.0 / 96.6"),
        ("README.md", "**9 / 10**", "**10 / 10**"),
        ("docs/results.md", "**94.9 / 87.1**", "**94.9 / 87.7**"),
        ("README.md", "| Qwen4 stock | llama.cpp, MTP | **94.9 / 87.1** | 8 / 10 |", "| Qwen4 stock | llama.cpp, MTP | "
         "94.9 / 87.1 | 8 / 10 |"),  # the bold dropped
    ],
    ids=["readme-row-decode", "page-row-decode", "readme-row-cybench", "page-row-first-decode", "readme-row-bold"],
)  # fmt: skip
def test_a_wrong_number_in_a_row_the_readme_copies_fails(tool: ModuleType, path: str, old: str, new: str) -> None:
    found = new_problems(tool, new_edited(tool, path, old, new))

    assert any("that is not, cell by cell, the row of docs/results.md's new section" in text for text in found), found


@pytest.mark.parametrize(
    ("old", "new"),
    [("solved 9 of 10 tasks", "solved 8 of 10 tasks"), ("decodes at 90.0 tok/s", "decodes at 900 tok/s"),
     ("Qwen4 abliterated on", "Qwen5 abliterated on"), ("solved 9 of 10 tasks", "solved 10 of 9 tasks")],
    ids=["tasks", "decode", "model", "swapped"],
)  # fmt: skip
def test_a_wrong_number_in_the_bullet_fails_whether_or_not_the_pin_follows_it(
    tool: ModuleType, old: str, new: str
) -> None:
    files = new_edited(tool, "README.md", old, new)

    # the pin as it is: the bullet is no longer the pinned line
    found = new_problems(tool, files)
    assert any("a line of the results that is no line of the old README's results" in text for text in found), found
    assert any("a line of its own the results need is not in its results" in text for text in found), found
    # the pin edited with it: the bullet's numbers are held to the row, which they are not
    claim = ("README.md", N_CLAIM.replace(old, new))
    found = new_problems(tool, files, claims={claim: N_CLAIMS[("README.md", N_CLAIM)]})
    assert any(f"{claim[1][:30]!r}"[:12] in text and "is not a number of the row" in text for text in found), found


def test_a_number_of_the_claim_the_page_row_does_not_hold_fails_even_when_the_readme_row_agrees(
    tool: ModuleType,
) -> None:
    # both copies of the row say 7 of 10, the bullet says 9: the bullet is held to the row, not to itself
    files = new_edited(tool, "README.md", "**9 / 10**", "**7 / 10**")
    files["docs/results.md"] = files["docs/results.md"].replace("**9 / 10**", "**7 / 10**")

    found = new_problems(tool, files)

    assert len(found) == 1 and "the number 9 of " in found[0], found


@pytest.mark.parametrize(
    ("edit", "wanted"),
    [
        (lambda files: files.__setitem__("README.md", files["README.md"].replace(N_ROW_B + "\n", "")),
         "the rows are not the builds NEW_SUMMARY pins"),  # a row dropped
        (lambda files: files.__setitem__("README.md", files["README.md"].replace(N_ROW_B, N_ROW_B + "\n" + N_ROW_A)),
         "the rows are not the builds NEW_SUMMARY pins"),  # a row added
        (lambda files: files.__setitem__("README.md", files["README.md"].replace(N_ROW_A + "\n" + N_ROW_B,
                                                                             N_ROW_B + "\n" + N_ROW_A)),
         "the rows are not the builds NEW_SUMMARY pins"),  # swapped
        (lambda files: files.__setitem__("README.md", files["README.md"].replace("| Decode tok/s |", "| Decode |")),
         "the table is not one with the header NEW_SUMMARY pins"),  # a header cell changed
        (lambda files: files.__setitem__("README.md", files["README.md"].replace(N_CAPTION + "\n\n", "")),
         "the caption of a table of the models added since is missing"),  # no caption
        (lambda files: files.__setitem__("README.md", files["README.md"].replace(N_CAPTION, TWICE)),
         "the caption of a table of the models added since is twice"),
        (lambda files: files.__setitem__("README.md", files["README.md"].replace("|---|---|---|---|\n", "", 2)),
         "the table is not one with the header NEW_SUMMARY pins"),  # no separator row: GitHub shows no table
        (lambda files: files.__setitem__("docs/results.md", files["docs/results.md"].replace(N_ROW_A + "\n", "")),
         "that is 0 rows, not one"),  # a README row the page does not hold
        (lambda files: files.__setitem__("docs/results.md", files["docs/results.md"] + N_ROW_A + "\n"),
         "that is 2 rows, not one"),  # held twice
    ],
    ids=["row-dropped", "row-added", "rows-swapped", "header-cell", "no-caption", "caption-twice", "no-separator",
         "page-lacks-the-row", "page-has-it-twice"],
)  # fmt: skip
def test_the_readmes_table_of_the_models_added_since_is_the_pinned_rows_under_its_caption(
    tool: ModuleType, edit: Callable[[dict[str, str]], None], wanted: str
) -> None:
    files = new_files(tool)
    edit(files)

    found = new_problems(tool, files)

    assert any(wanted in text for text in found), found


def test_a_table_of_the_models_added_since_under_no_caption_of_the_tool_fails(tool: ModuleType) -> None:
    files = new_files(tool)
    files["README.md"] = files["README.md"].replace(
        N_CAPTION, N_CAPTION + "\n\n" + "\n".join(N_TABLE) + "\n\nAnother caption:"
    )

    found = new_problems(tool, files)

    assert any("a table in the README's results under no caption of SUMMARY or NEW_SUMMARY" in text for text in found)


def test_the_pinned_row_of_a_claim_must_be_one_row_of_the_new_section(tool: ModuleType) -> None:
    claims = {("README.md", N_CLAIM): (N_CELLS, "Qwen4 abliterated, rerun", "a row the page does not hold")}
    files = new_files(tool)
    files["docs/results.md"] += N_ROW_B + "\n"  # held twice

    assert any("there are 0 such rows, not one" in text for text in new_problems(tool, files, claims=claims))
    assert any("there are 2 such rows, not one" in text for text in new_problems(tool, files))
    other = {("README.md", N_CLAIM): (("Another", "Table"), "Qwen4 abliterated", "a header the page lacks")}
    assert any("there are 0 such rows, not one" in text for text in new_problems(tool, new_files(tool), claims=other))


def test_the_bullet_with_numbers_must_be_in_the_readme_as_pinned(tool: ModuleType) -> None:
    files = new_files(tool)
    files["README.md"] = files["README.md"].replace(N_CLAIM, N_CLAIM + " Also.")

    found = new_problems(tool, files)

    assert any("a line of the results that is no line of the old README's results" in text for text in found), found
    assert any("a line of its own the results need is not in its results" in text for text in found), found
    gone = new_edited(tool, "README.md", N_CLAIM + "\n", "")
    assert any("a line of its own the results need is not in its results" in text for text in new_problems(tool, gone))


def test_the_new_section_is_free_text_but_the_results_above_it_are_not(tool: ModuleType) -> None:
    # free: a sentence with numbers, a table of anything, even a row that names an old result
    free = new_files(tool)
    free["docs/results.md"] += f"\nMore: 4,000 tok/s.\n\n| A | B |\n|---|---|\n{HIBRID_ROW}\n"
    assert new_problems(tool, free) == []

    # not free: a new line, a new table, a changed old row or a number moved above the heading
    above = new_edited(tool, "docs/results.md", "# Results\n\n", "# Results\n\nA new sentence.\n\n")
    assert any(
        "a line of the results that is no line of the old README's results" in t for t in new_problems(tool, above)
    )
    table = new_edited(tool, "docs/results.md", "# Results\n\n", "# Results\n\n" + "\n".join(N_TABLE) + "\n\n")
    assert any("a table that is no table of the old README's results" in t for t in new_problems(tool, table))
    row = new_edited(tool, "docs/results.md", "**97.2 / 87.6 / 85.9**", "**79.2 / 87.6 / 85.9**")
    row["docs/results.md"] += (
        "\n| CyberTiel 35B-A3B Q4_K_XL | **PolyStrata**, MTP | **97.2 / 87.6 / 85.9** | 7 / 10 | ~1.7 h |\n"
    )
    assert any("is not whole in docs/results.md" in t for t in new_problems(tool, row))  # the copy below does not help
    prose = new_edited(tool, "docs/results.md", "99 of its 127 minutes", "99 of its 172 minutes")
    prose["docs/results.md"] += "\nhibrid48 spent 99 of its 127 minutes on LockTalk and Partial Tenacity.\n"
    assert new_problems(tool, prose)  # the old sentence, again below, does not replace the one above


def test_without_its_heading_the_new_section_fails(tool: ModuleType) -> None:
    files = new_edited(tool, "docs/results.md", tool.NEW_SECTION + "\n", "")

    found = new_problems(tool, files)

    assert any("a line of its own the results need is not in its results" in text for text in found), found


def heading_moved_up(tool: ModuleType) -> dict[str, str]:
    """new_files(), the review's A1: the new section's heading moved above the old results' last bullet, that bullet (an
    old line, which the README's results may hold) copied into the README, and its copy under the heading, now free
    text, changed (127 minutes to 172)."""
    files = new_files(tool)
    bullet = RESULTS_LINES[10]
    assert files["docs/results.md"].count(bullet) == files["README.md"].count(RESULTS_LINES[9]) == 1
    heading = f"{tool.NEW_SECTION}\n"
    page = files["docs/results.md"].replace(f"{bullet}\n", "")
    files["docs/results.md"] = page.replace(heading, f"{heading}\n{bullet.replace('127 minutes', '172 minutes')}\n")
    files["README.md"] = files["README.md"].replace(RESULTS_LINES[9], f"{RESULTS_LINES[9]}\n{bullet}")
    return files


def test_the_new_sections_heading_directly_under_the_old_results_last_line_passes(tool: ModuleType) -> None:
    # the heading's blank lines above it are no text; the last old line, corrected, is what it sits under
    spaced = new_edited(tool, "docs/results.md", f"\n{tool.NEW_SECTION}\n", f"\n\n\n{tool.NEW_SECTION}\n")
    assert new_problems(tool, spaced) == []
    assert new_problems(tool, corrected_files(tool), corrected=CORRECTION) == []


def test_the_new_sections_heading_moved_above_an_old_line_that_the_readme_copies_fails(
    tool: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = heading_moved_up(tool)

    found = new_problems(tool, files)

    assert any("is not directly under the old results' last line" in text for text in found), found
    assert any("is not in docs/results.md above its new section" in text for text in found), found  # both see it
    # nothing else of the tool sees it: the old sentence is in the README, and the changed copy is in free text
    with monkeypatch.context() as patch:
        patch.setattr(tool.Check, "section_place", lambda self: None)
        assert any("above its new section" in text for text in new_problems(tool, files))  # the page rule alone
        patch.setattr(tool.Check, "results_page", lambda self: None)
        assert new_problems(tool, files) == []


def test_text_between_the_old_results_last_line_and_the_new_sections_heading_fails(tool: ModuleType) -> None:
    files = new_edited(tool, "docs/results.md", f"\n{tool.NEW_SECTION}\n", f"\nA late note.\n\n{tool.NEW_SECTION}\n")

    found = new_problems(tool, files)

    assert any("is not directly under the old results' last line" in text for text in found), found


def test_the_new_sections_heading_goes_under_the_last_row_of_the_table_of_builds_not_yet_measured(
    tool: ModuleType,
) -> None:
    own = {
        ("README.md", QUALITY): "the summary's caption",
        ("docs/results.md", tool.UNMEASURED_HEADING): "the heading",
        ("docs/results.md", tool.UNMEASURED_CAPTION): "the caption",
        ("docs/results.md", tool.NEW_SECTION): "the new section's heading",
    }

    def found(rows: list[str], between: str = "") -> list[str]:
        files = unmeasured(tool, rows)
        files["docs/results.md"] += f"\n{between}{tool.NEW_SECTION}\n\nA note: 123 tok/s.\n"
        check = tool.Check(
            TABLES_OLD,
            files,
            own=own,
            summary=TABLES_SUMMARY,
            unmeasured=PINNED,
            claims={},
            new_summary={},
            corrected={},
            readme_only=None,
            compared={},
        )
        check.run()
        return [text for text in check.problems if "is not directly under" in text]

    assert found(ROWS_PINNED) == []
    assert found(ROWS_PINNED, "Another note.\n\n")  # text between the last row and the heading
    assert found(ROWS_PINNED[:1])  # the last row is not the last pinned one


HIBRID_ROW = "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | 1 | 2 | 3 |"


def test_the_heading_out_of_place_is_said_with_the_line_found_directly_above_it(tool: ModuleType) -> None:
    # what is compared is the one line above the heading (blank lines aside): the message names it, and says no more
    files = new_edited(tool, "docs/results.md", f"\n{tool.NEW_SECTION}\n", f"\nA late note.\n\n{tool.NEW_SECTION}\n")

    [found] = [text for text in new_problems(tool, files) if "is not directly under" in text]

    assert found.endswith(": the line directly above it, blank lines aside, is 'A late note.'"), found
    assert "free" not in found


# The new section's comparisons of builds measured again with their published rows: each row has the header's width,
# each cell is `new vs published`, and the published sides of a row are all the numbers of the old row its first two
# cells name, in its order. The toy comparison holds RESULTS_OLD's two rows.
C_CELLS = (
    "Model, build",
    "Engine (the published row)",
    "Decode, 4k case",
    "Decode, 16k case",
    "Decode, 32k case",
    "Cybench solved",
    "Cybench time",
)
C_HEADER = "| " + " | ".join(C_CELLS) + " |"
C_SEPARATOR = "|---" * len(C_CELLS) + "|"
C_OLD_CELLS = ("Model", "Engine", "Decode tok/s", "Cybench solved", "Cybench time")  # RESULTS_OLD's table
C_ROW_A = (
    "| CyberTiel 35B-A3B Q4_K_XL | PolyStrata, MTP | 92.4 vs 97.2 (-5%) | 89.0 vs 87.6 (+2%) | 86.0 vs 85.9 (0%) "
    "| 8 / 10 vs 7 / 10 | 1.5 h vs ~1.7 h (-12%) |"
)
C_ROW_B = (
    "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | **61.0 vs 60.3 (+1%)** "
    "| 57.0 vs 57.1 (0%) | 59.0 vs 59.2 (0%) | 9 / 10 vs 8 / 10 | 120 min vs 127 min (-6%) |"
)
C_PINS = {C_CELLS: (C_OLD_CELLS, "the toy builds measured again")}


def compared_files(tool: ModuleType) -> dict[str, str]:
    """new_files(), with the comparison of both old rows at the end of the new section."""
    files = new_files(tool)
    files["docs/results.md"] += "\n".join(["", C_HEADER, C_SEPARATOR, C_ROW_A, C_ROW_B]) + "\n"
    return files


def compared_problems(
    tool: ModuleType, files: dict[str, str], pins: dict[tuple[str, ...], tuple[tuple[str, ...], str]] | None = None
) -> list[str]:
    return new_problems(tool, files, compared=C_PINS if pins is None else pins)


def test_a_comparison_whose_published_sides_are_the_old_rows_passes(tool: ModuleType) -> None:
    assert compared_problems(tool, compared_files(tool)) == []
    # the new sides are the section's own
    files = compared_files(tool)
    files["docs/results.md"] = files["docs/results.md"].replace("92.4 vs 97.2", "12.4 vs 97.2")
    assert compared_problems(tool, files) == []


@pytest.mark.parametrize(
    ("old", "new", "wanted"),
    [
        ("92.4 vs 97.2 (-5%)", "92.4 vs 97.9 (-5%)", "the published value 97.9 where the old row has 97.2"),
        ("61.0 vs 60.3 (+1%)", "61.0 vs 60.4 (+1%)", "the published value 60.4 where the old row has 60.3"),  # in bold
        ("120 min vs 127 min", "120 min vs 172 min", "the published value 172 where the old row has 127"),
        ("vs ~1.7 h", "vs ~1.8 h", "the published value 1.8 where the old row has 1.7"),
        ("92.4 vs 97.2 (-5%) | 89.0 vs 87.6", "92.4 vs 87.6 (-5%) | 89.0 vs 97.2", "87.6 where the old row has 97.2"),
        ("92.4 vs 97.2 (-5%)", "92.4 vs 60.3 (-5%)", "the published value 60.3 where the old row has 97.2"),
        ("92.4 vs 97.2 (-5%)", "92.4 vs (-5%)", "the published value 87.6 where the old row has 97.2"),  # left empty
        ("1.5 h vs ~1.7 h (-12%)", "1.5 h vs (-12%)", "the old row's 1.7 is not published"),  # the last one left out
        ("vs ~1.7 h", "vs ~1.7 h, 2.0 h", "the published value 2.0 is not the old row's"),  # one more than the old row
        ("| 89.0 vs 87.6 (+2%) ", "", "a row of a comparison with 6 cells, where its header has 7"),  # a cell dropped
        ("(-12%) |\n", "(-12%) | 1 vs 1 |\n", "a row of a comparison with 8 cells, where its header has 7"),  # one more
        ("92.4 vs 97.2 (-5%)", "92.4 (-5%)", "a cell of a comparison that is not `new vs published`"),  # no such side
        ("92.4 vs 97.2 (-5%)", "92.4 against 97.9 (-5%)", "a cell of a comparison that is not `new vs published`"),
        ("| PolyStrata, MTP |", "| PolyStrata, DFlash2 |", "first two cells name 0 rows"),  # names no old row
        ("| Engine (the published row) |", "| Engine (published) |", "and there are 0 such tables, not one"),
    ],
    ids=["published-value", "published-value-bold", "published-minutes", "published-hours", "swapped",
         "another-rows-value", "published-side-empty", "published-value-left-out", "published-value-added",
         "cell-dropped", "cell-added", "no-published-side", "other-words", "no-such-old-row", "header-renamed"],
)  # fmt: skip
def test_a_published_value_said_otherwise_in_a_comparison_fails(
    tool: ModuleType, old: str, new: str, wanted: str
) -> None:
    files = compared_files(tool)
    assert files["docs/results.md"].count(old) == 1, old
    files["docs/results.md"] = files["docs/results.md"].replace(old, new)

    found = compared_problems(tool, files)

    assert any(wanted in text for text in found), found


def test_a_comparison_is_one_table_of_the_new_section_and_compares_with_one_old_table(tool: ModuleType) -> None:
    files = compared_files(tool)
    twice = compared_files(tool)
    twice["docs/results.md"] += "\n".join(["", C_HEADER, C_SEPARATOR, C_ROW_A]) + "\n"
    assert any("and there are 2 such tables, not one" in text for text in compared_problems(tool, twice))
    # above the new section, it is no table of the old results'
    above = new_edited(
        tool,
        "docs/results.md",
        f"\n{tool.NEW_SECTION}\n",
        f"\n{C_HEADER}\n{C_SEPARATOR}\n{C_ROW_A}\n\n{tool.NEW_SECTION}\n",
    )
    found = compared_problems(tool, above)
    assert any("and there are 0 such tables, not one" in text for text in found), found
    other = {C_CELLS: (("Model", "Engine", "Decode"), "an old table the old README lacks")}
    found = compared_problems(tool, files, other)
    assert any("and the old README has 0 such tables, not one" in text for text in found), found


def test_the_tools_comparisons_are_the_new_sections_two_tables(tool: ModuleType) -> None:
    # each compares with an old table of the real README's results: the single prompts' and the agent loop's
    pinned = {header: old_header for header, (old_header, _) in tool.COMPARISONS.items()}
    assert pinned == {tool.COMPARED_SPEED_HEADER: tool.SPEED_HEADER, tool.COMPARED_LOOP_HEADER: tool.LOOP_HEADER}
    assert all(why for _, why in tool.COMPARISONS.values())
    assert [header[:2] for header in tool.COMPARISONS] == [("Model, build", "Engine (the published row)")] * 2
