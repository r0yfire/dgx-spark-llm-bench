"""The checks of the old results' place, called in this process on small old READMEs: the README's summary is the
rows the tool pins under each caption, the old tables are whole in docs/results.md, the table of builds not yet
measured holds only the pinned rows, every old line is in docs/results.md above its new section (but README_ONLY's),
and a corrected phrase is in one old line, with its numbers kept."""

from types import ModuleType

import pytest

from tests.unit.test_readme_numbers.helpers import (
    CAPTION,
    CORRECTION,
    N_TABLE,
    PHRASE,
    PINNED,
    QUALITY,
    RESULTS_LINES,
    RESULTS_OLD,
    RESULTS_OWN,
    RESULTS_README_ONLY,
    RESULTS_SUMMARY,
    ROWS_PINNED,
    STOCK,
    TABLES_OLD,
    TABLES_OWN,
    TABLES_SUMMARY,
    T,
    changed,
    corrected_files,
    edited,
    new_edited,
    new_files,
    new_problems,
    problems,
    row,
    summarized,
    unmeasured,
    unmeasured_problems,
    with_summary,
)


def test_the_summary_as_written_passes(tool: ModuleType) -> None:
    assert problems(tool, RESULTS_OLD, summarized(), RESULTS_SUMMARY, RESULTS_OWN) == []


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        ("README.md", "**97.2 / 87.6 / 85.9**", "**79.2 / 87.6 / 85.9**"),  # CyberTiel's decode, in the summary's row
        ("README.md", "**8 / 10**", "**9 / 10**"),  # hibrid48's Cybench score, in the summary's row
        ("docs/results.md", "99 of its 127 minutes", "99 of its 172 minutes"),
        ("README.md", "after 88.7 s, against 162 s", "after 162 s, against 88.7 s"),  # the two numbers swapped
    ],
    ids=["summary-row-decode", "summary-row-cybench", "prose-number", "prose-swap"],
)
def test_a_result_edited_where_a_copy_of_it_survives_fails(tool: ModuleType, path: str, old: str, new: str) -> None:
    assert problems(tool, RESULTS_OLD, edited(path, old, new), RESULTS_SUMMARY, RESULTS_OWN)


def test_the_summary_is_the_rows_its_pin_names_under_its_caption(tool: ModuleType) -> None:
    # A selection that drops a row, a caption missing, a table under no caption: each fails
    dropped = edited("README.md", RESULTS_LINES[7] + "\n", "")
    uncaptioned = edited("README.md", CAPTION + "\n\n", "")
    elsewhere = edited("README.md", RESULTS_LINES[9], f"{RESULTS_LINES[9]}\n\n{RESULTS_LINES[4]}\n{RESULTS_LINES[5]}")

    assert any("the table is not the one SUMMARY names" in text for text in problems(
        tool, RESULTS_OLD, dropped, RESULTS_SUMMARY, RESULTS_OWN))  # fmt: skip
    found = problems(tool, RESULTS_OLD, uncaptioned, RESULTS_SUMMARY, RESULTS_OWN)
    assert any("a line of its own the results need is not in its results: 'Both builds:'" in text for text in found)
    assert any("a table in the README's results under no caption of SUMMARY" in text for text in found)
    assert any("a table in the README's results under no caption of SUMMARY" in text for text in problems(
        tool, RESULTS_OLD, elsewhere, RESULTS_SUMMARY, RESULTS_OWN))  # fmt: skip


@pytest.mark.parametrize(
    "pin",
    [(5, 8, 7), (5, 7, 7), (6, 7), (7, 8), (5, 7, 99)],
    ids=["out-of-order", "twice", "separator-as-header", "a-row-as-header", "no-such-line"],
)
def test_a_pin_that_names_no_header_then_rows_of_one_old_results_table_fails(
    tool: ModuleType, pin: tuple[int, ...]
) -> None:
    found = problems(tool, RESULTS_OLD, summarized(), {CAPTION: pin}, RESULTS_OWN)

    assert any(text.startswith(f"SUMMARY's table under {CAPTION!r}") for text in found), found


def test_the_tools_own_pin_is_the_real_readmes_and_fails_another(tool: ModuleType) -> None:
    # The tool's SUMMARY names lines of the README at ORACLE_COMMIT; read against another old README, it fails loudly
    check = tool.Check(RESULTS_OLD, summarized())
    check.run()

    assert any(text.startswith("SUMMARY's table under") for text in check.problems)


def test_the_tables_as_summarized_pass(tool: ModuleType) -> None:
    assert problems(tool, TABLES_OLD, with_summary(), TABLES_SUMMARY, TABLES_OWN) == []


BOLD = (
    "| CyberTiel 35B-A3B Q4_K_XL (earlier) | llama.cpp | 7 / 10 |",
    "| **CyberTiel 35B-A3B Q4_K_XL (earlier)** | llama.cpp | 9 / 10 |",
)
SWAP = (
    f"{T[8]}\n{T[9]}\n\n### Quality\n\n{T[13]}\n{T[14]}\n{T[15]}",
    f"{T[15]}\n{T[9]}\n\n### Quality\n\n{T[13]}\n{T[14]}\n{T[8]}",
)
COLUMN = (f"{T[13]}\n{T[14]}\n{T[15]}\n{T[17]}", f"{T[13][:-1]}| Notes |\n{T[14]}---|\n{T[15]} x |\n{T[17]} y |")


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        ("README.md", "**8 / 10** | 127 min | 74 min |", "**9 / 10** | 127 min | 74 min | |"),  # a hidden empty cell
        ("README.md", *BOLD),  # the first cell bolded, the score changed
        ("docs/results.md", *SWAP),  # hibrid48's rows of the two tables swapped
        ("README.md", T[15], T[8]),  # another table's row of the same key
        ("docs/results.md", f"{T[17]}\n", ""),  # dropped from the results; the summary keeps it
        ("README.md", *COLUMN),
    ],
    ids=["trailing-empty-cell", "bold-first-cell", "rows-swapped", "row-replaced", "row-dropped", "column-added"],
)
def test_a_results_table_changed_in_any_way_fails(tool: ModuleType, path: str, old: str, new: str) -> None:
    assert problems(tool, TABLES_OLD, changed(path, old, new), TABLES_SUMMARY, TABLES_OWN)


def test_the_tools_table_of_builds_not_yet_measured_is_pinned_row_by_row(tool: ModuleType) -> None:
    assert tool.UNMEASURED_HEADER == (
        "Model, build",
        "Engine",
        "Single prompts",
        "Agent loop",
        "Cybench",
        "Aider Polyglot",
    )
    assert tool.NOT_MEASURED == "not yet measured"
    # every build is measured now, so the tool pins no row, and its heading and caption are no lines of its own: a
    # build added later, not yet measured, is pinned here with them
    assert tool.UNMEASURED_ROWS == ()
    for line in (tool.UNMEASURED_HEADING, tool.UNMEASURED_CAPTION):
        assert ("docs/results.md", line) not in tool.NEW_RESULTS_LINES
    assert all(len(pin) == 3 and pin[2] for pin in tool.UNMEASURED_ROWS)  # each its reason


def test_builds_not_yet_measured_may_be_listed_in_the_results_page(tool: ModuleType) -> None:
    assert unmeasured_problems(tool, unmeasured(tool, ROWS_PINNED)) == []


OLD_NAME = "Qwen3.8-Flash-Next Uncensored hibrid48"  # an old results row's first cell in TABLES_OLD


@pytest.mark.parametrize(
    ("rows", "header"),
    [
        ([ROWS_PINNED[0].replace("not yet measured |", "97.2 / 87.6 / 85.9 |", 1), ROWS_PINNED[1]], ""),  # measured
        ([ROWS_PINNED[0].replace("not yet measured |", "not run |", 1), ROWS_PINNED[1]], ""),  # another word
        ([ROWS_PINNED[0].replace("llama.cpp, MTP", "llama.cpp, MTP 2 drafts"), ROWS_PINNED[1]], ""),  # engine number
        ([ROWS_PINNED[0] + " not yet measured |", ROWS_PINNED[1]], ""),  # a cell past the header's
        ([*ROWS_PINNED, row(OLD_NAME, "vLLM")], ""),  # an old result's name
        ([*ROWS_PINNED, row(f"**{OLD_NAME}**", "vLLM")], ""),  # the same, bold
        ([*ROWS_PINNED, row("UD-Q4_K_XL, decode 97.2 / 87.6 / 85.9 tok/s", "llama.cpp")], ""),  # review probe 3
        ([*ROWS_PINNED, row(f"{OLD_NAME} re-run (decode 79.9 tok/s, Cybench 10/10)", "vLLM")], ""),  # probe 4
        ([*ROWS_PINNED, row(f"{OLD_NAME}, re-run", "vLLM")], ""),  # probe 5c
        ([ROWS_PINNED[0]], ""),  # a pinned row left out
        ([ROWS_PINNED[1], ROWS_PINNED[0]], ""),  # out of the pinned order
        ([*ROWS_PINNED, ROWS_PINNED[0]], ""),  # one twice
        (ROWS_PINNED, "| Model, build | Engine | Decode | Agent loop | Cybench | Aider Polyglot |"),  # another table
    ],
    ids=[
        "measured", "other-word", "engine-number", "extra-cell", "old-result", "old-result-bold",
        "probe-3-number-in-name", "probe-4-old-name-rerun", "probe-5c-old-name-prefix", "row-left-out",
        "rows-reordered", "row-twice", "other-header",
    ],
)  # fmt: skip
def test_a_row_of_builds_not_yet_measured_is_only_a_pinned_one(tool: ModuleType, rows: list[str], header: str) -> None:
    assert unmeasured_problems(tool, unmeasured(tool, rows, header=header))


def test_a_pinned_row_named_after_an_old_result_or_with_a_number_beside_its_engine_fails(tool: ModuleType) -> None:
    for pinned in (
        ((f"{OLD_NAME}, re-run", "vLLM", "an old result's name, extended"), *PINNED[1:]),
        ((STOCK[0], "llama.cpp, MTP 2 drafts", "a number beside the engine"), *PINNED[1:]),
    ):
        rows = [row(build, engine) for build, engine, _ in pinned]
        assert unmeasured_problems(tool, unmeasured(tool, rows), pinned), pinned


def test_a_second_table_of_builds_not_yet_measured_inside_an_old_section_fails(tool: ModuleType) -> None:
    # review probe 6: the table again, in an old section, with no heading or caption of its own
    files = unmeasured(tool, ROWS_PINNED)
    head = "| " + " | ".join(tool.UNMEASURED_HEADER) + " |"
    extra = row("Qwen3.8-27B Uncensored, MTP 8 drafts (decode 22.0 tok/s)", "vLLM")
    second = f"{T[9]}\n\n{head}\n|---|---|---|---|---|---|\n{extra}"
    assert files["docs/results.md"].count(T[9]) == 1
    files["docs/results.md"] = files["docs/results.md"].replace(T[9], second)

    found = unmeasured_problems(tool, files)

    assert any("one table of builds not yet measured" in text for text in found), found


@pytest.mark.parametrize("where", ["no-caption", "text-between", "before-the-last-old-table"])
def test_the_table_of_builds_not_yet_measured_sits_under_its_heading_and_caption_after_the_old_ones(
    tool: ModuleType, where: str
) -> None:
    files = unmeasured(tool, ROWS_PINNED, before="Some words." if where == "text-between" else "")
    text = files["docs/results.md"]
    if where == "no-caption":
        text = text.replace(f"{tool.UNMEASURED_CAPTION}\n\n", "")
    if where == "before-the-last-old-table":
        start = text.index(f"\n{tool.UNMEASURED_HEADING}\n")
        section, text = text[start:], text[:start]
        text = text.replace("\n### Quality\n", section + "\n### Quality\n")
    files["docs/results.md"] = text

    assert any(
        "directly under" in problem or "after the last old" in problem for problem in unmeasured_problems(tool, files)
    )


def test_no_table_of_builds_not_yet_measured_where_the_tool_pins_rows_fails(tool: ModuleType) -> None:
    found = unmeasured_problems(tool, with_summary())

    assert any("one table of builds not yet measured" in text for text in found), found


def test_a_readme_without_its_results_heading_fails(tool: ModuleType) -> None:
    files = with_summary()
    files["README.md"] = files["README.md"].replace("## Results\n", "## Outcomes\n")

    found = problems(tool, TABLES_OLD, files, TABLES_SUMMARY, TABLES_OWN)

    assert "README.md has no Results heading: the results' summary starts there" in found


def page_and_readme(tool: ModuleType, *, above: str, below: str, pinned_table: bool = False) -> dict[str, str]:
    """The review's B1, B2 and U1 on the toy fixture (RESULTS_OLD, no README_ONLY): the README holds both old bullets
    (old lines are allowed there); docs/results.md holds the table, then `above` (old prose left above the new
    section), the table of builds not yet measured when `pinned_table`, the heading, a note, `below` (free text under
    it) and the new section's table."""
    bullets = [RESULTS_LINES[9], RESULTS_LINES[10]]
    table = "\n".join(["| " + " | ".join(tool.UNMEASURED_HEADER) + " |", "|---|---|---|---|---|---|", *ROWS_PINNED])
    unmeasured = [tool.UNMEASURED_HEADING, "", tool.UNMEASURED_CAPTION, "", table] if pinned_table else []
    parts = ["# Results", "\n".join(RESULTS_LINES[4:8]), above, "\n".join(unmeasured), tool.NEW_SECTION]
    parts += ["A note: 123 tok/s.", below, "\n".join(N_TABLE)]
    files = new_files(tool)
    files["docs/results.md"] = "\n\n".join(part for part in parts if part) + "\n"
    files["README.md"] = files["README.md"].replace(bullets[0], "\n".join(bullets))
    return files


def changed_bullets(*bullets: str) -> str:
    """The old bullets, each with its number changed (the review's 127 minutes to 172, the needle's 162 s to 126)."""
    return "\n\n".join(b.replace("127 minutes", "172 minutes").replace("162 s", "126 s") for b in bullets)


FIRST, LAST = RESULTS_LINES[9], RESULTS_LINES[10]
FREED = {  # the review's B2, B1 and U1: the old results' first bullet below the heading, changed, the README holding it
    "B2-the-last-bullet-moved-above": {"above": LAST, "below": changed_bullets(FIRST)},
    "B1-a-copy-of-the-last-bullet-above": {"above": LAST, "below": changed_bullets(FIRST, LAST)},
    "U1-the-table-and-the-heading-above-both": {
        "above": "",
        "below": changed_bullets(FIRST, LAST),
        "pinned_table": True,
    },
}


def pinned_problems(tool: ModuleType, files: dict[str, str], *, pinned_table: bool = False) -> list[str]:
    return new_problems(tool, files, readme_only=None, unmeasured=PINNED if pinned_table else ())


@pytest.mark.parametrize("pinned_table", [False, True], ids=["no-table", "table-of-builds-not-yet-measured"])
def test_every_old_line_above_the_new_section_in_the_page_passes(tool: ModuleType, pinned_table: bool) -> None:
    files = page_and_readme(tool, above=f"{FIRST}\n\n{LAST}", below="", pinned_table=pinned_table)

    assert pinned_problems(tool, files, pinned_table=pinned_table) == []


@pytest.mark.parametrize("case", list(FREED))
def test_an_old_line_that_the_readme_holds_and_the_page_has_below_the_new_sections_heading_fails(
    tool: ModuleType, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    pinned_table = bool(FREED[case].get("pinned_table"))
    files = page_and_readme(tool, above=FREED[case]["above"], below=FREED[case]["below"], pinned_table=pinned_table)

    found = pinned_problems(tool, files, pinned_table=pinned_table)

    assert any("is not in docs/results.md above its new section" in text for text in found), found
    # the heading's own place passes in each (the old last line, or the table's last row, is right above it), and
    # nothing else of the tool sees the freed line: the README holds it, and the changed copy is free text
    with monkeypatch.context() as patch:
        patch.setattr(tool.Check, "results_page", lambda self: None)
        assert pinned_problems(tool, files, pinned_table=pinned_table) == []


def test_an_old_line_the_old_results_hold_twice_is_in_the_page_twice(tool: ModuleType) -> None:
    # a line said twice in the old results (the real ones' "What these show:" is said three times): the page above
    # the new section holds it as often, or a copy elsewhere would stand for the one that went
    old = RESULTS_OLD + "\nSingle run each.\n\n- Next, a bullet.\n\nSingle run each.\n"
    lines = "Single run each.\n\n- Next, a bullet.\n\nSingle run each."
    twice = new_edited(tool, "docs/results.md", f"\n{tool.NEW_SECTION}\n", f"\n{lines}\n\n{tool.NEW_SECTION}\n")
    assert new_problems(tool, twice, old=old) == []
    once = new_edited(
        tool,
        "docs/results.md",
        f"\n{tool.NEW_SECTION}\n",
        f"\n{lines.replace('Single run each.', '', 1)}\n\n{tool.NEW_SECTION}\n",
    )
    found = new_problems(tool, once, old=old)
    assert any("above its new section (2 times, 1 there): 'Single run each.'" in text for text in found), found
    # the README's results hold it too (old lines may be there), which does not make up for the page
    once["README.md"] = once["README.md"].replace(RESULTS_LINES[9], f"{RESULTS_LINES[9]}\n\nSingle run each.")
    assert any("(2 times, 1 there)" in text for text in new_problems(tool, once, old=old))


def test_the_old_lines_the_readme_alone_may_hold_are_the_ones_the_tool_pins(tool: ModuleType) -> None:
    files = page_and_readme(tool, above=LAST, below="")  # the first bullet is in the README only
    assert pinned_problems(tool, files)  # nothing pinned: it is missing from the page
    assert new_problems(tool, files, readme_only=RESULTS_README_ONLY) == []  # pinned, it may be
    # a pin that is no lines of the old results (outside them, or empty) fails
    for pin in [(9, 12), (0, 10), (10, 9)]:
        found = new_problems(tool, files, readme_only=pin)
        assert any(f"README_ONLY {pin[0]}-{pin[1]} is not lines of one old results subsection" in t for t in found), pin
    assert not any("README_ONLY" in text for text in new_problems(tool, files, readme_only=(10, 11)))


@pytest.mark.parametrize(("pin", "fails"), [((5, 11), False), ((4, 6), True), ((5, 12), True), ((3, 11), True)])
def test_a_pin_of_old_lines_the_readme_alone_may_hold_does_not_cross_a_heading(
    tool: ModuleType, pin: tuple[int, int], fails: bool
) -> None:
    # TABLES_OLD's results have headings at lines 3, 5 and 12: the pin holds one subsection's lines at most
    own = {("README.md", QUALITY): "the summary's caption"}
    check = tool.Check(
        TABLES_OLD, with_summary(), own=own, summary=TABLES_SUMMARY, unmeasured=(), claims={}, new_summary={},
        corrected={}, readme_only=pin, compared={},
    )  # fmt: skip
    check.run()

    assert any("README_ONLY" in text for text in check.problems) == fails, check.problems


def test_a_corrected_phrase_is_the_old_line_with_those_words_and_nothing_else_changed(tool: ModuleType) -> None:
    assert new_problems(tool, corrected_files(tool), corrected=CORRECTION) == []
    # the old words, the page not corrected: fails (the correction is pinned, not optional)
    assert new_problems(tool, new_files(tool), corrected=CORRECTION)
    # with the correction, any other change to the line fails
    other = corrected_files(tool)
    other["docs/results.md"] = other["docs/results.md"].replace(
        "veloGB10 spent 35 minutes", "veloGB10 spent 53 minutes"
    )
    found = new_problems(tool, other, corrected=CORRECTION)
    assert any("its numbers are on no line of README.md or docs/" in text for text in found), found
    # and other words than the pinned ones
    words = new_edited(tool, "docs/results.md", PHRASE, "LockTalk and Partial Tenacity (the two long tasks)")
    assert new_problems(tool, words, corrected=CORRECTION)


def test_a_correction_may_not_move_a_number_of_the_old_phrase(tool: ModuleType) -> None:
    moved_number = {"99 of its 127 minutes": ("99 of its 172 minutes", "a wrong one")}
    files = new_edited(tool, "docs/results.md", "99 of its 127 minutes", "99 of its 172 minutes")

    found = new_problems(tool, files, corrected=moved_number)

    assert any("with words that do not keep its numbers, in order" in text for text in found), found
    assert any("its numbers are on no line of README.md or docs/" in text for text in found), found


@pytest.mark.parametrize(
    ("phrase", "count"), [("a phrase no old line holds", 0), ("Cybench time", 2)], ids=["in-no-line", "in-two-lines"]
)
def test_a_corrected_phrase_must_be_in_exactly_one_old_line(tool: ModuleType, phrase: str, count: int) -> None:
    found = new_problems(tool, new_files(tool), corrected={phrase: ("another phrase", "stale")})

    assert any(f"which is in {count} line" in text and "not one" in text for text in found), found
