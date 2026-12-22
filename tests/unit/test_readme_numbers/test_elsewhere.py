"""The checks of the rest of README.md and docs/, called in this process on small old READMEs: a row that names what
an old row names is that row, as GitHub shows it (formatting, escapes, entities and quotes aside), but for
CHANGED_ROWS."""

from types import ModuleType

import pytest

from tests.unit.test_readme_numbers.helpers import (
    PINNED_VLLM,
    TABLES_OLD,
    TABLES_OWN,
    TABLES_SUMMARY,
    T,
    changed,
    problems,
    quoted,
    with_summary,
)


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        (
            "README.md",
            "| vLLM image built for the Spark |",
            "| vLLM image of the Spark |",
        ),  # the purpose, not the default
        ("docs/from-the-bash-tool.md", T[23], PINNED_VLLM),  # the exception is the README's row only
    ],
    ids=["readme-purpose", "another-file"],
)
def test_the_image_default_exception_is_the_readmes_default_cell_only(
    tool: ModuleType, path: str, old: str, new: str
) -> None:
    files = changed(path, old, new)
    if path != "README.md":
        files["docs/from-the-bash-tool.md"] += f"\n{T[23]}\n"  # the old row is still somewhere

    found = problems(tool, TABLES_OLD, files, TABLES_SUMMARY, TABLES_OWN)

    assert any(f"{path}:" in text and "('VLLM_IMAGE') is none of them" in text for text in found), found


@pytest.mark.parametrize(
    "new",
    [
        "| **`CYBENCH_ITER`** | `16` | Agent iterations per task |",  # the first cell bolded
        "| CYBENCH_ITER | `16` | Agent iterations per task |",  # its code marks dropped
        "| `CYBENCH_ITER` | `16` | Agent iterations per task | |",  # a hidden empty cell
        "| `CYBENCH_ITER` | `16` | Agent iterations per task | hidden |",  # past the header's cells: GitHub hides it
    ],
    ids=["bold", "plain", "trailing-cell", "hidden-cell"],
)
def test_a_copy_of_a_row_elsewhere_changed_behind_a_formatting_change_fails(tool: ModuleType, new: str) -> None:
    # The README keeps the old row, so the copy's change is found by its first cell and width, formatting aside
    found = problems(tool, TABLES_OLD, changed("docs/benchmarks/cybench.md", T[24], new), TABLES_SUMMARY, TABLES_OWN)

    assert any(
        text.startswith("docs/benchmarks/cybench.md:5: a row with an old row's first cell ('CYBENCH_ITER')")
        for text in found
    ), found


# The round-4 re-review's NB4-1 and O1: a results row elsewhere is held as GitHub shows it, whatever escapes, entities
# or invisible characters spell its first cell, and inside a blockquote, an alert or a nested quote too.
HIBRID48 = "Qwen3.8-Flash-Next Uncensored hibrid48"
ELSEWHERE = {  # (a line before the table, each table line's prefix, the first cell)
    "escaped-hyphens": ("", "", HIBRID48.replace("-", "\\-")),
    "nonbreaking-space-entity": ("", "", HIBRID48.replace(" ", "&nbsp;", 1)),
    "numeric-entity": ("", "", HIBRID48.replace(" ", "&#32;", 1)),
    "zero-width-space": ("", "", HIBRID48.replace(" ", "&#8203; ", 1)),
    "quoted": ("", "> ", HIBRID48),
    "in-an-alert": ("> [!NOTE]\n", "> ", HIBRID48),
    "nested-quote": ("", "> > ", HIBRID48),
}


def page(before: str, prefix: str, row: str) -> str:
    return "# Page\n\n" + before + quoted(prefix, "\n".join([T[13], T[14], row]))


@pytest.mark.parametrize("case", list(ELSEWHERE))
def test_a_results_row_elsewhere_is_held_as_github_shows_it(tool: ModuleType, case: str) -> None:
    before, prefix, name = ELSEWHERE[case]
    files = with_summary()
    files["docs/engines/vllm.md"] = page(
        before, prefix, T[15].replace(HIBRID48, name).replace("**8 / 10**", "**9 / 10**")
    )

    found = problems(tool, TABLES_OLD, files, TABLES_SUMMARY, TABLES_OWN)

    assert any(text.startswith("docs/engines/vllm.md:") and "is none of their rows" in text for text in found), found


def test_a_quoted_copy_of_a_results_row_as_it_was_passes(tool: ModuleType) -> None:
    files = with_summary()
    files["docs/engines/vllm.md"] = page("> [!NOTE]\n", "> ", T[15])

    assert problems(tool, TABLES_OLD, files, TABLES_SUMMARY, TABLES_OWN) == []
