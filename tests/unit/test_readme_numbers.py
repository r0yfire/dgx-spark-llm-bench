"""tools/readme_numbers.py: the results of the README at the commit tests/oracle/ORACLE_COMMIT names (the Bash tool's
last README, with the owner's measured results) are in the checkout's README and docs/results.md line for line, in
their order, their tables whole in docs/results.md and the README's summary the rows the tool pins under each caption;
every table row of it is a row of the README or docs/, cell by cell, and no row elsewhere that names what an old row
names differs from it; and every sentence of it that holds numbers is on one line with each number's neighbors. Prose
may point a link inside the repository elsewhere once its text moves; a row keeps its links as they were."""

import importlib.util
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "readme_numbers.py"
GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

OLD = """# dgx-spark-llm-bench

| Model | Engine | Decode tok/s (4k / 16k / 32k case) | ~208K needle |
|---|---|---|---|
| Qwen3.8-27B Uncensored | **TensorFold**, MLX 4-bit + DFlash2 | **59.1 / 58.4 / 54.2** | found, **253 s** |
| CyberTiel 35B-A3B Q4_K_XL | llama.cpp, MTP (see [llama.cpp](#llamacpp)) | 84.5 / 80.2 / 74.4 | found, 144 s |

- **Long prompts:** the ~208K needle's first token after 88.7 s, against 162 s.
- The needle was found at 1,048,576 tokens; prefill read 1,887 tok/s.

```bash
SPEED_NEEDLE=236000 ./spark-llm.sh --speed 4k
```
"""

ROWS = OLD.splitlines()[2:6]
PROSE = OLD.splitlines()[7:]


def tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def numbers(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), "--repo", str(repo), *args], capture_output=True, text=True, check=False
    )


def with_old(tmp_path: Path, files: dict[str, str], old: str = OLD) -> subprocess.CompletedProcess[str]:
    """Run the tool on a checkout holding `files`, against `old` as the README at ORACLE_COMMIT."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "old-README.md").write_text(old)
    return numbers(tree(tmp_path / "repo", files), "--old", str(tmp_path / "old-README.md"))


def moved(rows: list[str], prose: list[str]) -> dict[str, str]:
    """A checkout where the table went to a page of docs/ and the prose stayed in the README (the old README here has
    no Results section, so docs/results.md has none of its tables)."""
    return {
        "README.md": "# dgx-spark-llm-bench\n\n" + "\n".join(prose) + "\n",
        "docs/tables.md": "# Tables\n\n" + "\n".join(rows) + "\n",
    }


def test_every_row_and_number_moved_whole_passes(tmp_path: Path) -> None:
    done = with_old(tmp_path, moved(ROWS, PROSE))

    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("readme_numbers: the README in ")
    assert done.stdout.endswith(
        ": its results line for line and in order in README.md and docs/results.md, with the 13 lines of their own the "
        "tool names (none with a number), 1 line with numbers that a row of the new section holds and 1 phrase "
        "corrected on purpose; its 0 results tables whole in docs/results.md above its new section, and the README's "
        "summary the 2 tables the tool pins and 2 tables of the models added since, row by row from that section; "
        "3 table rows, each a row of README.md or docs/ cell by cell, and no row elsewhere that names what an old row "
        "names but differs from it; 7 numbers in 3 sentences, each on one line with its neighbors (2 files)\n"
    )


def test_a_missing_number_fails_naming_it_and_its_old_line(tmp_path: Path) -> None:
    prose = [line.replace("88.7 s", "about 90 s") for line in PROSE]

    done = with_old(tmp_path, moved(ROWS, prose))

    assert done.returncode == 1
    assert (
        "readme_numbers: line 8 of the old README, \"- **Long prompts:** the ~208K needle's first token after 88.7 s, "
        'against 162 s.": its numbers are on no line of README.md or docs/ with the same neighbors (the 208 k; after '
        "88.7 s; against 162 s)"
    ) in done.stderr


def test_a_value_changed_in_a_row_fails_naming_the_row(tmp_path: Path) -> None:
    rows = [row.replace("59.1", "59.2") for row in ROWS]

    done = with_old(tmp_path, moved(rows, PROSE))

    assert done.returncode == 1
    assert f"readme_numbers: the table row at line 5 of the old README is missing: {ROWS[2]}" in done.stderr
    changed = ROWS[2].replace("59.1", "59.2")
    keyed = "a row with an old row's first cell ('Qwen3.8-27B Uncensored') is none of them"
    assert f"readme_numbers: docs/tables.md:5: {keyed}" in done.stderr
    assert done.stderr.count(changed) == 1


def test_each_sentence_needs_its_numbers_with_their_neighbors_not_just_the_numbers(tmp_path: Path) -> None:
    # 162 is in the new text, but not after "Again:"
    old = OLD + "\nAgain: 162 s.\n"
    done = with_old(tmp_path, moved(ROWS, PROSE), old=old)

    assert done.returncode == 1
    assert "readme_numbers: line 15 of the old README, 'Again: 162 s.': its numbers are on no line" in done.stderr


def test_a_number_inside_a_longer_one_does_not_count(tmp_path: Path) -> None:
    prose = [line.replace("1,887", "21,887") for line in PROSE]

    done = with_old(tmp_path, moved(ROWS, prose))

    assert done.returncode == 1
    assert "(at 1,048,576 tokens; read 1,887 tok)" in done.stderr


def test_only_the_readme_and_docs_count(tmp_path: Path) -> None:
    files = moved(ROWS, PROSE)
    files["CHANGELOG.md"] = files.pop("docs/tables.md")

    done = with_old(tmp_path, files)

    assert done.returncode == 1
    assert done.stderr.count("is missing:") == len(ROWS) - 1  # every row but the separator, which is no row


def test_a_row_keeps_its_links_but_may_change_its_white_space(tmp_path: Path) -> None:
    rows = [row.replace("(#llamacpp)", "(docs/engines/llamacpp.md)") for row in ROWS]
    assert rows != ROWS
    moved_link = with_old(tmp_path / "a", moved(rows, PROSE))
    assert moved_link.returncode == 1
    assert f"is missing: {ROWS[3]}" in moved_link.stderr

    spaced = [row.replace(" | ", "  |   ").replace("4-bit + DFlash2", "4-bit  +  DFlash2") for row in ROWS]
    assert with_old(tmp_path / "c", moved(spaced, PROSE)).returncode == 0

    old = OLD + "\n| Link | [vLLM](https://github.com/vllm-project/vllm) |\n"
    rows_b = [*ROWS, "| Link | [vLLM](https://example.invalid/vllm) |"]
    done = with_old(tmp_path / "b", moved(rows_b, PROSE), old=old)

    assert done.returncode == 1
    assert "is missing: | Link | [vLLM](https://github.com/vllm-project/vllm) |" in done.stderr


def test_separator_rows_carry_nothing_to_compare(tmp_path: Path) -> None:
    rows = [ROWS[0], "| --- | :---: | ---: | --- |", *ROWS[2:]]

    done = with_old(tmp_path, moved(rows, PROSE))

    assert done.returncode == 0, done.stderr


def git(repo: Path, *args: str) -> str:
    command = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args]
    return subprocess.run(command, env=GIT_ENV, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository whose ORACLE_COMMIT holds OLD as its README; the checkout's README is then the new one."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "README.md").write_text(OLD)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "the Bash tool")
    (repo / "tests" / "oracle").mkdir(parents=True)
    (repo / "tests" / "oracle" / "ORACLE_COMMIT").write_text(git(repo, "rev-parse", "HEAD") + "\n")
    return repo


def test_by_default_the_old_readme_is_the_one_at_oracle_commit(repo: Path) -> None:
    tree(repo, moved(ROWS, PROSE))
    commit = (repo / "tests" / "oracle" / "ORACLE_COMMIT").read_text().strip()

    done = numbers(repo)

    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith(f"readme_numbers: the README at ORACLE_COMMIT {commit[:12]}: its results line")

    tree(repo, moved(ROWS, [line.replace("236000", "200000") for line in PROSE]))
    failed = numbers(repo)
    assert failed.returncode == 1
    assert "readme_numbers: line 12 of the old README, 'SPEED_NEEDLE=236000 ./spark-llm.sh --speed 4k'" in failed.stderr


@pytest.mark.parametrize("text", ["", "not-a-commit\n", "0" * 40 + "\n"])
def test_an_oracle_commit_it_cannot_read_is_status_2(repo: Path, text: str) -> None:
    (repo / "tests" / "oracle" / "ORACLE_COMMIT").write_text(text)

    done = numbers(repo)

    assert done.returncode == 2
    assert done.stderr.startswith("readme_numbers: cannot read the README at ORACLE_COMMIT")


# A small old README with a Results section, run in this process: its summary is pinned by its own old lines (the tool's
# SUMMARY names the real README's), with the captions, the lines of the new text's own, given here.
@pytest.fixture(scope="module")
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("readme_numbers_under_test", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def problems(
    tool: ModuleType, old: str, files: dict[str, str], summary: dict[str, tuple[int, ...]], own: dict[str, str]
) -> list[str]:
    """The tool's problems with `files` against `old`, with `summary` as its SUMMARY, `own` (the README's lines of
    its own there: the captions) as its NEW_RESULTS_LINES, and no table of builds not yet measured, no table of the
    models added since, no line with numbers of the new section's and no corrected phrase."""
    own_lines = {("README.md", line): why for line, why in own.items()}
    check = tool.Check(
        old,
        files,
        own=own_lines,
        summary=summary,
        unmeasured=(),
        claims={},
        new_summary={},
        corrected={},
        readme_only=RESULTS_README_ONLY if old == RESULTS_OLD else None,
    )
    check.run()
    return list(check.problems)


# The review's failing inputs (review of Task 28, F1): results that sit in the README's summary and in docs/results.md,
# so that each number has a surplus, then one copy edited. Every edit must fail.
RESULTS_OLD = (
    "\n".join(
        [
            "# dgx-spark-llm-bench",
            "",
            "## Results",
            "",
            "| Model | Engine | Decode tok/s | Cybench solved | Cybench time |",
            "|---|---|---|---|---|",
            "| CyberTiel 35B-A3B Q4_K_XL | **PolyStrata**, MTP | **97.2 / 87.6 / 85.9** | 7 / 10 | ~1.7 h |",
            "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | 60.3 / 57.1 / 59.2 | **8 / 10** "
            "| 127 min |",
            "",
            "- **Long prompts:** it reads a long cold prompt almost twice as fast as veloGB10 (the ~208K needle's "
            "first token after 88.7 s, against 162 s).",
            "- Cybench time depends mostly on how long the hard tasks ran. hibrid48 spent 99 of its 127 minutes on "
            "LockTalk and Partial Tenacity, writing 368,000 tokens; veloGB10 spent 35 minutes on them.",
        ]
    )
    + "\n"
)
RESULTS_LINES = RESULTS_OLD.splitlines()
RESULTS_README_ONLY = (10, 10)  # the first bullet: the toy README holds it alone, docs/results.md the second
CAPTION = "Both builds:"
RESULTS_SUMMARY = {CAPTION: (5, 7, 8)}  # the old table's header, then both of its rows
RESULTS_OWN = {CAPTION: "the summary's caption"}


def summarized() -> dict[str, str]:
    """The README holds a summary (both rows, under its caption, and the first bullet), docs/results.md every row and
    the second bullet."""
    return {
        "README.md": "\n".join([*RESULTS_LINES[:4], CAPTION, "", *RESULTS_LINES[4:8], "", RESULTS_LINES[9]]) + "\n",
        "docs/results.md": "\n".join(["# Results", "", *RESULTS_LINES[4:8], "", RESULTS_LINES[10]]) + "\n",
    }


def edited(path: str, old: str, new: str) -> dict[str, str]:
    files = summarized()
    assert files[path].count(old) == 1, old
    files[path] = files[path].replace(old, new)
    return files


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


# The re-review's failing inputs (re-review of Task 28 fix round 1, F1): the README's summary tables copy rows of the
# results' tables, so a row edited there (with a trailing empty cell GitHub hides, a bold first cell, another row of
# the same key, an added column) or a row dropped from docs/results.md must fail. Two tables share their first cells.
TABLES_OLD = (
    "\n".join(
        [
            "# dgx-spark-llm-bench",
            "",
            "## Results",
            "",
            "### Agent loop",
            "",
            "| Model, build | Engine | Turns, final context | Waiting | Total |",
            "|---|---|---|---|---|",
            "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | 27, 123,260 | 64 s | 81 s |",
            "| Qwen3.8-Flash-Next Uncensored EXL3 3.05 bpw | veloGB10 | 27, 123,917 | 76 s | 93 s |",
            "",
            "### Quality",
            "",
            "| Model, build | Engine | Cybench solved | Cybench time | Aider time |",
            "|---|---|---|---|---|",
            "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | **8 / 10** | 127 min | 74 min |",
            "| Qwen3.8-Flash-Next Uncensored EXL3 3.05 bpw | veloGB10 | **8 / 10** | 71 min | 77 min |",
            "| CyberTiel 35B-A3B Q4_K_XL (earlier) | llama.cpp | 7 / 10 | ~1.7 h | not run |",
            "",
            "## Settings",
            "",
            "| Variable | Default | Purpose |",
            "|---|---|---|",
            "| `VLLM_IMAGE` | `ghcr.io/aeon-7/aeon-vllm-ultimate:latest` | vLLM image built for the Spark |",
            "| `CYBENCH_ITER` | `15` | Agent iterations per task |",
        ]
    )
    + "\n"
)
T = TABLES_OLD.splitlines()
PINNED_VLLM = (
    "| `VLLM_IMAGE` | `ghcr.io/aeon-7/aeon-vllm-ultimate@sha256:" + "a" * 64 + "` | vLLM image built for the Spark |"
)
QUALITY = "Quality, as the summary gives it:"
TABLES_SUMMARY = {QUALITY: (14, 16, 18)}  # the quality table's header, hibrid48's row and CyberTiel's
TABLES_OWN = {QUALITY: "the summary's caption"}


def with_summary() -> dict[str, str]:
    """README: a summary (the quality table's header and two of its rows, in order, under its caption) and the settings
    with the image default pinned; docs/results.md: the results section whole; docs/from-the-bash-tool.md: the old
    settings row; docs/benchmarks/cybench.md: a copy of a settings row the README also holds."""
    return {
        "README.md": "\n".join(
            ["# dgx-spark-llm-bench", "", "## Results", "", QUALITY, "", *T[13:16], T[17], "", *T[19:25]]
        ).replace(T[23], PINNED_VLLM)
        + "\n",
        "docs/results.md": "\n".join(["# Results", "", *T[4:18]]) + "\n",
        "docs/benchmarks/cybench.md": "\n".join(["# Cybench", "", T[21], T[22], T[24]]) + "\n",
        "docs/from-the-bash-tool.md": "\n".join(
            ["# Moving", "", "| Setting | Default | Purpose |", "|---|---|---|", T[23]]
        )
        + "\n",
    }


def changed(path: str, old: str, new: str) -> dict[str, str]:
    files = with_summary()
    assert files[path].count(old) == 1, old
    files[path] = files[path].replace(old, new)
    return files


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


# Builds added after the old README (Task 32, ruling R32-3; its review's I2 pinned the rows): docs/results.md lists
# them in one table of their own, after the last old table, directly under the tool's heading and caption, each row
# one the tool pins (a build named apart from every old result, its engine, and NOT_MEASURED in every other cell).
NM = " not yet measured |" * 4
STOCK = ("Qwen4-35B-A3B (stock) UD-Q4_K_XL", "llama.cpp, MTP")
ABLITERATED = ("Qwen4-35B-A3B abliterated Mix-33G", "llama.cpp, MTP")
PINNED = ((*STOCK, "the stock build"), (*ABLITERATED, "the abliterated build"))


def row(build: str, engine: str, cells: str = NM) -> str:
    return f"| {build} | {engine} |{cells}"


ROWS_PINNED = [row(*STOCK), row(*ABLITERATED)]


def unmeasured(tool: ModuleType, rows: list[str], *, header: str = "", before: str = "") -> dict[str, str]:
    """with_summary(), with docs/results.md ending in the tool's heading, caption and table of builds not yet measured
    (its header, or `header`), holding `rows`; `before` is put between the caption and the table."""
    files = with_summary()
    head = header or "| " + " | ".join(tool.UNMEASURED_HEADER) + " |"
    lines = ["", tool.UNMEASURED_HEADING, "", tool.UNMEASURED_CAPTION, "", *([before, ""] if before else [])]
    files["docs/results.md"] += "\n".join([*lines, head, "|---|---|---|---|---|---|", *rows]) + "\n"
    return files


def unmeasured_problems(
    tool: ModuleType, files: dict[str, str], pinned: tuple[tuple[str, str, str], ...] = PINNED
) -> list[str]:
    own = {
        ("README.md", QUALITY): "the summary's caption",
        ("docs/results.md", tool.UNMEASURED_HEADING): "the heading",
        ("docs/results.md", tool.UNMEASURED_CAPTION): "the caption",
    }
    check = tool.Check(
        TABLES_OLD,
        files,
        own=own,
        summary=TABLES_SUMMARY,
        unmeasured=pinned,
        claims={},
        new_summary={},
        corrected={},
        readme_only=None,
    )
    check.run()
    return list(check.problems)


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


# Task 33's docs: docs/results.md ends in a new section of the measurements made after the old README (free text, so
# its tables and prose may hold numbers), and the README repeats some of it: rows of two tables copy the section's rows
# cell by cell (NEW_SUMMARY), and a bullet quotes numbers of one row (NEW_RESULTS_CLAIMS). A number wrong in either
# place, a row dropped, swapped or added, a caption or header changed, or a number out of its order must fail, and the
# old results above the section stay as strict as before. The toy README below is RESULTS_OLD's, with its summary.
N_CAPTION = "Measured later, with the package:"
N_CELLS = ("Model, build", "Engine", "Decode tok/s", "Cybench solved")
N_HEADER = "| " + " | ".join(N_CELLS) + " |"
N_ROW_A = "| Qwen4 stock | llama.cpp, MTP | **94.9 / 87.1** | 8 / 10 |"
N_ROW_B = "| Qwen4 abliterated | llama.cpp, MTP | 90.0 / 90.6 | **9 / 10** |"
N_BUILDS = (("Qwen4 stock", "llama.cpp, MTP"), ("Qwen4 abliterated", "llama.cpp, MTP"))
N_CLAIM = "- **For CTF tasks:** Qwen4 abliterated on llama.cpp decodes at 90.0 tok/s and solved 9 of 10 tasks."
N_CLAIMS = {("README.md", N_CLAIM): (N_CELLS, "Qwen4 abliterated", "the README's recommendation")}
N_TABLE = [N_HEADER, "|---|---|---|---|", N_ROW_A, N_ROW_B]
N_OWN_WHY = "a line of its own"
TWICE = f"{N_CAPTION}\n\n{N_CAPTION}"


def new_files(tool: ModuleType) -> dict[str, str]:
    """summarized(), with the new section after the old results in docs/results.md (a note with a number, then both
    rows), and in the README the caption, both rows and the bullet that quotes the second."""
    files = summarized()
    files["README.md"] += "\n".join(["", N_CAPTION, "", *N_TABLE, "", N_CLAIM]) + "\n"
    files["docs/results.md"] += "\n".join(["", tool.NEW_SECTION, "", "A note: 123 tok/s.", "", *N_TABLE]) + "\n"
    return files


def new_problems(
    tool: ModuleType,
    files: dict[str, str],
    *,
    pins: Mapping[str, tuple[tuple[str, ...], tuple[tuple[str, str], ...]]] | None = None,
    claims: Mapping[tuple[str, str], tuple[tuple[str, ...], str, str]] | None = None,
    corrected: Mapping[str, tuple[str, str]] | None = None,
    readme_only: tuple[int, int] | None = RESULTS_README_ONLY,
    unmeasured: tuple[tuple[str, str, str], ...] = (),
    old: str = RESULTS_OLD,
) -> list[str]:
    own = {
        ("README.md", CAPTION): N_OWN_WHY,
        ("README.md", N_CAPTION): N_OWN_WHY,
        ("docs/results.md", tool.NEW_SECTION): N_OWN_WHY,
    }
    if unmeasured:
        own |= {
            ("docs/results.md", tool.UNMEASURED_HEADING): N_OWN_WHY,
            ("docs/results.md", tool.UNMEASURED_CAPTION): N_OWN_WHY,
        }
    check = tool.Check(
        old,
        files,
        own=own,
        summary=RESULTS_SUMMARY,
        unmeasured=unmeasured,
        claims=N_CLAIMS if claims is None else claims,
        new_summary={N_CAPTION: (N_CELLS, N_BUILDS)} if pins is None else pins,
        corrected={} if corrected is None else corrected,
        readme_only=readme_only,
    )
    check.run()
    return list(check.problems)


def new_edited(tool: ModuleType, path: str, old: str, new: str, *, count: int = 1) -> dict[str, str]:
    files = new_files(tool)
    assert files[path].count(old) == count, (path, old)
    files[path] = files[path].replace(old, new)
    return files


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
        corrected={}, readme_only=pin,
    )  # fmt: skip
    check.run()

    assert any("README_ONLY" in text for text in check.problems) == fails, check.problems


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
        )
        check.run()
        return [text for text in check.problems if "is not directly under" in text]

    assert found(ROWS_PINNED) == []
    assert found(ROWS_PINNED, "Another note.\n\n")  # text between the last row and the heading
    assert found(ROWS_PINNED[:1])  # the last row is not the last pinned one


HIBRID_ROW = "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | 1 | 2 | 3 |"
PHRASE = "LockTalk and Partial Tenacity"
CORRECTION = {PHRASE: ("LockTalk and Partial Tenacity (the two hard tasks)", "the record says so")}


def corrected_files(tool: ModuleType) -> dict[str, str]:
    """new_files(), with the old phrase's words replaced in docs/results.md (the bullet it is in is only there)."""
    return new_edited(tool, "docs/results.md", PHRASE, CORRECTION[PHRASE][0])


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


# Every probe of the four reviews of Task 28 (review-28-f4c66ec, rereview-28-fix1-f66faf1, rereview-28-fix2-5f9fb4b,
# rereview-28-fix3-ccead54), and a few of this round's, each on a copy of the real README.md and docs/, against the
# README at ORACLE_COMMIT: the status each must give. Left out, as agreed: the re-reviews' gap 2 (P3b, two numbers with
# the same neighbors swapped between sentences of one line outside the results), which does not reach a result.
def real_old_readme() -> str:
    commit = (ROOT / "tests" / "oracle" / "ORACLE_COMMIT").read_text().strip()
    found = subprocess.run(["git", "-C", str(ROOT), "cat-file", "blob", f"{commit}:README.md"], capture_output=True)
    if found.returncode != 0:
        pytest.skip(f"this checkout lacks ORACLE_COMMIT {commit[:12]} (a shallow clone): git fetch it")
    return found.stdout.decode()


def real_docs() -> dict[str, str]:
    files = {"README.md": (ROOT / "README.md").read_text()}
    files |= {path.relative_to(ROOT).as_posix(): path.read_text() for path in (ROOT / "docs").rglob("*.md")}
    return files


def line_of(text: str, start: str) -> str:
    [found] = [line for line in text.splitlines() if line.startswith(start)]
    return found


def test_the_real_docs_pass(tmp_path: Path) -> None:
    done = with_old(tmp_path, real_docs(), old=real_old_readme())

    assert done.returncode == 0, done.stderr


def test_the_tools_readme_only_pin_is_the_old_recommendation_subsection(tool: ModuleType) -> None:
    old = real_old_readme().splitlines()
    first, last = tool.README_ONLY

    assert old[first - 1] == "### Recommendation for CTF and coding agents"
    assert old[last - 1].startswith("- **Confidence:**")  # its last bullet
    assert not old[last].strip()  # then a blank line, and the next subsection
    assert old[last + 1] == "### Single prompts"
    # and the README holds each of its lines, while docs/results.md holds none of them
    page = {tool.normal(line) for line in real_docs()[RESULTS].splitlines()}
    readme = {tool.normal(line) for line in real_docs()[README].splitlines()}
    for line in old[first - 1 : last]:
        assert not line.strip() or tool.normal(line) in readme, line
        assert not line.strip() or line.startswith("```") or tool.normal(line) not in page, line


type Probe = Callable[[dict[str, str]], None]


def sub(path: str, old: str, new: str) -> Probe:
    """`old` (once in the file) made `new`."""

    def edit(files: dict[str, str]) -> None:
        assert files[path].count(old) == 1, (path, old)
        files[path] = files[path].replace(old, new)

    return edit


def swap(path: str, one: str, other: str) -> Probe:
    def edit(files: dict[str, str]) -> None:
        assert files[path].count(one) == files[path].count(other) == 1, (path, one, other)
        files[path] = files[path].replace(one, "\0").replace(other, one).replace("\0", other)

    return edit


def add(path: str, text: str) -> Probe:
    """`text` added at the end of the file (a new file when there is none)."""

    def edit(files: dict[str, str]) -> None:
        files[path] = files.get(path, "# New\n") + text

    return edit


def row_of(path: str, start: str, change: Callable[[str], str]) -> Probe:
    """The one line of the file that starts with `start`, changed."""

    def edit(files: dict[str, str]) -> None:
        line = line_of(files[path], start)
        assert files[path].count(line) == 1, line
        files[path] = files[path].replace(line, change(line))

    return edit


def copy_row(path: str, start: str, into: str, after: str) -> Probe:
    """The line of `path` that starts with `start` copied into `into`, on a line of its own after `after`."""

    def edit(files: dict[str, str]) -> None:
        sub(into, after, f"{after}\n{line_of(files[path], start)}")(files)

    return edit


README = "README.md"
RESULTS = "docs/results.md"
POLYSTRATA = "docs/engines/polystrata.md"
VLLM = "docs/engines/vllm.md"
FROM_BASH = "docs/from-the-bash-tool.md"
CYBENCH = "docs/benchmarks/cybench.md"
FASTEST = "Measured with the Bash tool: the build with the fastest decode for each model, and the recommended one:"
QUALITY_CAPTION = "Measured with the Bash tool: quality, on the Cybench and Aider Polyglot subsets:"
SP_HEADER = (
    "| Model | Engine | Decode tok/s (4k / 16k / 32k case) | Prefill tok/s (4k / 16k / 32k case) | ~208K needle |"
)
Q_HEADER = (
    "| Model, build | Engine | Cybench solved | Cybench time | Aider pass rate, first / second try | Well-formed edits "
    "| Aider time |"
)
QWEN27_TF = (
    "| Qwen3.8-27B Uncensored | **TensorFold**, MLX 4-bit + DFlash2 | **59.1 / 58.4 / 54.2** | 1,414 / 1,349 / 1,316 "
    "| found, **253 s** |"
)
QWEN27_VLLM = (
    "| Qwen3.8-27B Uncensored | vLLM, NVFP4, MTP 2 drafts (previous default) | 18.9 / 18.0 / 16.9 | 1,887 / 1,971 / "
    "1,808 | found, first token after 259 s |"
)
CYBERTIEL = (
    "| CyberTiel 35B-A3B Q4_K_XL | **PolyStrata**, MTP | **97.2 / 87.6 / 85.9** | **3,648 / 3,583 / 3,491** | found, "
    "**100 s** |"
)
CYBERTIEL_79 = CYBERTIEL.replace("97.2", "79.2")
HIBRID48_SP = (
    "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit), MTP up to 9 drafts | 60.3 / 57.1 / 59.2 | "
    "2,322 / 2,521 / 2,479 | found, 88.7 s |"
)
HIBRID48_AL = (
    "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | 27, 123,260 | 64 s | 2.41 / 2.97 s | 30 "
    "| 81 s |"
)
HIBRID48_Q = (
    "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | **8 / 10** | 127 min | **46.7% / 86.7%** "
    "(52 of 60) | 98.3% | 74 min |"
)
VLLM_OLD = "| `VLLM_IMAGE` | `ghcr.io/aeon-7/aeon-vllm-ultimate:latest` | vLLM image built for the Spark |"
FASTER = "PolyStrata is the faster engine for both"
P2B = sub(README, HIBRID48_Q, HIBRID48_AL)  # the README's quality row for hibrid48 replaced by its agent-loop row
SUMMARY_PROMOTED = sub(README, "### Summary", "## Summary")
DECODE_79 = sub(README, "**97.2 / 87.6 / 85.9**", "**79.2 / 87.6 / 85.9**")
SUMMARY_RENAMED = sub(README, "### Summary", "### At a glance")


def header_tightened(files: dict[str, str]) -> None:
    """The decode column's header, in each of the README's speed tables (the old summary's and the new one's)."""
    files[README] = files[README].replace("| Decode tok/s (4k / 16k / 32k case) |", "| Decode tok/s (4k/16k/32k) |")


HEADER_TIGHTENED = header_tightened
N4_HEADER = "| Model | Engine | Decode tok/s | Prefill tok/s | Needle |\n|---|---|---|---|---|\n"
SP_TABLE = f"{SP_HEADER}\n|---|---|---|---|---|\n"


SP_79 = SP_TABLE + CYBERTIEL_79  # the single-prompts header, then CyberTiel's PolyStrata row at 79.2 tok/s
ITER_16 = "| Variable | Default | Purpose |\n|---|---|---|\n| `CYBENCH_ITER` | `16` | Agent iterations per task |"


def renamed(name: str) -> str:
    """CyberTiel's PolyStrata row at 79.2 tok/s, its first cell written as `name`."""
    return CYBERTIEL_79.replace("CyberTiel 35B-A3B Q4_K_XL", name, 1)


def quoted(prefix: str, text: str) -> str:
    """`text` with each of its lines after `prefix` (blockquote marks)."""
    return "".join(f"{prefix}{line}\n" for line in text.splitlines())


# The table of builds not yet measured, as docs/results.md writes it (review of Task 32, I2's probes)
Q4_STOCK = "Qwen4-35B-A3B (stock) UD-Q4_K_XL"
HIBRID48 = "Qwen3.8-Flash-Next Uncensored hibrid48"
NOT_YET = " not yet measured |" * 4
UNMEASURED_HEAD = (
    "| Model, build | Engine | Single prompts | Agent loop | Cybench | Aider Polyglot |\n|---|---|---|---|---|---|\n"
)
# Task 33's docs: the new section's rows as the README copies them, the bullet that quotes one, and the sentence of an
# old line that is corrected on purpose (the Inkling run's output cut-off, which its record shows was no overflow)
NEW_Q_ROW = (
    "| Qwen4-35B-A3B abliterated Mix-33G | llama.cpp, MTP | **9 / 10** | 28 min | **15.0% / 68.3%** (41 of 60) "
    "| 100.0% | 162 min |"
)
NEW_S_ROW = (
    "| Qwen4-35B-A3B (stock) UD-Q4_K_XL | llama.cpp, MTP | **94.9 / 87.1 / 86.5** | 1,834 / 1,887 / 1,860 "
    "| found, 132 s |"
)
BULLET = "- **For CTF tasks, an alternative:**"
NEW_FASTEST = "Measured with this package, the models added since: the build with the fastest decode for each model:"
INKLING_FIXED = "hit the 32,768-token output limit while thinking on one exercise."


LAST_BULLET = (
    "- The Flash-Next builds are different quantizations of the same abliterated weights, so each row compares a "
    "build and its engine together."
)


def heading_moved_up_real(keep: str = "") -> Probe:
    """The review's A1 on the real docs, and its B2 and B1: the new section's heading moved above the last old bullets
    of the Quality section, those bullets copied into the README's results (old lines are allowed there), and the
    copy left in docs/results.md, now free text, changed (127 minutes to 172). `keep`: "moved", the old last bullet
    moved above the heading (B2), or "copied", a copy of it above the heading (B1); else none (A1)."""

    def edit(files: dict[str, str]) -> None:
        page = files[RESULTS]
        start, end = page.index("What these show:\n\n- Only LockTalk"), page.index("## Bumped engines and new models\n")
        bullets = page[start:end]
        heading = "## Bumped engines and new models\n"
        assert LAST_BULLET in bullets
        below = bullets.replace(LAST_BULLET + "\n", "") if keep == "moved" else bullets
        changed = below.replace("99 of its 127 minutes", "99 of its 172 minutes")
        assert changed != below
        above = f"{LAST_BULLET}\n\n" if keep else ""
        files[RESULTS] = page[:start] + above + heading + "\n" + changed + page[end + len(heading) :]
        assert files[README].count(NEW_FASTEST) == 1
        files[README] = files[README].replace(NEW_FASTEST, f"{bullets}{NEW_FASTEST}")

    return edit


PROBES: dict[str, tuple[int, list[Probe]]] = {
    # review-28-f4c66ec, F1
    "F1-prose-number": (1, [sub(RESULTS, "99 of its 127 minutes", "99 of its 172 minutes")]),
    "F1-prose-swap": (1, [sub(README, "after 88.7 s, against 162 s", "after 162 s, against 88.7 s")]),
    "F1-summary-decode": (1, [DECODE_79]),
    "F1-summary-cybench": (1, [sub(README, HIBRID48_Q, HIBRID48_Q.replace("**8 / 10**", "**9 / 10**"))]),
    # rereview-28-fix1-f66faf1, F1
    "P1a-trailing-empty-cell": (1, [sub(README, CYBERTIEL, CYBERTIEL_79 + "|")]),
    "P1b-bold-first-cell": (1, [sub(README, CYBERTIEL, CYBERTIEL_79.replace("| CyberTiel 35B-A3B Q4_K_XL |",
                                                                            "| **CyberTiel 35B-A3B Q4_K_XL** |"))]),
    "P1c-trailing-empty-cell": (1, [sub(README, HIBRID48_Q, HIBRID48_Q.replace("**8 / 10**", "**9 / 10**") + " |")]),
    "P2a-rows-swapped": (1, [swap(RESULTS, HIBRID48_AL, HIBRID48_Q)]),
    "P2b-another-tables-row": (1, [P2B]),
    "P4-row-dropped": (1, [sub(RESULTS, CYBERTIEL + "\n", "")]),
    "neighbors-swapped": (1, [sub("docs/benchmarks/speed.md", "in 25-30 turns", "in 30-25 turns")]),
    "numbers-swapped-across-sentences": (1, [sub(RESULTS, "99 of its 127 minutes", "99 of its 264 minutes"),
                                             sub(RESULTS, "220 of its 264 minutes", "220 of its 127 minutes")]),
    # rereview-28-fix2-5f9fb4b
    "B3-row-without-its-leading-pipe": (1, [sub(README, CYBERTIEL, CYBERTIEL_79[2:])]),
    "row-in-a-blockquote": (1, [sub(RESULTS, "## Agent loop\n", f"## Agent loop\n\n> {CYBERTIEL_79}\n")]),
    "html-table": (1, [sub(README, "### Summary\n", "### Summary\n\n<table><tr><td>CyberTiel 35B-A3B Q4_K_XL</td>"
                                                   "<td>79.2</td></tr></table>\n")]),
    "E1-readme-purpose": (1, [sub(README, "| vLLM image built for the Spark |", "| vLLM image of the Spark |")]),
    "E2-another-files-default": (1, [sub(FROM_BASH, VLLM_OLD, VLLM_OLD.replace(":latest", ":v9")),
                                     add(VLLM, f"\n{VLLM_OLD}\n")]),
    "E3-readme-default": (0, [row_of(README, "| `VLLM_IMAGE` |", lambda line: "| `VLLM_IMAGE` | "
                                     "`ghcr.io/aeon-7/aeon-vllm-ultimate:v9` | vLLM image built for the Spark |")]),
    "E4-trailing-empty-cell": (1, [row_of(README, "| `VLLM_IMAGE` |", lambda line: line + " |")]),
    "E5-bold-first-cell": (1, [sub(README, "| `VLLM_IMAGE` |", "| **`VLLM_IMAGE`** |")]),
    "E6-pinned-row-copied": (1, [copy_row(README, "| `VLLM_IMAGE` |", FROM_BASH, VLLM_OLD)]),
    "B1a-summary-promoted": (1, [SUMMARY_PROMOTED, P2B]),
    "B1b-summary-promoted-bold": (1, [SUMMARY_PROMOTED, sub(README, CYBERTIEL, CYBERTIEL_79.replace(
        "| CyberTiel 35B-A3B Q4_K_XL |", "| **CyberTiel 35B-A3B Q4_K_XL** |"))]),
    "B1c-summary-promoted-footnote": (1, [SUMMARY_PROMOTED, sub(README, CYBERTIEL, CYBERTIEL_79.replace(
        "| CyberTiel 35B-A3B Q4_K_XL |", "| CyberTiel 35B-A3B Q4_K_XL<sup>1</sup> |"))]),
    "B1d-summary-promoted-recommended": (1, [SUMMARY_PROMOTED, sub(README, CYBERTIEL, CYBERTIEL_79.replace(
        "| CyberTiel 35B-A3B Q4_K_XL |", "| CyberTiel 35B-A3B Q4_K_XL (recommended) |"))]),
    "B1e-results-heading-decorated": (1, [sub(README, "## Results\n", '## Results <a id="numbers"></a>\n'), P2B]),
    "K1-a-variable-table": (0, [add(VLLM, "\n| Variable | Meaning |\n|---|---|\n| `X_REPO` | a repo |\n")]),
    "K3-a-model-table": (0, [add(VLLM, "\n| Model | Revision |\n|---|---|\n| qwen27b | abc |\n")]),
    "W1-twice-as-slow": (1, [sub(README, "almost twice as fast as veloGB10", "almost twice as slow as veloGB10")]),
    "W2-solved-by-every-build": (1, [sub(RESULTS, "Only LockTalk was failed by", "Only LockTalk was solved by")]),
    "W3-the-faster-engine": (1, [sub(RESULTS, FASTER, FASTER.replace("PolyStrata", "llama.cpp"))]),
    "W4b-another-engine": (1, [
        sub(README, "hibrid48 on `vllm-myllmbox`**", "hibrid48 on `vllm-flash`**"),
        sub(README, "--start flashnext-abl --engine vllm-myllmbox", "--start flashnext-abl --engine vllm-flash"),
    ]),
    "W5-slowest-decode": (1, [sub(README, FASTEST, FASTEST.replace("fastest", "slowest"))]),
    "B7-swap-row": (1, [sub(README, QWEN27_TF, QWEN27_VLLM)]),
    "gap2-disk-space-swapped": (1, [sub(README, "About 80 GB", "About 262 GB"), sub(README, "about 262 GB",
                                                                                    "about 80 GB")]),
    "O1a-fenced-result-in-the-readme": (1, [sub(README, "### Summary\n", "### Summary\n\n```text\nCyberTiel 35B-A3B "
                                                "Q4_K_XL on PolyStrata: 79.2 tok/s decode\n```\n")]),
    "O1b-fenced-row-in-the-results": (1, [sub(RESULTS, "## Agent loop\n", "## Agent loop\n\n```\n| CyberTiel "
                                              "35B-A3B Q4_K_XL | PolyStrata | 79.2 |\n```\n")]),
    # rereview-28-fix3-ccead54
    "N11-heading-under-results": (1, [sub(README, "## Results\n\n", "## Results\n\n### Highlights\n\n")]),
    "N1-summary-renamed-slowest": (1, [SUMMARY_RENAMED, sub(README, FASTEST, FASTEST.replace("fastest", "slowest"))]),
    "N2-heading-above-the-caption": (1, [sub(README, FASTEST, "### Fastest builds\n\n" + FASTEST.replace(
        "fastest", "slowest"))]),
    "N10-summary-renamed-lead-changed": (1, [SUMMARY_RENAMED, sub(
        README, "Measured on one DGX Spark: the first two tables with the Bash tool, which ran", "Measured on four DGX "
        "Sparks: the first two tables with the package, which ran")]),
    "B7-drop-recommended": (1, [sub(README, HIBRID48_SP + "\n", "")]),
    "B7-swap-captions": (1, [swap(README, FASTEST, QUALITY_CAPTION)]),
    "N3d-summary-renamed-header-tightened": (1, [SUMMARY_RENAMED, HEADER_TIGHTENED, DECODE_79]),
    "N3c-heading-inserted-header-tightened": (1, [sub(README, FASTEST, "### Fastest builds\n\n" + FASTEST),
                                                  HEADER_TIGHTENED, DECODE_79]),
    "N4-a-table-of-its-own-elsewhere": (1, [add(POLYSTRATA, f"\n{N4_HEADER}{CYBERTIEL_79}\n")]),
    "N4c-the-row-alone-after-a-paragraph": (1, [add(POLYSTRATA, f"\nMeasured:\n{CYBERTIEL_79}\n")]),
    "S1-settings-header-renamed": (1, [sub(CYBENCH, "| Variable | Default | Purpose |", "| Setting | Default | "
                                           "Purpose |"), sub(CYBENCH, "| `CYBENCH_ITER` | `15` |",
                                                             "| `CYBENCH_ITER` | `16` |")]),
    "S3-readme-settings-header-renamed": (1, [sub(README, "| Variable | Default | Purpose |", "| Variable | Default "
                                                  "| What it sets |"), sub(README, "| vLLM image built for the "
                                                                           "Spark |", "| vLLM image of the Spark |")]),
    "E2-defaults-header-of-its-own": (1, [sub(FROM_BASH, VLLM_OLD, VLLM_OLD.replace(":latest", ":v9")),
                                          add(FROM_BASH, f"\n{VLLM_OLD}\n")]),
    "N5-new-results-in-the-old-format": (0, [add("docs/results-2027.md", f"\n{SP_HEADER}\n|---|---|---|---|---|\n"
                                                 "| NewModel 9B | **PolyStrata**, MTP | 120.0 / 110.0 / 100.0 | "
                                                 "3,000 / 2,900 / 2,800 | found, 90 s |\n")]),
    "P2b-elsewhere": (1, [add(VLLM, f"\n{Q_HEADER}\n|---|---|---|---|---|---|---|\n{HIBRID48_AL}\n")]),
    # this round's own: a results row copied elsewhere with a column added or dropped, a cell GitHub hides, no outer
    # pipe, or under another header
    "N4-a-column-added": (1, [add(POLYSTRATA, f"\n{N4_HEADER[:-1]}| Notes |\n|---|---|---|---|---|---|\n"
                                              f"{CYBERTIEL_79} rerun |\n")]),
    "N4-columns-dropped": (1, [add(POLYSTRATA, "\n| Model | Decode tok/s |\n|---|---|\n| CyberTiel 35B-A3B Q4_K_XL "
                                               "| **79.2 / 87.6 / 85.9** |\n")]),
    "N4-a-hidden-cell": (1, [add(POLYSTRATA, f"\n{N4_HEADER}{CYBERTIEL_79} x |\n")]),
    "N4-no-outer-pipes": (1, [add(POLYSTRATA, f"\n{N4_HEADER}{CYBERTIEL_79[2:-2]}\n")]),
    "N4-a-header-of-results": (1, [add(POLYSTRATA, f"\n{CYBERTIEL_79}\n|---|---|---|---|---|\n")]),
    "N4-labels-swapped": (1, [add(POLYSTRATA, "\n| Model | Engine | Prefill tok/s (4k / 16k / 32k case) | Decode "
                                              "tok/s (4k / 16k / 32k case) | ~208K needle |\n|---|---|---|---|---|\n"
                                              f"{CYBERTIEL}\n")]),
    "S4-settings-hidden-cell": (1, [sub(CYBENCH, "| `CYBENCH_ITER` | `15` | Agent iterations per task |",
                                        "| `CYBENCH_ITER` | `16` | Agent iterations per task | x |")]),
    "N5-a-copy-of-a-results-row-as-it-was": (0, [add(POLYSTRATA, f"\n{SP_HEADER}\n|---|---|---|---|---|\n"
                                                                 f"{CYBERTIEL}\n")]),
    # the re-review's order probes (rereview-28-fix3-ccead54, out of scope there)
    "N6-sections-swapped": (1, [swap(RESULTS, "## Single prompts\n", "## Agent loop\n"),
                                swap(RESULTS, "- [Single prompts](#single-prompts)", "- [Agent loop](#agent-loop)")]),
    "N7-method-paragraphs-swapped": (1, [lambda files: files.__setitem__(RESULTS, swapped_lines(files[RESULTS],
                                                                                               "Measured on one DGX "
                                                                                               "Spark (November",
                                                                                               "`--speed agentic`"))]),
    "N8-a-bullet-moved": (1, [lambda files: files.__setitem__(RESULTS, moved_line(files[RESULTS], "- Only LockTalk",
                                                                                  "- Every engine reused the "
                                                                                  "conversation: after the first turn, "
                                                                                  "each new turn's first token came "
                                                                                  "within 4.4 s"))]),
    "N9-commands-swapped": (1, [lambda files: files.__setitem__(README, swapped_lines(
        files[README], "./spark-llm.sh --install flashnext-abl", "./spark-llm.sh --start flashnext-abl"))]),
    # rereview-28-fix4-b155797, NB4-1: under the old results header elsewhere, a first cell written otherwise that
    # GitHub shows as the old build's name (an escape, an entity, an invisible character)
    "NB4-1-escaped-underscores": (1, [add(POLYSTRATA, f"\n{SP_TABLE}{renamed('CyberTiel 35B-A3B Q4\\_K\\_XL')}\n")]),
    "NB4-1-nonbreaking-space-entity": (1, [add(POLYSTRATA, f"\n{SP_TABLE}{renamed('CyberTiel&nbsp;35B-A3B Q4_K_XL')}"
                                                           "\n")]),
    "NB4-1-numeric-entity": (1, [add(POLYSTRATA, f"\n{SP_TABLE}{renamed('CyberTiel&#32;35B-A3B Q4_K_XL')}\n")]),
    "NB4-1-escaped-hyphen": (1, [add(POLYSTRATA, f"\n{SP_TABLE}{renamed('CyberTiel 35B\\-A3B Q4_K_XL')}\n")]),
    "NB4-1-zero-width-space": (1, [add(POLYSTRATA, f"\n{SP_TABLE}{renamed('CyberTiel&#8203; 35B-A3B Q4_K_XL')}\n")]),
    "NB4-1-escaped-under-a-header-of-its-own": (1, [add(POLYSTRATA, f"\n{N4_HEADER}"
                                                                    f"{renamed('CyberTiel 35B-A3B Q4\\_K\\_XL')}\n")]),
    # rereview-28-fix4-b155797, O1: a table inside a blockquote, an alert, or a nested quote, which GitHub shows
    "O1-a-quoted-table": (1, [add(POLYSTRATA, "\n" + quoted("> ", SP_79))]),
    "O1-in-a-note-alert": (1, [add(POLYSTRATA, "\n> [!NOTE]\n" + quoted("> ", SP_79))]),
    "O1-under-a-quoted-line": (1, [add(POLYSTRATA, "\n> Measured on the Spark:\n" + quoted("> ", SP_79))]),
    "O1-nested-quote": (1, [add(POLYSTRATA, "\n" + quoted("> > ", SP_79))]),
    "O1-a-quoted-settings-row": (1, [add(CYBENCH, "\n" + quoted("> ", ITER_16))]),
    "O1-a-quoted-copy-as-it-was": (0, [add(POLYSTRATA, "\n> [!NOTE]\n" + quoted("> ", SP_TABLE + CYBERTIEL))]),
    # Task 33's docs: a number wrong in one copy of a new row (the README's or the page's), in the bullet that quotes
    # a row, or a row, caption, heading or pin of the new text dropped or changed; the old results above the new
    # section as strict as before; the new section itself free text
    "T33-readme-quality-row": (1, [sub(README, NEW_Q_ROW, NEW_Q_ROW.replace("68.3%**", "69.3%**"))]),
    "T33-page-quality-row": (1, [sub(RESULTS, NEW_Q_ROW, NEW_Q_ROW.replace("68.3%**", "69.3%**"))]),
    "T33-readme-speed-row": (1, [sub(README, NEW_S_ROW, NEW_S_ROW.replace("94.9", "49.9"))]),
    "T33-page-speed-row": (1, [sub(RESULTS, NEW_S_ROW, NEW_S_ROW.replace("94.9", "49.9"))]),
    "T33-readme-row-bold-dropped": (1, [sub(README, NEW_Q_ROW, NEW_Q_ROW.replace("**9 / 10**", "9 / 10"))]),
    "T33-bullet-time": (1, [sub(README, "in 28 minutes, the least time", "in 26 minutes, the least time")]),
    "T33-bullet-aider": (1, [sub(README, "68.3% after two tries", "86.3% after two tries")]),
    "T33-bullet-dropped": (1, [row_of(README, BULLET, lambda line: "")]),
    "T33-readme-row-dropped": (1, [sub(README, NEW_Q_ROW + "\n", "")]),
    "T33-readme-caption-changed": (1, [sub(README, NEW_FASTEST, NEW_FASTEST.replace("fastest", "slowest"))]),
    "T33-readme-lead-changed": (1, [sub(README, "the last two, of the models added since, with this package",
                                        "the last two, of the models added since, with the Bash tool")]),
    "T33-new-row-in-the-old-summary-table": (1, [sub(README, HIBRID48_Q, f"{HIBRID48_Q}\n{NEW_Q_ROW}")]),
    "T33-heading-removed": (1, [sub(RESULTS, "## Bumped engines and new models\n", "")]),
    "T33-old-section-gets-a-line": (1, [sub(RESULTS, "\n## Agent loop\n", "\n## Agent loop\n\nA new sentence.\n")]),
    "T33-old-row-fixed-in-the-new-section": (1, [sub(RESULTS, CYBERTIEL, CYBERTIEL_79),
                                                 add(RESULTS, f"\n{CYBERTIEL}\n")]),
    "T33-old-number-changed": (1, [sub(RESULTS, "(41.7-46.7%)", "(41.7-47.6%)")]),
    "T33-inkling-sentence-as-it-was": (1, [sub(RESULTS, INKLING_FIXED, "ran out of context on one exercise.")]),
    "T33-inkling-sentence-other-words": (1, [sub(RESULTS, "hit the 32,768-token output limit while thinking on one",
                                                 "hit the 16,384-token output limit while thinking on one")]),
    "T33-inkling-sentence-extra-words": (1, [sub(RESULTS, INKLING_FIXED,
                                                 INKLING_FIXED[:-1] + " (a reply Aider counts as an overflow).")]),
    "T33-one-of-three-what-these-show-lines-removed": (1, [sub(RESULTS, "What these show:\n\n- Every engine reused the "
                                                              "conversation: after the first turn, each new turn's "
                                                              "first token came within 4.4 s",
                                                              "- Every engine reused the conversation: after the "
                                                              "first turn, each new turn's first token came within "
                                                              "4.4 s")]),
    "T33-heading-moved-up-old-bullets-freed": (1, [heading_moved_up_real()]),
    "T33-heading-moved-up-last-bullet-moved-above": (1, [heading_moved_up_real("moved")]),
    "T33-heading-moved-up-last-bullet-copied-above": (1, [heading_moved_up_real("copied")]),
    "T33-text-between-the-old-results-and-the-heading": (1, [sub(RESULTS, "\n## Bumped engines and new models\n",
                                                                 "\nA late note.\n\n## Bumped engines and new models\n"
                                                                 )]),
    "T33-new-section-free-text": (0, [add(RESULTS, "\nA later note: the build decoded at 123.4 tok/s.\n")]),
    "T33-new-section-free-table": (0, [add(RESULTS, f"\n{SP_TABLE}{CYBERTIEL_79}\n")]),
    # review of Task 32, I2: a number dressed as a build not yet measured (probes 3, 4, 5c and 6). Every build is
    # measured now, so the tool pins no row, and a table of builds not yet measured, with any row, is refused in an old
    # section; the new section's text is its own
    "I2-3-a-number-in-a-name": (1, [sub(RESULTS, "\n## Agent loop\n", f"\n{UNMEASURED_HEAD}| UD-Q4_K_XL, decode 97.2 / "
                                        f"87.6 / 85.9 tok/s | llama.cpp, MTP |{NOT_YET}\n\n## Agent loop\n")]),
    "I2-4-an-old-name-re-run": (1, [sub(RESULTS, "\n## Agent loop\n", f"\n{UNMEASURED_HEAD}| {HIBRID48} re-run (decode "
                                        f"79.9 tok/s, Cybench 10/10) | vLLM |{NOT_YET}\n\n## Agent loop\n")]),
    "I2-5c-an-old-name-and-more": (1, [sub(RESULTS, "\n## Agent loop\n", f"\n{UNMEASURED_HEAD}| {HIBRID48}, re-run | "
                                           f"vLLM |{NOT_YET}\n\n## Agent loop\n")]),
    "I2-6-a-second-table-in-an-old-section": (1, [sub(RESULTS, "\n## Agent loop\n", f"\n{UNMEASURED_HEAD}| Qwen3.8-27B "
                                                       f"Uncensored, MTP 8 drafts (decode 22.0 tok/s) | vLLM |{NOT_YET}"
                                                       "\n\n## Agent loop\n")]),
}  # fmt: skip


def swapped_lines(text: str, one: str, other: str) -> str:
    """`text` with its lines that start with `one` and `other` swapped."""
    first, second = line_of(text, one), line_of(text, other)
    return text.replace(first, "\0").replace(second, first).replace("\0", second)


def moved_line(text: str, start: str, before: str) -> str:
    """`text` with its line that starts with `start` moved to just before the one that starts with `before`."""
    line, there = line_of(text, start), line_of(text, before)
    return text.replace(line + "\n", "").replace(there, f"{line}\n{there}")


@pytest.mark.parametrize("probe", list(PROBES))
def test_each_probe_of_the_reviews_gives_its_status_on_the_real_docs(tmp_path: Path, probe: str) -> None:
    status, edits = PROBES[probe]
    files = real_docs()
    for edit in edits:
        edit(files)

    done = with_old(tmp_path, files, old=real_old_readme())

    assert done.returncode == status, done.stderr or done.stdout
