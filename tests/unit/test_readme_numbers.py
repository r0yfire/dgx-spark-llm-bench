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
from collections.abc import Callable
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
        ": its results line for line and in order in README.md and docs/results.md, with the 12 lines of their own the "
        "tool names (none with a number); its 0 results tables whole in docs/results.md, and the README's summary the "
        "2 tables the tool pins; 3 table rows, each a row of README.md or docs/ cell by cell, and no row elsewhere "
        "that names what an old row names but differs from it; 7 numbers in 3 sentences, each on one line with its "
        "neighbors (2 files)\n"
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
    its own there: the captions) as its NEW_RESULTS_LINES, and no table of builds not yet measured."""
    own_lines = {("README.md", line): why for line, why in own.items()}
    check = tool.Check(old, files, own=own_lines, summary=summary, unmeasured=())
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
    check = tool.Check(TABLES_OLD, files, own=own, summary=TABLES_SUMMARY, unmeasured=pinned)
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
    for line in (tool.UNMEASURED_HEADING, tool.UNMEASURED_CAPTION):
        assert ("docs/results.md", line) in tool.NEW_RESULTS_LINES
    assert tool.UNMEASURED_ROWS and all(len(pin) == 3 and pin[2] for pin in tool.UNMEASURED_ROWS)  # each its reason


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
FASTEST = "The build with the fastest decode for each model, and the recommended one:"
QUALITY_CAPTION = "Quality, on the Cybench and Aider Polyglot subsets:"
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
HEADER_TIGHTENED = sub(README, "| Decode tok/s (4k / 16k / 32k case) |", "| Decode tok/s (4k/16k/32k) |")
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
        README, "Measured on one DGX Spark with the Bash tool, which ran", "Measured on four DGX Sparks with the "
        "package, which ran")]),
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
                                                                                  "- Every engine reused"))]),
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
    # review of Task 32, I2: a number dressed as a build not yet measured (probes 3, 4, 5c and 6)
    "I2-3-a-number-in-a-pinned-name": (1, [row_of(RESULTS, f"| {Q4_STOCK} |", lambda line: line.replace(
        Q4_STOCK, "UD-Q4_K_XL, decode 97.2 / 87.6 / 85.9 tok/s"))]),
    "I2-4-an-old-name-re-run": (1, [add(RESULTS, f"| {HIBRID48} re-run (decode 79.9 tok/s, Cybench 10/10) | vLLM |"
                                                 f"{NOT_YET}\n")]),
    "I2-5c-an-old-name-and-more": (1, [add(RESULTS, f"| {HIBRID48}, re-run | vLLM |{NOT_YET}\n")]),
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
