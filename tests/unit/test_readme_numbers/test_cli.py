"""The tool run as a program, on small checkouts: every table row and every number of the old README is in README.md
or docs/, cell by cell and with each number's neighbors, a row keeps its links, and by default the old README is the
one at ORACLE_COMMIT."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.test_readme_numbers.helpers import (
    GIT_ENV,
    OLD,
    TOOL,
    numbers,
    tree,
    with_old,
)

ROWS = OLD.splitlines()[2:6]
PROSE = OLD.splitlines()[7:]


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
        "summary the 2 tables the tool pins and 2 tables of the models added since, row by row from that section, and "
        "the published values of that section's 2 comparison tables those of the old rows they name; 3 table rows, "
        "each a row of README.md or docs/ cell by cell, and no row elsewhere that names what an old row names but "
        "differs from it; 7 numbers in 3 sentences, each on one line with its neighbors (2 files)\n"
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


def test_a_file_in_its_folder_named_like_a_standard_module_is_never_imported(tmp_path: Path) -> None:
    # Run as a folder (`python -I tools/readme_numbers`), Python puts the folder first on sys.path even under -I: the
    # tool takes it off before it imports anything, so an untracked re.py there cannot replace the standard one
    copy = tmp_path / "tools" / "readme_numbers"
    shutil.copytree(TOOL, copy, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("re", "argparse", "subprocess", "pathlib", "html", "unicodedata", "collections"):
        (copy / f"{name}.py").write_text(f"raise SystemExit('the planted {name}.py ran')\n")
    repo = tree(tmp_path / "repo", moved(ROWS, PROSE))
    (tmp_path / "old-README.md").write_text(OLD)

    done = subprocess.run(
        [sys.executable, "-I", str(copy), "--repo", str(repo), "--old", str(tmp_path / "old-README.md")],
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("readme_numbers: the README in ")
