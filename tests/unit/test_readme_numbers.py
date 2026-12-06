"""tools/readme_numbers.py: every table row of the README at the commit tests/oracle/ORACLE_COMMIT names (the Bash
tool's last README, with the owner's results) is a row of the checkout's README or docs/, cell by cell, and no row
there keyed like an old one differs from it; every sentence of it that holds numbers is on one line with each number's
neighbors; and every line with a number in the results (README's `## Results`, docs/results.md) is an old results
line. Prose may point a link inside the repository elsewhere once its text moves; a row keeps its links as they were."""

import os
import subprocess
import sys
from pathlib import Path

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
    """A checkout where the table went to docs/results.md and the prose stayed in the README."""
    return {
        "README.md": "# dgx-spark-llm-bench\n\n" + "\n".join(prose) + "\n",
        "docs/results.md": "# Results\n\n" + "\n".join(rows) + "\n",
    }


def test_every_row_and_number_moved_whole_passes(tmp_path: Path) -> None:
    done = with_old(tmp_path, moved(ROWS, PROSE))

    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("readme_numbers: the README in ")
    assert done.stdout.endswith(
        ": 3 table rows, each a row of README.md or docs/ cell by cell, and no row there keyed like one changed (0 on "
        "purpose); 7 numbers in 3 sentences, each on one line with its neighbors; every line with a number in the "
        "results an old one (2 files)\n"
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
    keyed = "a row keyed like the old README's ('Qwen3.8-27B Uncensored') is none of them"
    assert f"readme_numbers: docs/results.md:5: {keyed}: {changed}" in done.stderr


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
    files["CHANGELOG.md"] = files.pop("docs/results.md")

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
    assert done.stdout.startswith(f"readme_numbers: the README at ORACLE_COMMIT {commit[:12]}: 3 table rows")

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


def summarized() -> dict[str, str]:
    """The README holds a summary (both rows and the first bullet), docs/results.md every row and the second bullet."""
    return {
        "README.md": "\n".join([*RESULTS_LINES[:8], "", RESULTS_LINES[9]]) + "\n",
        "docs/results.md": "\n".join(["# Results", "", *RESULTS_LINES[4:8], "", RESULTS_LINES[10]]) + "\n",
    }


def edited(path: str, old: str, new: str) -> dict[str, str]:
    files = summarized()
    assert files[path].count(old) == 1, old
    files[path] = files[path].replace(old, new)
    return files


def test_the_summary_as_written_passes(tmp_path: Path) -> None:
    done = with_old(tmp_path, summarized(), old=RESULTS_OLD)

    assert done.returncode == 0, done.stderr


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
def test_a_result_edited_where_a_copy_of_it_survives_fails(tmp_path: Path, path: str, old: str, new: str) -> None:
    done = with_old(tmp_path, edited(path, old, new), old=RESULTS_OLD)

    assert done.returncode == 1, done.stdout
