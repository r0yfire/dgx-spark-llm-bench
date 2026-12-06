"""tools/readme_numbers.py: every table row and every number of the README at the commit tests/oracle/ORACLE_COMMIT
names (the Bash tool's last README, with the owner's results) appears, at least as often, in the README and docs/ of
the checkout. A link inside the repository may point elsewhere once its text moves (its target is not compared); a
link to another site, every cell and every number must be as they were."""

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
        ": 3 table rows and 26 numbers (22 distinct), each found at least as often in README.md and docs/ (2 files)\n"
    )


def test_a_missing_number_fails_naming_it_and_its_old_line(tmp_path: Path) -> None:
    prose = [line.replace("88.7 s", "about 90 s") for line in PROSE]

    done = with_old(tmp_path, moved(ROWS, prose))

    assert done.returncode == 1
    assert "readme_numbers: 88.7 appears 1 time in the old README (line 8) and 0 times in README.md and docs/" in (
        done.stderr
    )


def test_a_value_changed_in_a_row_fails_naming_the_row(tmp_path: Path) -> None:
    rows = [row.replace("59.1", "59.2") for row in ROWS]

    done = with_old(tmp_path, moved(rows, PROSE))

    assert done.returncode == 1
    assert f"readme_numbers: the table row at line 5 of the old README is missing: {ROWS[2]}" in done.stderr
    assert "readme_numbers: 59.1 appears 1 time" in done.stderr


def test_a_number_must_appear_as_often_as_before(tmp_path: Path) -> None:
    old = OLD + "\nAgain: 162 s.\n"
    done = with_old(tmp_path, moved(ROWS, PROSE), old=old)

    assert done.returncode == 1
    assert "readme_numbers: 162 appears 2 times in the old README (lines 8, 15) and 1 time in README.md and docs/" in (
        done.stderr
    )


def test_a_number_inside_a_longer_one_does_not_count(tmp_path: Path) -> None:
    prose = [line.replace("1,887", "21,887") for line in PROSE]

    done = with_old(tmp_path, moved(ROWS, prose))

    assert done.returncode == 1
    assert "readme_numbers: 1,887 appears 1 time" in done.stderr


def test_only_the_readme_and_docs_count(tmp_path: Path) -> None:
    files = moved(ROWS, PROSE)
    files["CHANGELOG.md"] = files.pop("docs/results.md")

    done = with_old(tmp_path, files)

    assert done.returncode == 1
    assert done.stderr.count("is missing:") == len(ROWS) - 1  # every row but the separator, which is no row


def test_a_link_inside_the_repository_may_point_elsewhere_but_not_a_link_to_another_site(tmp_path: Path) -> None:
    rows = [row.replace("(#llamacpp)", "(docs/engines/llamacpp.md)") for row in ROWS]
    assert rows != ROWS
    assert with_old(tmp_path / "a", moved(rows, PROSE)).returncode == 0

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
    assert "readme_numbers: 236000 appears 1 time in the old README (line 12)" in failed.stderr


@pytest.mark.parametrize("text", ["", "not-a-commit\n", "0" * 40 + "\n"])
def test_an_oracle_commit_it_cannot_read_is_status_2(repo: Path, text: str) -> None:
    (repo / "tests" / "oracle" / "ORACLE_COMMIT").write_text(text)

    done = numbers(repo)

    assert done.returncode == 2
    assert done.stderr.startswith("readme_numbers: cannot read the README at ORACLE_COMMIT")
