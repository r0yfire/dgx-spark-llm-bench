"""The .gitignore keeps a state folder at the top of the checkout out of git, but not package or test folders that
share its folder names, such as src/spark_llm/models/ and tests/fixtures/cybench/.
"""

import os
import shutil
import subprocess
from pathlib import Path

GITIGNORE = Path(__file__).resolve().parents[2] / ".gitignore"
STATE_FOLDERS = ["models", "venv", "cybench", "results", "logs"]

# Keep the user's git configuration (a global excludes file) out of the check.
GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def ignored(repo: Path, paths: list[str]) -> set[str]:
    """The paths the repository's .gitignore ignores, checked in a fresh repository so this works in any copy."""
    subprocess.run(["git", "init", "-q"], cwd=repo, env=GIT_ENV, check=True)
    shutil.copy(GITIGNORE, repo / ".gitignore")
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", *paths], cwd=repo, env=GIT_ENV, capture_output=True, text=True
    )
    assert result.returncode in (0, 1), result.stderr  # 0: some ignored, 1: none ignored
    return set(result.stdout.splitlines())


def test_state_folders_at_the_top_stay_ignored(tmp_path: Path) -> None:
    paths = [f"{name}/x" for name in STATE_FOLDERS] + [".venv/x", "src/spark_llm/__pycache__/cli.pyc", ".api_key"]
    assert ignored(tmp_path, paths) == set(paths)


def test_package_and_test_folders_with_state_folder_names_are_not_ignored(tmp_path: Path) -> None:
    paths = [
        "src/spark_llm/models/10-qwen27b.toml",
        "src/spark_llm/benchmarks/cybench/plugin.py",
        "tests/fixtures/cybench/x",
        "tests/fixtures/cybench-results/x",
        *(f"src/spark_llm/{name}/x" for name in STATE_FOLDERS),
        *(f"tests/fixtures/{name}/x" for name in STATE_FOLDERS),
    ]
    assert ignored(tmp_path, paths) == set()
