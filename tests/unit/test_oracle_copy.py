"""tests/oracle/: the Bash tools the package replaces, byte for byte as they are at ORACLE_COMMIT."""

import os
import re
import subprocess

import pytest

from tests.unit.oracle_shell import ORACLE

FILES = ("spark-llm.sh", "aider-polyglot.sh", "auth-proxy.py", "speedtest.py", "aider-subset-60.txt")


def test_the_oracle_holds_the_five_files_and_its_commit() -> None:
    assert sorted(path.name for path in ORACLE.iterdir()) == sorted([*FILES, "ORACLE_COMMIT"])
    assert re.fullmatch(r"[0-9a-f]{40}\n", (ORACLE / "ORACLE_COMMIT").read_text())


def test_the_scripts_keep_their_executable_bit() -> None:
    assert {name for name in FILES if os.access(ORACLE / name, os.X_OK)} == {"spark-llm.sh", "aider-polyglot.sh"}


@pytest.mark.parametrize("name", FILES)
def test_each_file_is_the_commits_blob(name: str) -> None:
    commit = (ORACLE / "ORACLE_COMMIT").read_text().strip()
    found = subprocess.run(["git", "-C", str(ORACLE), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True)
    if found.returncode != 0:
        pytest.skip(f"{commit} is not in this checkout")

    blob = subprocess.run(["git", "-C", str(ORACLE), "cat-file", "blob", f"{commit}:{name}"], capture_output=True)

    assert blob.returncode == 0
    assert blob.stdout == (ORACLE / name).read_bytes()
