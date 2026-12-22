"""The unit tier's bash-comparison cases of core.shellwords and core.strata_server.printed (tests/unit/shell_cases.py),
run against /bin/bash: on the Spark, where the gate runs this tier, that is the oracle's bash 5.2, where the unit
tier only ever runs the Mac's 3.2 (checkpoint 4, F3; review of Task 20, N1). Plus the words only bash 5.2 or later
globs as the package does (DOT_WORDS: globskipdots). Each case works in its own temporary folder and reads nothing
else."""

import subprocess
from pathlib import Path

import pytest

from tests.unit import shell_cases

BASH = "/bin/bash"


def bash_version() -> tuple[int, int]:
    found = subprocess.run([BASH, "-c", 'echo "${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"'], capture_output=True,
                           text=True, check=True, timeout=10)  # fmt: skip
    major, minor = found.stdout.split()
    return int(major), int(minor)


@pytest.mark.parametrize("text", shell_cases.WORDS)
def test_shell_words_split_and_glob_as_this_bash_does(text: str, tmp_path: Path) -> None:
    shell_cases.check_split_and_glob(text, tmp_path, BASH)


@pytest.mark.parametrize("text", shell_cases.DOT_WORDS)
def test_shell_words_skip_dot_and_dot_dot_as_bash_5_2_does(text: str, tmp_path: Path) -> None:
    if bash_version() < (5, 2):
        pytest.skip(f"{BASH} is older than 5.2: its glob names . and .. (no globskipdots)")
    shell_cases.check_split_and_glob(text, tmp_path, BASH)


@pytest.mark.parametrize("pattern", shell_cases.ABSOLUTE)
def test_shell_words_keep_an_absolute_words_slashes_as_this_bash_does(pattern: str, tmp_path: Path) -> None:
    shell_cases.check_absolute(pattern, tmp_path, BASH)


def test_shell_words_up_from_a_sub_folder_as_this_bash_does(tmp_path: Path) -> None:
    shell_cases.check_up_from_a_sub_folder(tmp_path, BASH)


@pytest.mark.parametrize("text", shell_cases.UNREADABLE)
def test_shell_words_under_an_unreadable_folder_as_this_bash_does(text: str, tmp_path: Path) -> None:
    shell_cases.check_unreadable(text, tmp_path, BASH)


def test_shell_words_in_a_removed_folder_as_this_bash_does(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shell_cases.check_removed_folder(tmp_path, BASH, monkeypatch)


@pytest.mark.parametrize("case", list(shell_cases.PRINTED))
def test_printed_is_what_this_bashs_command_substitution_gives(case: str, tmp_path: Path) -> None:
    shell_cases.check_printed(case, tmp_path, BASH)
