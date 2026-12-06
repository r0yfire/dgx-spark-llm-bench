"""The shell semantics the benchmarks share from core (review of Task 22, F3): how the oracle's `$(...)`, `sed` and
`while read` take a program's output as lines, how an unquoted expansion splits into words, and how test(1) reads an
integer. One helper each in core.shellwords, and no benchmark keeps a copy."""

import re
from pathlib import Path

import pytest

import spark_llm
from spark_llm.core import shellwords
from spark_llm.core.shellwords import bash_integer, lines, words
from tests.unit.oracle_shell import run_bash

BENCHMARKS = Path(spark_llm.__file__).parent / "benchmarks"


@pytest.mark.parametrize(
    ("text", "expected"),
    [("", []), ("a\n", ["a"]), ("a\nb", ["a", "b"]), ("a\n\nb\n", ["a", "", "b"]), ("\n", [""]), ("a\n\n", ["a", ""])],
)
def test_lines_are_what_sed_reads(text: str, expected: list[str]) -> None:
    done = run_bash('printf "%s" "$T" | while IFS= read -r l || [ -n "$l" ]; do printf "<%s>" "$l"; done', {"T": text})

    assert lines(text) == expected
    assert "".join(f"<{line}>" for line in expected) == done.stdout


@pytest.mark.parametrize("text", ["", "a b", "  a\t\tb \n c\n", "\n\n", "x*  [y]"])
def test_words_are_an_unquoted_expansions_without_globbing(text: str) -> None:
    done = run_bash('set -f; for w in $T; do printf "<%s>" "$w"; done', {"T": text})

    assert "".join(f"<{word}>" for word in words(text)) == done.stdout


@pytest.mark.parametrize(
    "text", ["0", "7", " 12", "+3", "-4", "12 ", "\t9\t", "007", "9223372036854775807", "9223372036854775808",
             "-9223372036854775808", "99999999999999999999", "abc", "7x", "", "1 2", "0x10", "٣"],
)  # fmt: skip
def test_bash_integer_reads_as_test_does(text: str) -> None:
    done = run_bash('if [ "$T" -eq 0 ] 2>/dev/null; then echo zero; elif [ "$T" -gt 0 ] 2>/dev/null; then echo pos;'
                    ' elif [ "$T" -lt 0 ] 2>/dev/null; then echo neg; else echo none; fi', {"T": text})  # fmt: skip
    number = bash_integer(text)

    shown = "none" if number is None else "zero" if number == 0 else "pos" if number > 0 else "neg"
    assert shown == done.stdout.strip(), text


def test_no_benchmark_keeps_its_own_copy_of_a_shell_helper() -> None:
    # Cybench's _lines, _words and _bash_count, and speed's bash_integer, were copies of these (and Cybench's LAN
    # address lookup repeated core.serving's `hostname -I`): each now comes from core, one helper for every caller
    copies = re.compile(
        r"def (_lines|_words)\(text: str\)|def (_bash_count|bash_integer|_?lan_address)\(|_INT64|\"hostname\", \"-I\""
    )
    for path in sorted(BENCHMARKS.rglob("*.py")):
        if path.name == "speedtest.py":
            continue
        assert copies.search(path.read_text()) is None, path
    assert shellwords.bash_integer is bash_integer
