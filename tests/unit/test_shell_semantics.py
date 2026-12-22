"""The shell semantics the benchmarks share from core (review of Task 22, F3): how the oracle's `$(...)`, `sed` and
`while read` take a program's output as lines, how an unquoted expansion splits into words, how test(1) reads an
integer, and the last line of the traceback the oracle's python3 programs die with. One helper each in
core.shellwords, and no benchmark or engine keeps a copy; the benchmarks' own shared pieces (`>>`, the result
folders' time stamp, the /models probe's time limit, the checkout's scripts) are in benchmarks._shared (checkpoint 5,
F9; review of Task 23, F4)."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

import spark_llm
from spark_llm.benchmarks import _shared
from spark_llm.core import shellwords
from spark_llm.core.shellwords import bash_integer, lines, traceback_last_line, words
from tests.fakes import MemoryFiles
from tests.unit.oracle_shell import run_bash

BENCHMARKS = Path(spark_llm.__file__).parent / "benchmarks"
ENGINES = Path(spark_llm.__file__).parent / "engines"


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


# Programs that die as the oracle's python3 programs do, each with the error the package meets at the same point
DYING = {
    "a JSON object that is not one": ("import json; json.loads('[1,')", "__import__('json').loads('[1,')"),
    "a missing file": ("open('/nonexistent/x/run.json')", "open('/nonexistent/x/run.json')"),
    "a bad int": ("int('2x')", "int('2x')"),
    "no message": ("raise KeyboardInterrupt", None),
    "a non-UTF-8 byte": ("b'caf\\xe9'.decode()", "b'caf\\xe9'.decode()"),
}


@pytest.mark.parametrize("case", list(DYING))
def test_the_traceback_last_line_is_what_python3_prints(case: str) -> None:
    program, expression = DYING[case]
    died = subprocess.run([sys.executable, "-I", "-c", program], capture_output=True, text=True, check=False)
    error: BaseException
    try:
        if expression is None:
            raise KeyboardInterrupt
        eval(expression)  # a fixed expression of this test
    except BaseException as caught:  # every kind the table names
        error = caught
    assert died.returncode != 0
    assert traceback_last_line(error) == died.stderr.rstrip("\n").splitlines()[-1]


def test_no_benchmark_or_engine_keeps_its_own_copy_of_a_shared_piece() -> None:
    # `>>` as read and write (Aider's and Cybench's _append), the time stamp of a result folder, the /models probe's
    # time limit, the checkout's scripts (`HERE.parents[3]`): one of each, in benchmarks._shared. The traceback's last
    # line (Aider's _last_line, Cybench's and the myllmbox recipe's `type(error).__name__`): core.shellwords only.
    traceback = r"def _last_line\(|type\(error\)\.__name__|__qualname__"
    copies = re.compile(rf"def _?append\(|STAMP_FORMAT = |MODELS_TIMEOUT_S = 10|parents\[3\]|{traceback}")
    for path in sorted(BENCHMARKS.rglob("*.py")):
        if path.name == "speedtest.py" or path == Path(_shared.__file__):
            continue
        assert copies.search(path.read_text()) is None, path
    for path in sorted(ENGINES.rglob("*.py")):
        assert re.search(traceback, path.read_text()) is None, path


def test_append_adds_to_a_file_as_the_shells_append_does() -> None:
    files = MemoryFiles()
    files.add_dir(Path("/run"))

    _shared.append(files, Path("/run/elapsed_s"), "1880\n")
    _shared.append(files, Path("/run/elapsed_s"), "12\n")

    assert files.read_text(Path("/run/elapsed_s")) == "1880\n12\n"


def test_the_checkout_scripts_are_found_beside_the_package_in_a_checkout() -> None:
    files = MemoryFiles()
    root = Path(spark_llm.__file__).resolve().parents[2]
    assert root == _shared.CHECKOUT
    assert _shared.checkout_script(files, "aider-polyglot.sh") is None  # an installed copy without the checkout
    files.add_file(root / "aider-polyglot.sh", "#!/bin/bash\n")
    assert _shared.checkout_script(files, "aider-polyglot.sh") == root / "aider-polyglot.sh"
