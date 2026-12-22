"""TerminalConsole against bash's own read, confirm and say."""

import os
import pty
import subprocess

import pytest

from spark_llm.adapters import TerminalConsole
from tests.integration.test_adapters import BASH, ORACLE_DIR, PYTHON
from tests.unit.test_allowlists import oracle_function

ASK = """
from spark_llm.adapters import TerminalConsole
console = TerminalConsole(yes=False)
try:
    while True:
        print("reply=[" + console.ask("> ") + "]", flush=True)
except EOFError:
    print("eof", flush=True)
"""
BASH_ASK = 'while read -r -p "> " c; do echo "reply=[$c]"; done; echo eof'

CONFIRM = """
import sys
from spark_llm.adapters import TerminalConsole
console = TerminalConsole(yes=sys.argv[1] == "1")
for _ in range(2):
    print("T" if console.confirm("Go?") else "F", flush=True)
print("rest=[" + sys.stdin.read().rstrip("\\n") + "]")
"""


def bash_confirm() -> str:
    loop = 'for i in 1 2; do if confirm "Go?"; then echo T; else echo F; fi; done; echo "rest=[$(cat)]"'
    return f"YES=$1\n{oracle_function('confirm')}\n{loop}"


def both(python: str, bash: str, typed: bytes, *args: str) -> tuple[subprocess.CompletedProcess[bytes], ...]:
    runs = ([PYTHON, "-c", python, *args], [BASH, "-c", bash, "_", *args])
    return tuple(subprocess.run(argv, input=typed, capture_output=True, cwd=ORACLE_DIR, timeout=30) for argv in runs)


@pytest.mark.parametrize("typed", [b"4\n", b" \t4 \t\n", b"a\\b  c\n", b"4", b"", b"a\nb\n", b"\n\nx\n", b"\tq"])
def test_ask_reads_as_read_r_p_does(typed: bytes) -> None:
    ours, oracle = both(ASK, BASH_ASK, typed)

    assert (ours.stdout, ours.stderr) == (oracle.stdout, oracle.stderr)  # no prompt: stdin is not a terminal


@pytest.mark.parametrize(
    ("typed", "yes"),
    [
        *[(typed, "0") for typed in (b"y\nn\n", b" Y \nyes\n", b"y", b"", b"\ty\t\nY", b"n\ny\nrest\n")],
        (b"n\nn\nrest\n", "1"),  # --yes: True at once, nothing read
    ],
)
def test_confirm_answers_as_the_oracle_confirm_does(typed: bytes, yes: str) -> None:
    ours, oracle = both(CONFIRM, bash_confirm(), typed, yes)

    assert (ours.stdout, ours.stderr) == (oracle.stdout, oracle.stderr)


def test_ask_leaves_the_rest_of_the_input_to_the_next_reader() -> None:
    python = ASK.replace("while True:", "for _ in range(1):") + "import subprocess; subprocess.run(['cat'])\n"
    ours, oracle = both(python, 'read -r -p "> " c; echo "reply=[$c]"; cat', b"a\nb\nc\n")

    assert ours.stdout == oracle.stdout == b"reply=[a]\nb\nc\n"


def with_a_terminal(argv: list[str], typed: bytes) -> bytes:
    """stderr of `argv` run with a terminal as its stdin."""
    controller, terminal = pty.openpty()
    try:
        process = subprocess.Popen(
            argv, stdin=terminal, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=ORACLE_DIR
        )
        os.write(controller, typed)
        _, err = process.communicate(timeout=30)
    finally:
        os.close(terminal)
        os.close(controller)
    return err


def test_prompt_goes_to_stderr_when_stdin_is_a_terminal() -> None:
    typed = b"4\n\x04"  # a line, then end of input (^D)

    ours = with_a_terminal([PYTHON, "-c", ASK], typed)
    oracle = with_a_terminal([BASH, "-c", BASH_ASK], typed)

    assert ours == oracle == b"> > "


def test_say_info_warn_print_as_bash_does(capsys: pytest.CaptureFixture[str]) -> None:
    console = TerminalConsole(yes=False)
    oracle = subprocess.run(
        [BASH, "-c", f'{oracle_function("say")}\nsay "Stopping llm-qwen"'], capture_output=True, text=True, check=True
    )

    console.say("Stopping llm-qwen")
    console.info("  no models installed")
    console.warn("careful")

    assert capsys.readouterr() == (oracle.stdout + "  no models installed\n", "careful\n")
    assert TerminalConsole(yes=True).confirm("Proceed?") is True  # at once: nothing printed, nothing read
    assert capsys.readouterr() == ("", "")


def test_say_err_prints_as_bash_say_to_stderr_does(capsys: pytest.CaptureFixture[str]) -> None:
    # `say "Exporting $m's tokenizer for PolyStrata" >&2` (spark-llm.sh 506)
    console = TerminalConsole(yes=False)
    oracle = subprocess.run(
        [BASH, "-c", f'{oracle_function("say")}\nsay "Exporting x\'s tokenizer" >&2'],
        capture_output=True,
        text=True,
        check=True,
    )

    console.say_err("Exporting x's tokenizer")

    assert capsys.readouterr() == (oracle.stdout, oracle.stderr)
    assert oracle.stdout == ""
