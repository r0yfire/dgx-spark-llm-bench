"""FakeConsole: every line recorded, prompts answered from a script."""

import pytest

from tests.fakes import ConsoleLine, FakeConsole

UNSCRIPTED = pytest.fail.Exception  # what a strict fake raises: a test failure, never caught by `except Exception`


def test_fake_console_records_every_call() -> None:
    console = FakeConsole()
    console.script_ask("Level [1-4]: ", "4")
    console.script_confirm("Proceed with cleanup level 'all'? This cannot be undone.", True)

    console.say("Stopping llm-qwen")
    console.info("  no models installed")
    console.warn("careful")
    level = console.ask("Level [1-4]: ")
    proceed = console.confirm("Proceed with cleanup level 'all'? This cannot be undone.")

    assert (level, proceed) == ("4", True)
    assert console.lines == [
        ConsoleLine("say", "Stopping llm-qwen"),
        ConsoleLine("info", "  no models installed"),
        ConsoleLine("warn", "careful"),
        ConsoleLine("ask", "Level [1-4]: "),
        ConsoleLine("confirm", "Proceed with cleanup level 'all'? This cannot be undone."),
    ]
    assert console.texts("say", "info") == ["Stopping llm-qwen", "  no models installed"]
    assert console.unused() == []


def test_fake_console_unscripted_prompt_fails() -> None:
    console = FakeConsole()

    with pytest.raises(UNSCRIPTED, match=r"unscripted confirm: 'Delete it\?'"):
        console.confirm("Delete it?")
    with pytest.raises(UNSCRIPTED, match="unscripted ask: '> '"):
        console.ask("> ")


def test_fake_console_prompt_must_match_the_script() -> None:
    console = FakeConsole()
    console.script_confirm("Delete the weights?", False)

    with pytest.raises(UNSCRIPTED, match=r"'Delete everything\?'.*'Delete the weights\?'"):
        console.confirm("Delete everything?")
    with pytest.raises(UNSCRIPTED, match="ask"):
        console.ask("Delete the weights?")  # the script holds a confirm, not an ask


def test_fake_console_yes_confirms_without_a_script() -> None:
    console = FakeConsole(yes=True)
    console.script_confirm("Unused?", False)

    assert console.confirm("Delete it?") is True
    assert console.lines == [ConsoleLine("confirm", "Delete it?")]
    assert console.unused() == [ConsoleLine("confirm", "Unused?")]


def test_fake_console_ask_can_meet_the_end_of_input() -> None:
    console = FakeConsole()
    console.script_ask("> ", None)

    with pytest.raises(EOFError):
        console.ask("> ")
    assert console.lines == [ConsoleLine("ask", "> ")]


def test_fake_console_trims_a_reply_as_read_does() -> None:
    # read -r -p with the default IFS: leading and trailing spaces and tabs go, the rest of the line stays as typed.
    console = FakeConsole()
    console.script_ask("Level [1-4]: ", " \t4 \t")
    console.script_ask("> ", "  a\\b  c ")

    assert console.ask("Level [1-4]: ") == "4"
    assert console.ask("> ") == "a\\b  c"
    with pytest.raises(ValueError, match="newline"):
        console.script_ask("> ", "4\n")  # a reply is one line


def test_fake_console_records_a_bold_line_on_stderr_apart() -> None:
    # `say ... >&2` (spark-llm.sh 506): the bold line of a function whose stdout is its result.
    console = FakeConsole()

    console.say("Stopping llm-qwen")
    console.say_err("Exporting cybertiel's tokenizer for PolyStrata")

    assert console.lines == [
        ConsoleLine("say", "Stopping llm-qwen"),
        ConsoleLine("say_err", "Exporting cybertiel's tokenizer for PolyStrata"),
    ]
    assert console.texts("say") == ["Stopping llm-qwen"]
