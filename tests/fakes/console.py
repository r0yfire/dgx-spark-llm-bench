"""FakeConsole: the Console port, recording every line and answering prompts from a script."""

from dataclasses import dataclass
from typing import Literal

import pytest

# "out" and "err": what a program the run lets write to the terminal wrote there (FakeCommands with a console), raw.
type ConsoleKind = Literal["say", "say_err", "info", "warn", "confirm", "ask", "out", "err"]


@dataclass(frozen=True)
class ConsoleLine:
    kind: ConsoleKind
    text: str


@dataclass(frozen=True)
class _Prompt:
    kind: Literal["confirm", "ask"]
    text: str
    answer: bool | str | None  # confirm: bool; ask: the reply, or None for the end of input


class FakeConsole:
    """Records every line and prompt. Prompts are answered from a script, in order, and each scripted answer names
    the question it answers; a prompt the script does not expect next fails the test. With `yes`, as with `--yes`,
    every confirm is True without a script. A scripted reply is the line as typed: `ask` returns it with leading and
    trailing spaces and tabs removed, as `read -r` does."""

    def __init__(self, *, yes: bool = False) -> None:
        self.lines: list[ConsoleLine] = []
        self._yes = yes
        self._script: list[_Prompt] = []

    def script_confirm(self, question: str, answer: bool) -> None:
        self._script.append(_Prompt("confirm", question, answer))

    def script_ask(self, prompt: str, reply: str | None) -> None:
        """`reply` None: the input ends there (ask raises EOFError), as it does after a last line without a newline."""
        if reply is not None and "\n" in reply:
            raise ValueError("a scripted reply is one line, without its newline")
        self._script.append(_Prompt("ask", prompt, reply))

    def texts(self, *kinds: ConsoleKind) -> list[str]:
        return [line.text for line in self.lines if line.kind in kinds]

    def unused(self) -> list[ConsoleLine]:
        return [ConsoleLine(prompt.kind, prompt.text) for prompt in self._script]

    def program_output(self, stream: Literal["out", "err"], text: str) -> None:
        """What a program wrote to the run's stdout ("out") or stderr ("err") itself, as written: no newline added."""
        self.lines.append(ConsoleLine(stream, text))

    def say(self, text: str) -> None:
        self.lines.append(ConsoleLine("say", text))

    def say_err(self, text: str) -> None:
        self.lines.append(ConsoleLine("say_err", text))

    def info(self, text: str) -> None:
        self.lines.append(ConsoleLine("info", text))

    def warn(self, text: str) -> None:
        self.lines.append(ConsoleLine("warn", text))

    def confirm(self, question: str) -> bool:
        self.lines.append(ConsoleLine("confirm", question))
        if self._yes:
            return True
        answer = self._next("confirm", question).answer
        assert isinstance(answer, bool)
        return answer

    def ask(self, prompt: str) -> str:
        self.lines.append(ConsoleLine("ask", prompt))
        reply = self._next("ask", prompt).answer
        if reply is None:
            raise EOFError
        assert isinstance(reply, str)
        return reply.strip(" \t")

    def _next(self, kind: Literal["confirm", "ask"], text: str) -> _Prompt:
        if not self._script:
            pytest.fail(f"unscripted {kind}: {text!r}")
        head = self._script[0]
        if (head.kind, head.text) != (kind, text):
            pytest.fail(f"{kind} {text!r} was asked, but the script's next answer is for {head.kind} {head.text!r}")
        return self._script.pop(0)
