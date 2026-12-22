"""The terminal: what the Bash script prints with say (on stdout, or on stderr with >&2), echo and printf >&2, and
asks with read -r -p."""

import os
import sys
from typing import TextIO


def _write(stream: TextIO, text: str) -> None:
    # Flushed at once, as the shell's builtins write: a program run next prints after it, not before.
    stream.write(text)
    stream.flush()


class TerminalConsole:
    """The Console port on stdin, stdout and stderr. Input is read from file descriptor 0 one byte at a time, as
    Bash's `read` reads a pipe, so whatever follows the line stays there for the next reader (a program run next)."""

    def __init__(self, *, yes: bool) -> None:
        self._yes = yes

    def say(self, text: str) -> None:
        _write(sys.stdout, f"\033[1m{text}\033[0m\n")

    def say_err(self, text: str) -> None:
        """Its caller: PolyStrata's tokenizer line (ps_poly_config, spark-llm.sh 506; Console.say_err)."""
        _write(sys.stderr, f"\033[1m{text}\033[0m\n")

    def info(self, text: str) -> None:
        _write(sys.stdout, f"{text}\n")

    def warn(self, text: str) -> None:
        _write(sys.stderr, f"{text}\n")

    def confirm(self, question: str) -> bool:
        if self._yes:
            return True
        reply, _ = self._read(f"{question} [y/N] ")  # [[ "$a" =~ ^[Yy]$ ]] runs whether or not read failed
        return reply in ("y", "Y")

    def ask(self, prompt: str) -> str:
        reply, whole_line = self._read(prompt)
        if not whole_line:
            raise EOFError
        return reply

    def _read(self, prompt: str) -> tuple[str, bool]:
        """`read -r -p prompt`: the line, trimmed of spaces and tabs at both ends, and whether a newline ended it."""
        if os.isatty(0):
            _write(sys.stderr, prompt)
        line = bytearray()
        while True:
            try:
                byte = os.read(0, 1)
            except OSError:  # no usable stdin: read fails as at the end of input
                byte = b""
            if byte in (b"", b"\n"):
                return line.decode("utf-8", errors="replace").strip(" \t"), byte == b"\n"
            line += byte
