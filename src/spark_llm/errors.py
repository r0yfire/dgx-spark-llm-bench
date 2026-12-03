"""Errors that end a spark-llm run with a message and an exit status."""

from typing import ClassVar


class SparkLlmError(Exception):
    """Printed as `error: <message>` on stderr, exit status 1, like the Bash script's `die`."""

    exit_code: ClassVar[int] = 1


class UsageError(SparkLlmError):
    """The command line was used wrongly; exit status 2."""

    exit_code: ClassVar[int] = 2


class CommandFailed(SparkLlmError):
    """An external command exited with a non-zero status.

    `shown` says whether `stderr` already went where the Bash script sends it, so the command line prints `stderr`
    only when it is not empty and not `shown`. `Commands.run` raises it with shown=True: a program that ran wrote its
    own stderr to the terminal or the log, so `stderr` is "", and for one that could not start `stderr` is the
    shell's message (`<program>: command not found`), which run already wrote where the shell writes it (the
    terminal, the log, or nowhere under Quiet.ALL). Code that raises it for a failed `Commands.query` passes the
    stderr it captured, which nobody has seen: shown=False, the default."""

    def __init__(self, argv: list[str], returncode: int, stderr: str, *, shown: bool = False) -> None:
        self.argv = list(argv)
        self.returncode = returncode
        self.stderr = stderr
        self.shown = shown
        super().__init__(f"command failed with exit status {returncode}: {' '.join(self.argv)}")
