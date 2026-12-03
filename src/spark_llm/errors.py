"""Errors that end a spark-llm run with a message and an exit status."""

from typing import ClassVar


class SparkLlmError(Exception):
    """Printed as `error: <message>` on stderr, exit status 1, like the Bash script's `die`."""

    exit_code: ClassVar[int] = 1


class UsageError(SparkLlmError):
    """The command line was used wrongly; exit status 2."""

    exit_code: ClassVar[int] = 2


class CommandFailed(SparkLlmError):
    """An external command exited with a non-zero status."""

    def __init__(self, argv: list[str], returncode: int, stderr: str) -> None:
        self.argv = list(argv)
        self.returncode = returncode
        self.stderr = stderr
        super().__init__(f"command failed with exit status {returncode}: {' '.join(self.argv)}")
