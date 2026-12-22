"""Errors that end a spark-llm run with a message and an exit status."""

from collections.abc import Callable
from typing import ClassVar


class SparkLlmError(Exception):
    """Printed as `error: <message>` on stderr, exit status 1, like the Bash script's `die`."""

    exit_code: ClassVar[int] = 1


class UsageError(SparkLlmError):
    """The command line was used wrongly; exit status 2."""

    exit_code: ClassVar[int] = 2


class Reported(SparkLlmError):
    """The run ends here, its message already printed where the oracle prints it (aider-polyglot.sh's die, the last
    line of the traceback a python3 program of the oracle's dies with, bash's own complaint): exit status 1 and
    nothing more on the terminal. The text given is for the reader of the code and of a traceback, never printed. For
    a program that ran and failed, CommandFailed."""

    def __init__(self, what: str) -> None:
        super().__init__(what)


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


class EngineExited(SparkLlmError):
    """A server the package started is gone while it waits for it: raised by an engine's liveness check. It carries
    what the oracle does before it dies there (spark-llm.sh 1428-1444): `show_tail`, which prints the end of the
    server's log as the oracle does, with the program itself writing to the terminal (`tail -40 <log>`, `docker logs
    --tail 60 <container> 2>&1`: serving.show_log_tail, Containers.show_logs), so it comes out exactly as that program
    prints it; and `cleanup`, which stops what is left (the other half of a server behind the key proxy) and says so.
    serving.wait_ready shows the tail, runs the cleanup, then fails with `message`, in that order, as the oracle
    does; the liveness check itself never prints or stops anything."""

    def __init__(
        self,
        message: str,
        show_tail: Callable[[], None] | None = None,
        cleanup: Callable[[], None] | None = None,
    ) -> None:
        self.message = message
        self.show_tail = show_tail
        self.cleanup = cleanup
        super().__init__(message)
