"""The interfaces (ports) for everything that touches the machine.

Engines, benchmarks and the shared building blocks receive these through their constructors and never create them;
cli.py builds the real adapters, and the unit tests pass the fakes in tests/fakes/. Paths are absolute. Each
docstring is the contract both the adapter and the fake follow; where it names a Bash function, it is the one in
spark-llm.sh whose behavior the method keeps.
"""

import enum
import fnmatch
import locale
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

from spark_llm.environment import Environment


@dataclass(frozen=True)
class CommandResult:
    """What a query printed and how it exited. Output is text (UTF-8, undecodable bytes replaced)."""

    returncode: int
    stdout: str
    stderr: str


class Quiet(enum.Enum):
    """What `Commands.run` keeps off the terminal: Bash `run` (NONE), `run -q` (STDOUT), `run -qq` (ALL), and
    `run ... 2>/dev/null` (STDERR: the program's stderr, the shell's message for a program it cannot start included,
    while its stdout and the dry-run line still show; spark-llm.sh 322)."""

    NONE = "none"
    STDOUT = "stdout"
    ALL = "all"
    STDERR = "stderr"


@dataclass(frozen=True)
class HttpResponse:
    """`status` 0 means no HTTP response at all (refused, reset or timed out), as curl's `%{http_code}` is 000.
    `incomplete` means a status line came but not the whole body (the server closed or reset the connection before
    the end, or the time ran out): curl's `%{http_code}` is that status, but `curl -f` fails (exit 18, 28 or 56).
    `body` is then the part that came."""

    status: int
    body: str
    incomplete: bool = False


@dataclass(frozen=True)
class HttpHead:
    """What a HEAD request got: the status (0: no response at all, as HttpResponse's) and the response's headers, each
    name in lower case and a header the response repeats as its values joined with `, ` (WWW-Authenticate's
    challenges). A HEAD response has no body."""

    status: int
    headers: Mapping[str, str] = field(default_factory=dict)


class Commands(Protocol):
    """Running programs, always as an argv list (no shell). `env` None means the environment the adapter was built
    with: cli.py gives it the run's own (`Environment.inherit(settings.env)`), which is what a plain command in the
    Bash script gets. A given `env` is the whole environment of the program, never added to another. On Ctrl-C (a
    KeyboardInterrupt while a program runs) the program finishes handling the SIGINT before the KeyboardInterrupt goes
    on, as bash waits for its foreground program; one the terminal's SIGINT cannot reach (a timed query's, in a
    process group of its own, or a run's program that moved into a group of its own, as timeout(1) does) is sent it.

    The rule that keeps a dry run safe: a query never changes the machine (DryRunCommands passes queries through, to
    the real program), and everything that changes it goes through `run`, a program that writes and prints (a run
    config writer) included: `run` sends its stdout where its stderr goes when asked (`stdout_to_stderr`, `>&2`).
    The one exception is `pkill` inside Processes (LinuxProcesses.stop, native_stop's signals), which checks dry run
    itself, as the Bash script does, and gets the unwrapped commands for it (cli.real_ports). An engine never issues a
    changing program as a query."""

    def query(
        self,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: Environment | None = None,
        input: str | None = None,
        timeout: float | None = None,
        stderr_to_stdout: bool = False,
        input_file: Path | None = None,
        show_stdout: bool = False,
        show_stderr: bool = False,
    ) -> CommandResult:
        """Run a program the Bash script calls directly rather than through its `run` helper, and capture its
        output. It runs under dry run too, so it is for programs that only read, and for the few changes the script
        makes under its own dry-run check (native_stop's pkill, which LinuxProcesses guards the same way). Never
        raises: a program that is missing, cannot run or runs out of `timeout` gives returncode 127, 126 or 124 (the
        shell's and timeout(1)'s codes), and a `cwd` that is not a folder gives returncode 1 and `cd: <cwd>: <reason>`
        on stderr without running anything, as `( cd "$DIR" && ... )` does. With a `timeout` the program runs as
        `timeout -k 5 <timeout>` runs it: in a process group of its own, which gets SIGTERM when the time is up, so
        its children end with it, and SIGKILL 5 s later if the program still runs (returncode 137 then); the output
        it wrote until then is kept. With `stderr_to_stdout` the program's stderr goes where its stdout goes (`2>&1`),
        so `stdout` holds the two in the order they were written and `stderr` is "" (the messages above included).
        With `input_file` (absolute) the program reads that file on its stdin (`< "$f"`: `sha256sum < "$f"` hashes a
        file of any size without the package reading it); one it cannot open gives returncode 1 and `<path>:
        <reason>` on stderr without running anything, as the shell's failed redirection does. `input` and
        `input_file` together are a ValueError.

        A stream the Bash script leaves on the terminal is not captured: with `show_stdout` the program writes its
        stdout straight to the run's own stdout (`cmd || true`, `docker logs ... 2>&1 || true`), with `show_stderr`
        its stderr to the run's own stderr (`$(df ...)`, `pgrep -s "$1" >/dev/null`), the bytes as written and as they
        come; that stream is "" in the result, and the messages above go where the stderr goes (the run's stderr, or
        with `stderr_to_stdout` its stdout). `show_stderr` with `stderr_to_stdout` is a ValueError."""
        ...

    def run(
        self,
        argv: list[str],
        *,
        cwd: Path | None = None,
        env: Environment | None = None,
        input: str | None = None,
        input_file: Path | None = None,
        log: Path | None = None,
        append: bool = False,
        quiet: Quiet = Quiet.NONE,
        stdout_to_stderr: bool = False,
        check: bool = True,
        show_matching: re.Pattern[bytes] | None = None,
    ) -> int:
        """Run a program that changes something, and return its exit status (Bash `run`). Under dry run it only
        prints `+ ` and the argv joined with single spaces, then ` > <log>` (` >> <log>` with `append`) when there is
        a `log`, as the script prints its logged commands, and returns 0. The dry-run line never shows `cwd`: a run
        whose dry-run line must show its folder keeps `env -C <folder>` or `git -C <folder>` in the argv instead, as
        every `run` in the Bash script does. Output goes to the terminal less what
        `quiet` drops or, with `log`, stdout and stderr both stream to `log` (truncated, or appended with `append`).
        With `stdout_to_stderr` its stdout goes where its stderr goes, the run's own stderr (`cmd >&2`: a run config
        writer, whose caller's stdout is its result). `log` with a `quiet` other than NONE, `append` without `log`, or
        `stdout_to_stderr` with a `log` or a `quiet` other than NONE, is a ValueError. Its stdin is the caller's,
        or the text `input`, or with `input_file` (absolute) that file (`< "$f"`: run.sh's `< /dev/null`, spark-llm.sh
        1238), opened after the log as the shell opens its redirections; one it cannot open gives status 1 and
        `<path>: <reason>` where the program's stderr goes (the log, the terminal, or nowhere under Quiet.ALL), and
        the program never runs. `input` and `input_file` together are a ValueError. A `cwd` that is not a
        folder, or a `log` whose folder is missing, raises what subprocess and open() raise, before the program
        starts (the state folders come from the caller's own mkdir, Bash `make_dirs`). Raises CommandFailed when
        `check` and the status is not 0, always with shown=True: its `stderr` is "" for a program that ran (its stderr
        streamed to the terminal or `log` and was never captured) and, for one that could not start, the shell's
        message (`<program>: command not found`), which run has already written where the shell writes it. Code that
        needs a failing program's stderr uses `query`.

        With `show_matching` (and a `log`, which it needs, and no `input`) the program's stdout and stderr go into one
        pipe the run reads, `cmd 2>&1 | tee [-a] <log> | grep -a -E <pattern>` (aider-polyglot.sh 252): every byte is
        written to `log` as it comes, and every line of it in which `show_matching` finds a match (`re.search` on the
        line's bytes, without its newline) also to the run's own stdout as it comes, as it is, its newline after it
        (one added to a last line that has none). The status is the program's (PIPESTATUS[0]). Under dry run it is
        printed as any logged run is."""
        ...

    def describe(self, text: str) -> None:
        """Print `+ <text>` under dry run and nothing otherwise: a step a dry run describes instead of showing a
        command (`+ check sha256 of X is Y`)."""
        ...

    def which(self, name: str) -> str | None:
        """The path `command -v name` prints, or None when the program is not installed."""
        ...


class FileLock(Protocol):
    """An exclusive lock this process holds on a file (`Files.lock`), until `release`. It is on the file, not on its
    path: once the path is removed, or names another file, the lock and its writes stay with the file it locked."""

    def write(self, text: str) -> None:
        """Make the locked file hold `text` (`text_bytes`) and nothing else, through the lock's own descriptor
        (truncated, then written): only the file this lock holds is ever changed, and a file whose folder is gone
        raises nothing. While the file holds text, SIGTERM and SIGHUP, when they would end the process (their
        default action), first empty it, then end the process by that signal as before; nothing runs on SIGKILL.
        This takes effect from the main thread only, where Python runs signal handlers."""
        ...

    def release(self) -> None:
        """Let the lock go: unlock it (LOCK_UN, so no other descriptor of the same open file keeps it, a child's
        between its fork and its exec included), then close the descriptor. A second call does nothing."""
        ...


class Files(Protocol):
    """The file system, with the shell's test semantics: everything follows symbolic links except `is_symlink`,
    `readlink`, `remove` and `rename`, which act on the link itself. So a dangling link does not
    exist, as with `[ -e ]`. Reads of a missing path raise FileNotFoundError."""

    def exists(self, path: Path) -> bool:
        """`[ -e path ]`."""
        ...

    def is_file(self, path: Path) -> bool:
        """`[ -f path ]`."""
        ...

    def is_dir(self, path: Path) -> bool:
        """`[ -d path ]`."""
        ...

    def is_executable(self, path: Path) -> bool:
        """`[ -x path ]`."""
        ...

    def is_symlink(self, path: Path) -> bool:
        """`[ -L path ]`: true for a link, dangling or not."""
        ...

    def size(self, path: Path) -> int:
        """Bytes, `stat -L -c %s`."""
        ...

    def mtime(self, path: Path) -> float:
        """Seconds since the epoch, as a float (os.stat's st_mtime). Its whole part is not always what `stat -L -c %Y`
        prints: near 1.7e9 s a float's step is about 2.4e-7 s, so a time just before a whole second rounds up to it.
        Whole seconds come from `mtime_ns`. Its caller: Cybench's summary, which orders a run's logs by it as the
        oracle's python3 does (benchmarks/cybench/summary.py)."""
        ...

    def mtime_ns(self, path: Path) -> int:
        """Nanoseconds since the epoch, exact (st_mtime_ns): `mtime_ns(path) // 1_000_000_000` is what `stat -L -c
        %Y` prints (spark-llm.sh 591, the verified cache's mtime field, which Strata's install and missing files read
        through Downloads), and what bash's `[ a -nt b ]` compares (Aider's stats: the newest run.json,
        aider-polyglot.sh 302)."""
        ...

    def read_text(self, path: Path) -> str:
        """The file's contents, decoded as UTF-8."""
        ...

    def read_bytes(self, path: Path) -> bytes: ...

    def resolve(self, path: Path) -> Path:
        """The path as `Path.resolve()` gives it: absolute, every link followed and `.` removed, each `..` taking
        off the part before it once that part is resolved. From the first part that is missing (or not a folder) on,
        the rest is kept as written, `..` still taking off a part: a missing path is not an error. A link loop raises
        OSError (ELOOP)."""
        ...

    def readlink(self, path: Path) -> Path:
        """The target stored in link `path`, as written (`readlink`). OSError when `path` is not a link."""
        ...

    def glob(self, directory: Path, pattern: str) -> list[Path]:
        """The paths under `directory` that `pattern` matches, as the shell expands `"$directory"/pattern`: one
        level per `/`-separated part, links to folders followed, dangling links listed, a name with a leading dot
        only matched by a part with a leading dot, and sorted by `glob_sort_key`. Nothing matching (or no
        `directory`) is an empty list, never the pattern itself. `glob_parts` says which patterns are refused."""
        ...

    def iterdir(self, directory: Path) -> list[Path]:
        """Every entry of `directory`, hidden ones included (`ls -A`), sorted by `glob_sort_key`."""
        ...

    def write_text(self, path: Path, text: str, *, mode: int | None = None) -> None:
        """Create or truncate the file and write `text` as UTF-8 (`printf > path`); the folder must exist. A new file
        gets `mode` from the start (never wider in between), or 0o666 less the umask; with `mode` an existing file is
        set to it, without it keeps its own."""
        ...

    def mkdir(self, path: Path) -> None:
        """`mkdir -p path`: parents too, and an existing folder is fine; FileExistsError when a file is in the way."""
        ...

    def remove(self, path: Path) -> None:
        """`rm -f path`: a file or a link (not what it points to); nothing there is fine; IsADirectoryError for a
        folder."""
        ...

    def rename(self, source: Path, target: Path) -> None:
        """`mv -f source target` within one file system (`os.replace`): replaces a file or link at `target`."""
        ...

    def symlink(self, target: Path, link: Path) -> None:
        """`ln -s target link`: FileExistsError when anything, even a dangling link, is at `link`. To replace one
        (`ln -sfn`), `remove` it first."""
        ...

    def lock(self, path: Path, *, wait: bool) -> FileLock | None:
        """`exec 9>>path; flock 9` (`flock -n 9` without `wait`): an exclusive flock(2) on the file `path`, opened for
        append (created when missing, 0o666 less the umask; its folder must exist) and never truncated. With `wait`
        it blocks until no other open of the file holds the lock (Ctrl-C ends the wait); without, it gives None at
        once when one does. flock locks an open file, not a process: a second lock on the same file conflicts with
        the first even in this process, and waiting for it there would wait forever. The descriptor is close-on-exec,
        so a program the package runs never holds the lock. Under dry run (DryRunFiles) nothing is locked and no file
        is made: the lock given holds nothing and writes nothing."""
        ...

    def holds_lock(self, path: Path) -> bool:
        """Whether this process already holds the flock on the file `path` through a descriptor it has open: one its
        parent passed down while holding the lock (`exec 9>>lock; flock 9; spark-llm ...`, or `flock lock spark-llm
        ...`, which keeps the descriptor open in the command unless given -o), or one of its own earlier locks. Only
        when another open of the file finds the lock busy is each open descriptor on that file (the same device and
        inode) tried with a non-blocking flock: on a held lock that succeeds only for the open file that holds it.
        False when nobody holds the lock, or when there is no such file. Nothing is created or written."""
        ...


_GLOB_MAGIC = frozenset("*?[")
_SURROGATES = re.compile("([\ud800-\udfff])")
# What fnmatch does not read as bash does, so a pattern holding it is refused rather than matching nothing (or the
# wrong names): a character class inside brackets (`[[:digit:]]`), and a brace expansion (`{1,2}`, `{01..04}`),
# which bash does before it globs.
_BASH_CLASS = re.compile(r"\[:[A-Za-z]+:\]")
_BRACE_EXPANSION = re.compile(r"\{[^{}]*(?:,|\.\.)[^{}]*\}")


def text_bytes(text: str) -> bytes:
    """`text` as the bytes a lock file holds: UTF-8, each lone surrogate Python decodes a byte that is not UTF-8 to
    (U+DC80-U+DCFF, as sys.argv carries one: surrogateescape) written back as that byte, and any other lone surrogate
    as a backslash escape (`\\ud800`), so writing never fails. MemoryFiles and the real adapter both use it."""
    out = bytearray()
    for part in _SURROGATES.split(text):
        if len(part) == 1 and "\udc80" <= part <= "\udcff":
            out.append(ord(part) - 0xDC00)
        else:
            out += part.encode("utf-8", "backslashreplace")
    return bytes(out)


def glob_parts(pattern: str) -> list[str]:
    """The `/`-separated parts of a `Files.glob` pattern. Refused (ValueError), because the shell and Python's fnmatch
    read them differently or they leave `directory`: an empty or absolute pattern, an empty, `.` or `..` part, a
    backslash (an escape in the shell, a plain character in fnmatch), `[^` (negation in bash; write `[!`), a bash
    character class (`[[:digit:]]`) and a brace expansion (`{1,2}`, `{01..04}`). Braces and colons that expand
    nothing (`{x}`, `a:b`) are plain characters to both."""
    parts = pattern.split("/")
    if (
        not pattern
        or pattern.startswith("/")
        or any(part in ("", ".", "..") for part in parts)
        or "\\" in pattern
        or "[^" in pattern
        or _BASH_CLASS.search(pattern)
        or _BRACE_EXPANSION.search(pattern)
    ):
        raise ValueError(f"glob pattern not supported: {pattern!r}")
    return parts


def has_magic(part: str) -> bool:
    """Whether a pattern part has a wildcard; a part without one is a plain name."""
    return not _GLOB_MAGIC.isdisjoint(part)


def glob_match(name: str, part: str) -> bool:
    """Whether a folder entry `name` matches one pattern part, as the shell matches it: case-sensitive, and a name
    with a leading dot only when the part has one too (bash without dotglob)."""
    if name.startswith(".") and not part.startswith("."):
        return False
    return fnmatch.fnmatchcase(name, part)


def collation_key(text: str) -> tuple[str, str]:
    """`text`'s place in the order of the process's collation (LC_COLLATE, which cli.main takes from the environment
    as bash does): how bash sorts a glob's expansions and sort(1) sorts lines, so en_US.UTF-8 on the Spark puts
    `qwen-nvfp4` after `qwen27b-*` and the C locale gives codepoint order. Texts the collation finds equal keep
    codepoint order between them."""
    return locale.strxfrm(text), text


def has_content(files: Files, path: Path) -> bool:
    """`[ -s path ]`: something is there (links followed) and its size is not zero; a folder counts, as it does for
    `test`. The one place the package spells it: engines (missing files), core (GGUF shards, the key file, `.active`,
    the Hugging Face token), LinuxProcesses and FakeProcesses (PID files). One stat in `test`: a path removed between
    the looks here is not there (False), never an error."""
    try:
        return files.exists(path) and (files.is_dir(path) or files.size(path) > 0)
    except FileNotFoundError:
        return False


_SLASH_RUN = re.compile(r"/(?:\.?/)+")  # `//`, `/./`, `/.//./` ...: one `/`


def marker_in(marker: str, command_line: str) -> bool:
    """native_pid's `[[ "$cmd" == *"$marker"* ]]`, after collapsing runs of `/` and `/./` parts in both: a marker the
    package builds from its normalized state folder (`/srv/x/velogb10/...`) finds a server the oracle started with
    SPARK_LLM_HOME spelled `/srv/x/` or `/srv/./x` (`/srv/x//velogb10/...`), and the other way round. `..`, a
    relative path and every other text stay as written (differences.toml, home-spelling-markers). The one place the
    package spells it: LinuxProcesses and FakeProcesses."""
    return _SLASH_RUN.sub("/", marker) in _SLASH_RUN.sub("/", command_line)


def glob_sort_key(path: Path) -> tuple[str, str]:
    """The order of `Files.glob` and `Files.iterdir` results, over the whole path as bash sorts a glob's expansions
    (collation_key). The real adapter and MemoryFiles both use this function, so they cannot disagree."""
    return collation_key(str(path))


class Processes(Protocol):
    """Native servers: started detached in their own session and named by a PID file holding "PID START" (the PID
    and its start time from /proc) and by a marker, a piece of their command line. A process is ours only when both
    match, so a PID file that outlived its server never gets an unrelated process signaled. The PID file belongs to
    this port: nothing else reads or writes it.

    Dry run is a `dry_run` flag given when the adapter (or its fake) is built, not a wrapper as for Commands and
    Files: its two branches are native_stop's own `DRY` checks, which come after reads (the PID file, /proc, pgrep)
    that run under dry run too."""

    def launch(self, argv: list[str], *, cwd: Path | None, env: Environment, pid_file: Path, log: Path) -> None:
        """Start `argv` in a new session, stdin from /dev/null and stdout and stderr to `log` (truncated); remove
        `pid_file` first, then have it written, and wait up to 5 s for it (native_launch). The server's environment
        is exactly `env` plus PWD (the launch folder) and SHLVL=0, which native_launch's wrapper shell adds, as it
        does in the oracle (checked on the Spark).
        Raises FileNotFoundError (NotADirectoryError for a file) before starting anything when `cwd`, or the folder
        of `log` or of `pid_file`, is missing. Under dry run it raises SparkLlmError (`internal: launching <argv[0]>
        under --dry-run`) and does nothing: every start returns before native_launch under --dry-run."""
        ...

    def pid_of(self, pid_file: Path, marker: str) -> int | None:
        """The PID `pid_file` names while that process runs, started when the file says (a file without a start time
        skips that check), with `marker` in its command line read as arguments joined by spaces (`marker_in`: runs of
        `/` and `/./` parts collapsed in both); else None (native_pid)."""
        ...

    def stop(self, pid_file: Path, label: str, marker: str) -> None:
        """native_stop. For a process of ours: SIGTERM its whole session, SIGKILL after 60 s, SparkLlmError if it
        still runs 15 s later; then remove `pid_file`. For a gone one: remove the stale `pid_file` and report the
        processes of its session still running, never signaling them. Nothing when `pid_file` holds nothing
        (`has_content`, `[ -s ]`: a folder there is a stale PID file, whose removal raises IsADirectoryError).
        Messages name `label`. Under dry run it only says what it would do and changes nothing (the stale report
        still runs).
        One case is not native_stop's: a live process whose start time is the PID file's START but whose command
        line does not hold `marker` (a state folder spelled in a way `marker_in` does not collapse, such as a
        relative one) is the process the file was written for, so nothing is signaled or removed and it raises
        SparkLlmError `<label>: PID <pid> is the process its PID file was written for, but its command line does
        not name <marker>: left running; stop it by hand`, in a dry run too (the oracle calls the file stale:
        differences.toml, home-spelling-markers). A PID file without a START field is judged by the marker alone."""
        ...

    def port_listening(self, port: str) -> bool:
        """Whether a TCP socket listens on `port`, on any address: `ss -ltn "( sport = :$port )" | grep -q LISTEN`.
        `port` is the text as given (Settings.port, VG_PORT, SG_PORT), never checked or converted, as in the Bash
        script."""
        ...


class Http(Protocol):
    """HTTP requests: to the local server (http://), and from `pins check` to the public sources (https://, the
    certificate verified). `key`, when given, is sent as `Authorization: Bearer <key>` and never printed or logged. It
    is the only way a bearer value is sent: the auth check's wrong-key probe passes its wrong key (spark-llm.sh's
    `spark-llm-probe-wrong-key`) as `key`, and `headers` holding Authorization is a ValueError. No redirect is
    followed, so a key goes only to the URL it is given with. Never raises: any status comes back as it is, and no
    response at all is status 0."""

    def get(self, url: str, *, key: str | None = None, timeout: float) -> HttpResponse: ...

    def head(
        self, url: str, *, key: str | None = None, headers: Mapping[str, str] | None = None, timeout: float
    ) -> HttpHead:
        """HEAD `url` with any `headers` (a registry's `Accept`): the status and the response's headers (pins check
        reads a manifest's `Docker-Content-Digest` and a registry's `WWW-Authenticate` challenge)."""
        ...

    def post_json(
        self,
        url: str,
        body: str,
        *,
        key: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float,
    ) -> HttpResponse:
        """POST `body` (JSON text) with `Content-Type: application/json` and any `headers`."""
        ...


class Clock(Protocol):
    def monotonic(self) -> float:
        """Seconds from an arbitrary start, never going back: for timeouts and durations."""
        ...

    def sleep(self, seconds: float) -> None: ...

    def now(self) -> datetime:
        """The current time, timezone-aware (the local zone on the real clock, as `date` uses)."""
        ...


class Console(Protocol):
    """What the user sees and answers."""

    def say(self, text: str) -> None:
        """A bold line on stdout: ESC `[1m`, `text`, ESC `[0m`, newline (Bash `say`)."""
        ...

    def say_err(self, text: str) -> None:
        """The same bold line on stderr (Bash `say ... >&2`): what a function whose stdout is its result says, such as
        a run config writer that prints only the config's path. Its one caller: PolyStrata's `Exporting <model>'s
        tokenizer for PolyStrata` (ps_poly_config, spark-llm.sh 506); neither oracle has another `say ... >&2`."""
        ...

    def info(self, text: str) -> None:
        """A plain line on stdout (Bash `echo`)."""
        ...

    def warn(self, text: str) -> None:
        """A plain line on stderr."""
        ...

    def confirm(self, question: str) -> bool:
        """True at once, reading nothing, when the run has `--yes`. Otherwise prompt `<question> [y/N] ` and read a
        line as `ask` does, and answer True only when the reply is `y` or `Y` (Bash `confirm`). Bash's confirm tests
        what `read` assigned even when `read` failed, so a last line without a newline still answers; end of input
        with nothing read is False."""
        ...

    def ask(self, prompt: str) -> str:
        """Bash `read -r -p`: print `prompt` on stderr, only when stdin is a terminal; read one line, taking nothing
        after its newline from stdin; return it without the newline and with leading and trailing spaces and tabs
        removed (backslashes are kept). EOFError at end of input, a last line without a newline included: Bash's
        `read` fails there (the menu exits)."""
        ...
