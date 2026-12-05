"""FakeProcesses: the Processes port, with native servers simulated."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from spark_llm.ports import Console, has_content, marker_in
from tests.fakes.files import MemoryFiles


@dataclass(frozen=True)
class Launch:
    argv: list[str]
    cwd: Path | None
    env: Environment
    pid_file: Path
    log: Path


@dataclass(frozen=True)
class StopCall:
    pid_file: Path
    label: str
    marker: str


@dataclass
class _Process:
    argv: list[str]
    alive: bool
    session: list[int]  # other members of its session, still running
    start: str = ""  # its start time, as /proc/PID/stat's field 22 gives it
    ignores_term: bool = False  # SIGTERM leaves it running; SIGKILL ends it
    survives_kill: bool = False  # nothing ends it (an uninterruptible sleep): the stop fails


_DIGITS = re.compile(r"[0-9]+")  # native_pid's `[[ "$pid" =~ ^[0-9]+$ ]]`

# `env`'s options that take the next word as their value, and those that stand alone (GNU coreutils env).
_ENV_WITH_VALUE = frozenset({"-C", "--chdir", "-u", "--unset", "-S", "--split-string"})
_ENV_ALONE = frozenset({"-", "-i", "--ignore-environment", "-0", "--null", "-v", "--debug"})


def exec_command_line(argv: list[str]) -> list[str]:
    """The command line a launched server has once the launch's own `env` (`env -C <folder> ...`, `env NAME=VALUE
    ...`) has exec'd its program: what /proc/PID/cmdline holds, so what a marker is matched against."""
    args = list(argv)
    while args and Path(args[0]).name == "env":
        index = 1
        while index < len(args):
            word = args[index]
            if word in _ENV_WITH_VALUE:
                index += 2
            elif word in _ENV_ALONE or word.startswith(("--chdir=", "--unset=")):
                index += 1
            elif word == "--":
                index += 1
                break
            elif "=" in word and not word.startswith("-"):
                index += 1
            else:
                break
        args = args[index:]
    return args


class FakeProcesses:
    """Native processes, simulated. A launched process runs until it is stopped or `exit` ends it. `pid_of` finds
    it as native_pid does: the PID file names a live process, its start time (when the file has one) is the
    process's, and the marker is in its command line (`ports.marker_in`, as LinuxProcesses compares them), read as
    Bash reads /proc/PID/cmdline: the argv it was launched with once the launch's own `env` has exec'd the program
    (`exec_command_line`). A stop of a live process whose start time is the PID file's START but whose command line
    lacks the marker fails as LinuxProcesses' does, keeping both. Seed a server another tool started with `running`
    (with `pid_file_start`, a PID file whose START is not the process's: not ours; `ignores_term` and
    `survives_kill` for a server a stop must SIGKILL, or cannot end), and a PID file whose process is gone with
    `stale`. A port listens when the test puts its text in `listening` (`"8000"`; PORT is text, compared as given).

    With `files`, the MemoryFiles the other fakes of the test share, it acts on that machine: `launch` raises what
    the adapter raises when `cwd` or the folder of the log or of the PID file is missing, truncates the log, and
    writes the PID file ("PID START") there; `stop` removes it, `running` and `stale` seed it (with its folders).
    Every PID file is read from the files, as LinuxProcesses reads it, whoever wrote it: one a test lays out with
    `add_file`, one with garbage or without its START field, one removed or rewritten through Files. A PID the fake
    does not know is a process that is gone (no /proc/<pid>, and no session left). Without `files` the PID files
    live only here.

    With `console`, the FakeConsole of the test, `stop` says what LinuxProcesses says (native_stop's lines, word for
    word); without it, it says nothing. `dry_run` is LinuxProcesses' own flag, with its two branches: `launch`
    raises its SparkLlmError and records nothing, and `stop` only says what it would do, changing nothing.
    tests/unit/test_fake_processes.py runs every stop beside LinuxProcesses to keep the two the same."""

    def __init__(
        self,
        *,
        first_pid: int = 4000,
        files: MemoryFiles | None = None,
        console: Console | None = None,
        dry_run: bool = False,
    ) -> None:
        self.launches: list[Launch] = []
        self.stops: list[StopCall] = []
        self.listening: set[str] = set()  # the text of each port, as the code asks with it
        self._files = files
        self._console = console
        self._dry_run = dry_run
        self._next_pid = first_pid
        self._next_start = 1000  # the START written into PID files: clock ticks since boot, as /proc/PID/stat has
        self._processes: dict[int, _Process] = {}
        self._pid_files: dict[Path, int] = {}
        self._contents: dict[Path, tuple[str, str]] = {}  # what each PID file holds, without a machine

    def running(
        self,
        pid_file: Path,
        argv: list[str],
        *,
        pid: int | None = None,
        pid_file_start: str | None = None,
        ignores_term: bool = False,
        survives_kill: bool = False,
    ) -> int:
        """A running process named by `pid_file`; returns its PID. The PID file holds the process's start time, or
        `pid_file_start` when given (a file that outlived its server, whose PID was taken by a new one)."""
        process = _Process(list(argv), alive=True, session=[], ignores_term=ignores_term, survives_kill=survives_kill)
        return self._start(pid_file, process, pid, seed=True, pid_file_start=pid_file_start)

    def start_of(self, pid: int) -> str:
        """The start time of process `pid` (what /proc/PID/stat's field 22 gives)."""
        return self._processes[pid].start

    def stale(self, pid_file: Path, *, pid: int | None = None, session: Iterable[int] = ()) -> int:
        """A PID file whose process is gone, with the other members of its session (`session`) still running."""
        return self._start(pid_file, _Process([], alive=False, session=sorted(session)), pid, seed=True)

    def exit(self, pid_file: Path) -> None:
        """The process `pid_file` names ends on its own (a crash); its PID file stays."""
        pid = self._pid_files.get(pid_file)
        if pid is None or not self._present(pid_file):
            raise ValueError(f"no process has the PID file {pid_file}")
        self._processes[pid].alive = False

    def alive(self, pid: int) -> bool:
        process = self._processes.get(pid)
        return process is not None and process.alive

    def pid_files(self) -> list[Path]:
        return [pid_file for pid_file in sorted(self._pid_files) if self._present(pid_file)]

    def launch(self, argv: list[str], *, cwd: Path | None, env: Environment, pid_file: Path, log: Path) -> None:
        if self._dry_run:  # as LinuxProcesses: every start returns before native_launch under --dry-run
            raise SparkLlmError(f"internal: launching {argv[0]} under --dry-run")
        self.launches.append(Launch(list(argv), cwd, env, pid_file, log))
        if self._files is not None:
            for folder in ([cwd] if cwd is not None else []) + [log.parent, pid_file.parent]:
                self._files.require_folder(folder)
            self._files.write_text(log, "")  # >"$log": created or truncated
            self._files.remove(pid_file)  # rm -f "$pidf"
        self._pid_files.pop(pid_file, None)
        self._start(pid_file, _Process(list(argv), alive=True, session=[]), None, seed=False)

    def pid_of(self, pid_file: Path, marker: str) -> int | None:
        if not self._present(pid_file):
            return None
        written, start = self._fields(pid_file)
        if not _DIGITS.fullmatch(written) or not self.alive(int(written)):
            return None
        pid = int(written)
        process = self._processes[pid]
        if start and start != process.start:  # older PID files hold no start time: the marker decides alone
            return None
        # NUL-ended args, NULs read as spaces
        command_line = "".join(f"{arg} " for arg in exec_command_line(process.argv))
        return pid if marker_in(marker, command_line) else None

    def stop(self, pid_file: Path, label: str, marker: str) -> None:
        self.stops.append(StopCall(pid_file, label, marker))
        if not self._present(pid_file):
            return
        pid = self.pid_of(pid_file, marker)
        if pid is None:
            old, start = self._fields(pid_file)
            # A live process under that PID (its /proc entry exists), or no PID at all: the adapter asks pgrep
            # nothing. A PID this fake does not know is gone, with no session left.
            known = self._processes.get(int(old)) if _DIGITS.fullmatch(old) else None
            if start and known is not None and known.alive and known.start == start:  # LinuxProcesses._written_for
                raise SparkLlmError(
                    f"{label}: PID {old} is the process its PID file was written for, but its command line does not "
                    f"name {marker}: left running; stop it by hand"
                )
            left = [] if known is None or known.alive else known.session
            if left:
                self._say(
                    f"{label}: its server is gone, but processes of its session {old} are still running "
                    f"({' '.join(str(member) for member in left)}). Check: ps -o pid,args -s {old}"
                )
            if self._dry_run:
                self._say(f"{label}: not running (dry run: would remove the stale PID file {pid_file})")
                return
            self._say(f"{label}: not running (removing the stale PID file {pid_file})")
        elif self._dry_run:
            self._say(f"(dry run: would stop {label}, pid {pid}, and every process in its session)")
            return
        else:
            self._say(f"Stopping {label}")
            process = self._processes[pid]
            if process.ignores_term or process.survives_kill:
                self._say(f"{label} did not exit within 60 s; sending SIGKILL")
                if process.survives_kill:
                    raise SparkLlmError(
                        f"{label} (session {pid}) is still running after SIGKILL: ps -o pid,args -s {pid}"
                    )
            process.alive = False
            process.session = []
        self._pid_files.pop(pid_file, None)
        if self._files is not None:
            self._files.remove(pid_file)

    def port_listening(self, port: str) -> bool:
        return port in self.listening

    def _say(self, text: str) -> None:
        if self._console is not None:
            self._console.say(text)

    def _present(self, pid_file: Path) -> bool:
        """`[ -s "$pid_file" ]`: on a machine, `ports.has_content` (a file with something in it, whoever wrote it,
        or a folder), as LinuxProcesses reads it; without one, a PID file this fake wrote."""
        if self._files is None:
            return pid_file in self._pid_files
        return has_content(self._files, pid_file)

    def _fields(self, pid_file: Path) -> tuple[str, str]:
        """The PID and START the PID file holds (`read -r pid st _`: the first two blank-separated fields of its
        first line, as LinuxProcesses splits them): from the machine when there is one."""
        if self._files is None:
            return self._contents[pid_file]
        try:
            line = self._files.read_bytes(pid_file).split(b"\n", 1)[0].decode("utf-8", "replace")
        except OSError:
            return "", ""
        fields = [*re.split(r"[ \t]+", line.strip(" \t")), ""]
        return fields[0], fields[1]

    def _start(
        self, pid_file: Path, process: _Process, pid: int | None, *, seed: bool, pid_file_start: str | None = None
    ) -> int:
        if pid is None:
            while self._next_pid in self._processes:
                self._next_pid += 1
            pid = self._next_pid
        elif pid in self._processes:
            raise ValueError(f"PID {pid} is in use")
        process.start = str(self._next_start)
        self._next_start += 1
        written = process.start if pid_file_start is None else pid_file_start
        self._contents[pid_file] = (str(pid), written)
        if self._files is not None:
            content = f"{pid} {written}\n"
            if seed:
                self._files.add_file(pid_file, content)  # set-up: creates the folders
            else:
                self._files.write_text(pid_file, content)
        self._processes[pid] = process
        self._pid_files[pid_file] = pid
        return pid
