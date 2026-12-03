"""FakeProcesses: the Processes port, with native servers simulated."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from spark_llm.environment import Environment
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


class FakeProcesses:
    """Native processes, simulated. A launched process runs until it is stopped or `exit` ends it. `pid_of` finds
    it only when the argv it was launched with holds the marker, read as Bash reads /proc/PID/cmdline. Seed a
    server another tool started with `running`, and a PID file whose process is gone with `stale`. A port listens
    when the test puts it in `listening`.

    With `files`, the MemoryFiles the other fakes of the test share, it acts on that machine: `launch` raises what
    the adapter raises when `cwd` or the folder of the log or of the PID file is missing, truncates the log, and
    writes the PID file ("PID START") there; `stop` removes it, `running` and `stale` seed it (with its folders),
    and a PID file removed through Files is gone for this fake too. Without it the PID files live only here."""

    def __init__(self, *, first_pid: int = 4000, files: MemoryFiles | None = None) -> None:
        self.launches: list[Launch] = []
        self.stops: list[StopCall] = []
        self.listening: set[int] = set()
        self._files = files
        self._next_pid = first_pid
        self._next_start = 1000  # the START written into PID files: clock ticks since boot, as /proc/PID/stat has
        self._processes: dict[int, _Process] = {}
        self._pid_files: dict[Path, int] = {}

    def running(self, pid_file: Path, argv: list[str], *, pid: int | None = None) -> int:
        """A running process named by `pid_file`; returns its PID."""
        return self._start(pid_file, _Process(list(argv), alive=True, session=[]), pid, seed=True)

    def stale(self, pid_file: Path, *, pid: int | None = None, session: Iterable[int] = ()) -> int:
        """A PID file whose process is gone, with the other members of its session (`session`) still running."""
        return self._start(pid_file, _Process([], alive=False, session=sorted(session)), pid, seed=True)

    def exit(self, pid_file: Path) -> None:
        """The process `pid_file` names ends on its own (a crash); its PID file stays."""
        if not self._present(pid_file):
            raise ValueError(f"no process has the PID file {pid_file}")
        self._processes[self._pid_files[pid_file]].alive = False

    def alive(self, pid: int) -> bool:
        process = self._processes.get(pid)
        return process is not None and process.alive

    def pid_files(self) -> list[Path]:
        return [pid_file for pid_file in sorted(self._pid_files) if self._present(pid_file)]

    def launch(self, argv: list[str], *, cwd: Path | None, env: Environment, pid_file: Path, log: Path) -> None:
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
        pid = self._pid_files[pid_file]
        if not self.alive(pid):
            return None
        command_line = "".join(f"{arg} " for arg in self._processes[pid].argv)  # NUL-ended args, NULs read as spaces
        return pid if marker in command_line else None

    def stop(self, pid_file: Path, label: str, marker: str) -> None:
        self.stops.append(StopCall(pid_file, label, marker))
        if not self._present(pid_file):
            return
        pid = self.pid_of(pid_file, marker)
        if pid is not None:
            self._processes[pid].alive = False
            self._processes[pid].session = []
        del self._pid_files[pid_file]
        if self._files is not None:
            self._files.remove(pid_file)

    def session_members(self, pid: int) -> list[int]:
        process = self._processes.get(pid)
        if process is None:
            return []
        return sorted(([pid] if process.alive else []) + process.session)

    def port_listening(self, port: int) -> bool:
        return port in self.listening

    def _present(self, pid_file: Path) -> bool:
        """Whether the PID file is there: written by this fake and, on a machine, not removed through Files."""
        if pid_file not in self._pid_files:
            return False
        if self._files is not None and not self._files.exists(pid_file):
            del self._pid_files[pid_file]
            return False
        return True

    def _start(self, pid_file: Path, process: _Process, pid: int | None, *, seed: bool) -> int:
        if pid is None:
            while self._next_pid in self._processes:
                self._next_pid += 1
            pid = self._next_pid
        elif pid in self._processes:
            raise ValueError(f"PID {pid} is in use")
        if self._files is not None:
            content = f"{pid} {self._next_start}\n"
            self._next_start += 1
            if seed:
                self._files.add_file(pid_file, content)  # set-up: creates the folders
            else:
                self._files.write_text(pid_file, content)
        self._processes[pid] = process
        self._pid_files[pid_file] = pid
        return pid
