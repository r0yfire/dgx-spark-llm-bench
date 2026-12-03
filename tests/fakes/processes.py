"""FakeProcesses: the Processes port, with native servers simulated."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from spark_llm.environment import Environment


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
    when the test puts it in `listening`. The PID files live here, not in a MemoryFiles."""

    def __init__(self, *, first_pid: int = 4000) -> None:
        self.launches: list[Launch] = []
        self.stops: list[StopCall] = []
        self.listening: set[int] = set()
        self._next_pid = first_pid
        self._processes: dict[int, _Process] = {}
        self._pid_files: dict[Path, int] = {}

    def running(self, pid_file: Path, argv: list[str], *, pid: int | None = None) -> int:
        """A running process named by `pid_file`; returns its PID."""
        return self._start(pid_file, _Process(list(argv), alive=True, session=[]), pid)

    def stale(self, pid_file: Path, *, pid: int | None = None, session: Iterable[int] = ()) -> int:
        """A PID file whose process is gone, with the other members of its session (`session`) still running."""
        return self._start(pid_file, _Process([], alive=False, session=sorted(session)), pid)

    def exit(self, pid_file: Path) -> None:
        """The process `pid_file` names ends on its own (a crash); its PID file stays."""
        pid = self._pid_files.get(pid_file)
        if pid is None:
            raise ValueError(f"no process has the PID file {pid_file}")
        self._processes[pid].alive = False

    def alive(self, pid: int) -> bool:
        process = self._processes.get(pid)
        return process is not None and process.alive

    def pid_files(self) -> list[Path]:
        return sorted(self._pid_files)

    def launch(self, argv: list[str], *, cwd: Path | None, env: Environment, pid_file: Path, log: Path) -> None:
        self.launches.append(Launch(list(argv), cwd, env, pid_file, log))
        self._pid_files.pop(pid_file, None)
        self._start(pid_file, _Process(list(argv), alive=True, session=[]), None)

    def pid_of(self, pid_file: Path, marker: str) -> int | None:
        pid = self._pid_files.get(pid_file)
        if pid is None or not self.alive(pid):
            return None
        command_line = "".join(f"{arg} " for arg in self._processes[pid].argv)  # NUL-ended args, NULs read as spaces
        return pid if marker in command_line else None

    def stop(self, pid_file: Path, label: str, marker: str) -> None:
        self.stops.append(StopCall(pid_file, label, marker))
        if pid_file not in self._pid_files:
            return
        pid = self.pid_of(pid_file, marker)
        if pid is not None:
            self._processes[pid].alive = False
            self._processes[pid].session = []
        del self._pid_files[pid_file]

    def session_members(self, pid: int) -> list[int]:
        process = self._processes.get(pid)
        if process is None:
            return []
        return sorted(([pid] if process.alive else []) + process.session)

    def port_listening(self, port: int) -> bool:
        return port in self.listening

    def _start(self, pid_file: Path, process: _Process, pid: int | None) -> int:
        if pid is None:
            while self._next_pid in self._processes:
                self._next_pid += 1
            pid = self._next_pid
        elif pid in self._processes:
            raise ValueError(f"PID {pid} is in use")
        self._processes[pid] = process
        self._pid_files[pid_file] = pid
        return pid
