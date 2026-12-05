"""Native servers on Linux, started, found and stopped as spark-llm.sh does it (native_launch, native_pid,
session_gone, native_stop)."""

import errno
import os
import re
import subprocess
import threading
from pathlib import Path

from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from spark_llm.ports import Clock, Commands, Console, Files

# native_launch's own wrapper, word for word. The shell writes "PID START" into the PID file ($0), START being field 22
# of /proc/PID/stat, then execs the server, so the PID is the server's and, under setsid, its session's.
_WRAPPER = 'read -r s < "/proc/$$/stat"; s=${s##*) }; read -ra f <<<"$s"; echo "$$ ${f[19]}" > "$0"; exec "$@"'
_DIGITS = re.compile(r"[0-9]+")
_PROC = Path("/proc")


def _start_field(stat: str) -> str:
    """Field 22 of a /proc/PID/stat line, counted after the last ") " as proc_start does; "" when there is none."""
    fields = stat.rsplit(") ", 1)[-1].split()
    return fields[19] if len(fields) > 19 else ""


class LinuxProcesses:
    """The Processes port. PID files and /proc are read through `files`, pgrep, pkill and ss run as `commands`
    queries (the Bash script calls them directly, also under --dry-run, guarding pkill with its own check, as here),
    leaving on the terminal what the script leaves there (pkill's output, the stderr of pgrep and ss), the waits go
    through `clock`, and the messages, word for word native_stop's, through `console`.

    A launched server is a child of this process, where in Bash it is the child of a shell that reaps it: a thread
    waits for each one, so a server that exits is reaped at once instead of staying a zombie (which pgrep -s would
    keep finding, making a stop wait 75 s and fail)."""

    def __init__(self, commands: Commands, files: Files, clock: Clock, console: Console, *, dry_run: bool) -> None:
        self._commands = commands
        self._files = files
        self._clock = clock
        self._console = console
        self._dry_run = dry_run

    def launch(self, argv: list[str], *, cwd: Path | None, env: Environment, pid_file: Path, log: Path) -> None:
        if self._dry_run:  # every start returns before native_launch under --dry-run
            raise SparkLlmError(f"internal: launching {argv[0]} under --dry-run")
        for folder in ([] if cwd is None else [cwd]) + [log.parent, pid_file.parent]:
            self._require_folder(folder)
        self._files.remove(pid_file)
        # The wrapper's shell adds PWD and SHLVL=0, as the oracle's does (scrub_env removed the caller's).
        command = ["setsid", "bash", "-c", _WRAPPER, str(pid_file), *argv]
        with open(log, "wb") as output:
            try:
                server = subprocess.Popen(
                    command,
                    cwd=cwd,
                    env=env.as_dict(),
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                )
            except OSError as error:  # the oracle's subshell prints its failed exec into the log; no PID file comes
                output.write(f"setsid: {error.strerror}\n".encode())
            else:
                threading.Thread(target=server.wait, name=f"reap {server.pid}", daemon=True).start()
        for _ in range(5):
            if self._has_content(pid_file):
                break
            self._clock.sleep(1)

    def pid_of(self, pid_file: Path, marker: str) -> int | None:
        if not self._has_content(pid_file):
            return None
        pid, start = self._fields(pid_file)
        if not _DIGITS.fullmatch(pid):
            return None
        try:
            current = _start_field(self._files.read_bytes(_PROC / pid / "stat").decode("utf-8", "replace"))
        except OSError:
            return None
        if start and start != current:  # older PID files hold no start time: the marker decides alone
            return None
        try:
            command = self._files.read_bytes(_PROC / pid / "cmdline")
        except OSError:
            return None
        # tr '\0' ' ' < /proc/PID/cmdline, inside $(...): every argument ends with a space, trailing newlines go
        if marker.encode("utf-8", "surrogateescape") not in command.replace(b"\0", b" ").rstrip(b"\n"):
            return None
        return int(pid)

    def stop(self, pid_file: Path, label: str, marker: str) -> None:
        if not self._has_content(pid_file):
            return
        pid = self.pid_of(pid_file, marker)
        if pid is None:
            old, _ = self._fields(pid_file)
            left = ""
            # The leader is gone but its session lives on: its PID cannot have been reused while the session
            # exists, so these are most likely the server's own children. Report them; do not guess and kill.
            if _DIGITS.fullmatch(old) and not self._files.exists(_PROC / old):
                found = self._commands.query(["pgrep", "-s", old], show_stderr=True).stdout  # | paste -sd' ' -
                left = " ".join(found.removesuffix("\n").split("\n")) if found else ""
            if left:
                self._console.say(
                    f"{label}: its server is gone, but processes of its session {old} are still running ({left}). "
                    f"Check: ps -o pid,args -s {old}"
                )
            if self._dry_run:
                self._console.say(f"{label}: not running (dry run: would remove the stale PID file {pid_file})")
                return
            self._console.say(f"{label}: not running (removing the stale PID file {pid_file})")
            self._files.remove(pid_file)
            return
        if self._dry_run:
            self._console.say(f"(dry run: would stop {label}, pid {pid}, and every process in its session)")
            return
        self._console.say(f"Stopping {label}")
        self._commands.query(["pkill", "-TERM", "-s", str(pid)], show_stdout=True, show_stderr=True)  # || true
        if not self._session_gone(pid, 60):
            self._console.say(f"{label} did not exit within 60 s; sending SIGKILL")
            self._commands.query(["pkill", "-KILL", "-s", str(pid)], show_stdout=True, show_stderr=True)
            if not self._session_gone(pid, 15):
                raise SparkLlmError(f"{label} (session {pid}) is still running after SIGKILL: ps -o pid,args -s {pid}")
        self._files.remove(pid_file)

    def session_members(self, pid: int) -> list[int]:
        found = self._commands.query(["pgrep", "-s", str(pid)]).stdout
        return sorted(int(line) for line in found.split() if _DIGITS.fullmatch(line))

    def port_listening(self, port: str) -> bool:
        listing = self._commands.query(["ss", "-ltn", f"( sport = :{port} )"], show_stderr=True)
        return "LISTEN" in listing.stdout  # | grep -q LISTEN

    def _session_gone(self, pid: int, seconds: int) -> bool:
        """session_gone: polls `pgrep -s` once a second for `seconds`, then once more."""
        for _ in range(seconds):
            if not self._in_session(pid):
                return True
            self._clock.sleep(1)
        return not self._in_session(pid)

    def _in_session(self, pid: int) -> bool:
        """`pgrep -s "$1" >/dev/null`: its stdout dropped, its stderr on the terminal."""
        return self._commands.query(["pgrep", "-s", str(pid)], show_stderr=True).returncode == 0

    def _has_content(self, path: Path) -> bool:
        """`[ -s path ]`."""
        try:
            return self._files.is_file(path) and self._files.size(path) > 0
        except FileNotFoundError:
            return False

    def _fields(self, pid_file: Path) -> tuple[str, str]:
        """`read -r pid st _ < "$pid_file" || true`: the first two blank-separated fields of the first line."""
        try:
            line = self._files.read_bytes(pid_file).split(b"\n", 1)[0].decode("utf-8", "replace")
        except OSError:
            return "", ""
        fields = [*re.split(r"[ \t]+", line.strip(" \t")), ""]
        return fields[0], fields[1]

    def _require_folder(self, folder: Path) -> None:
        """Raise what starting a program there, or opening a file in it, raises when `folder` is not a folder."""
        if self._files.is_dir(folder):
            return
        if self._files.exists(folder):
            raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(folder))
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(folder))
