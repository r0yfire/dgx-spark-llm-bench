"""Running the package on a case: `spark-llm` through its composition seam (cli.main(argv, env=..., ports=...)), in
this process, on its own copy of the case's tree.

The adapters are the real ones where the stubs already stand in for the machine, and recording ones where they
cannot:
  Commands   the real SubprocessCommands with the case's environment: its PATH holds only the stubs and the allowed
             tools, and the tree's executables are stubs, so the same bash stubs (stubs/stub.sh) record and answer the
             package's programs as they do the oracle's
  Files      the real LocalFiles behind a guard: no change outside the case folder; /usr/local/cuda reads the case's
             machine folder (the same fact bash_runner.sh gives the oracle)
  Http       WorldHttp: an `http` record and the world's answer (world.http_answer), never a socket
  Clock      fixed at the world's instant; sleep records a `sleep` and returns at once
  Processes  LinuxProcesses (its pgrep, pkill and ss go to the stubs; /proc is real), with launch replaced by the
             harness's recorder and dummy (stubs/helpers.py), the same one the oracle's native_launch gets
  Console    the real TerminalConsole, on the case's stdin, stdout and stderr
For the run, file descriptors 0, 1 and 2 are the case's files (so a program the package runs writes where the oracle's
would), the working folder is the case's, the umask is 022, and any socket connect raises (recorded as a harness
error): the package side opens no socket.

PACKAGE_REPO is where the package's copies of auth-proxy.py and speedtest.py are ({REPO} on this side); today the
repository root's, until a task moves them into the package and changes it.
"""

import contextlib
import io
import os
import signal
import socket
import sys
import traceback
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from spark_llm import cli
from spark_llm.adapters import LinuxProcesses, LocalFiles, SubprocessCommands, TerminalConsole
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from spark_llm.ports import HttpResponse
from spark_llm.settings import Settings
from tests.parity import harness, materialize, trace, world
from tests.parity import scenario as scenarios
from tests.parity.stubs import helpers
from tests.parity.trace import HarnessError, Result

if TYPE_CHECKING:
    from collections.abc import Mapping

    from tests.parity.cases import Case

PACKAGE_REPO = Path(__file__).resolve().parents[2]
CUDA = Path("/usr/local/cuda")
_main = cli.main


def _problem(side: materialize.Side, text: str) -> None:
    with open(side.errors, "a") as errors:
        errors.write(f"harness: {text}\n")


class GuardedFiles(LocalFiles):
    """LocalFiles that refuses to change anything outside the case folder, and reads /usr/local/cuda from the case's
    machine folder."""

    def __init__(self, side: materialize.Side) -> None:
        self._side = side

    def _map(self, path: Path) -> Path:
        if path == CUDA or CUDA in path.parents:
            return self._side.root / "machine" / path.relative_to("/")
        return path

    def _writable(self, path: Path) -> Path:
        normal = Path(os.path.normpath(path))
        if self._side.root not in normal.parents:
            _problem(self._side, f"the package would change {path}, outside the case folder")
            raise PermissionError(f"parity: {path} is outside the case folder")
        return path

    def exists(self, path: Path) -> bool:
        return super().exists(self._map(path))

    def is_file(self, path: Path) -> bool:
        return super().is_file(self._map(path))

    def is_dir(self, path: Path) -> bool:
        return super().is_dir(self._map(path))

    def is_executable(self, path: Path) -> bool:
        return super().is_executable(self._map(path))

    def is_symlink(self, path: Path) -> bool:
        return super().is_symlink(self._map(path))

    def write_text(self, path: Path, text: str, *, mode: int | None = None) -> None:
        super().write_text(self._writable(path), text, mode=mode)

    def mkdir(self, path: Path) -> None:
        super().mkdir(self._writable(path))

    def remove(self, path: Path) -> None:
        super().remove(self._writable(path))

    def remove_tree(self, path: Path) -> None:
        super().remove_tree(self._writable(path))

    def rename(self, source: Path, target: Path) -> None:
        super().rename(self._writable(source), self._writable(target))

    def symlink(self, target: Path, link: Path) -> None:
        super().symlink(target, self._writable(link))

    def chmod(self, path: Path, mode: int) -> None:
        super().chmod(self._writable(path), mode)


class WorldHttp:
    """The Http port answered from the case's world, each request recorded as the curl stub records the oracle's."""

    def __init__(self, side: materialize.Side) -> None:
        self._side = side

    def _request(self, method: str, url: str, key: str | None, body: str, timeout: float) -> HttpResponse:
        tokens = trace.tokens_for(self._side)
        auth = "none" if key is None else tokens.normalize(key)
        helpers.write_record(
            self._side.trace,
            {
                "kind": ["http"],
                "method": [method],
                "url": [url],
                "auth": [auth],
                "content_type": ["application/json" if method == "POST" else ""],
                "body": [body],
                "timeout": [f"{timeout:g}"],
                "proxy": [""],
            },
        )
        answer = world.http_answer(self._side, method, tokens.normalize(url), auth)
        if answer is None:
            with open(self._side.errors, "a") as errors:
                errors.write(f"no world answer for http {method} {tokens.normalize(url)} (auth {auth})\n")
            return HttpResponse(0, "")
        return HttpResponse(*answer)

    def get(self, url: str, *, key: str | None = None, timeout: float) -> HttpResponse:
        return self._request("GET", url, key, "", timeout)

    def post_json(
        self,
        url: str,
        body: str,
        *,
        key: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float,
    ) -> HttpResponse:
        if headers and any(name.lower() == "authorization" for name in headers):
            raise ValueError("a bearer value goes in `key`, never in `headers`")
        return self._request("POST", url, key, body, timeout)


class WorldClock:
    """The world's instant; sleeping is recorded and takes no time."""

    def __init__(self, side: materialize.Side) -> None:
        self._side = side
        self._now = 1000.0

    def monotonic(self) -> float:
        return self._now

    def sleep(self, seconds: float) -> None:
        helpers.write_record(self._side.trace, {"kind": ["sleep"], "seconds": [f"{seconds:g}"]})
        self._now += seconds

    def now(self) -> datetime:
        return datetime.strptime(scenarios.NOW, "%Y-%m-%dT%H:%M:%S%z")


class RecordingProcesses:
    """LinuxProcesses, with launch recorded and a dummy started in the server's place."""

    def __init__(self, inner: LinuxProcesses, side: materialize.Side, *, dry_run: bool) -> None:
        self._inner = inner
        self._side = side
        self._dry_run = dry_run

    def launch(self, argv: list[str], *, cwd: Path | None, env: Environment, pid_file: Path, log: Path) -> None:
        if self._dry_run:
            raise SparkLlmError(f"internal: launching {argv[0]} under --dry-run")
        for folder in ([] if cwd is None else [cwd]) + [log.parent, pid_file.parent]:
            if not folder.is_dir():
                raise FileNotFoundError(2, "No such file or directory", str(folder))
        helpers.record_launch(
            self._side.root, argv, cwd=cwd or Path.cwd(), env=env.as_dict(), pid_file=pid_file, log=log
        )

    def pid_of(self, pid_file: Path, marker: str) -> int | None:
        return self._inner.pid_of(pid_file, marker)

    def stop(self, pid_file: Path, label: str, marker: str) -> None:
        self._inner.stop(pid_file, label, marker)

    def session_members(self, pid: int) -> list[int]:
        return self._inner.session_members(pid)

    def port_listening(self, port: str) -> bool:
        return self._inner.port_listening(port)


def ports_factory(side: materialize.Side) -> cli.PortsFactory:
    def build(settings: Settings) -> cli.Ports:
        console = TerminalConsole(yes=settings.yes)
        commands = SubprocessCommands(Environment.inherit(settings.env))
        files = GuardedFiles(side)
        clock = WorldClock(side)
        inner = LinuxProcesses(commands, files, clock, console, dry_run=settings.dry_run)
        processes = RecordingProcesses(inner, side, dry_run=settings.dry_run)
        return cli.Ports(commands, files, WorldHttp(side), clock, console, processes)

    return build


@contextlib.contextmanager
def _no_sockets(side: materialize.Side) -> Iterator[None]:
    original = socket.socket.connect, socket.socket.connect_ex

    def refuse(self: socket.socket, address: object) -> None:
        _problem(side, f"the package side opened a socket to {address!r}")
        raise OSError("parity: the package side opens no socket")

    socket.socket.connect = refuse  # type: ignore[method-assign,assignment]
    socket.socket.connect_ex = refuse  # type: ignore[method-assign,assignment]
    try:
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex = original  # type: ignore[method-assign]


@contextlib.contextmanager
def _as_the_case(side: materialize.Side) -> Iterator[None]:
    """Standard streams, working folder and umask of the case, for the duration of the run."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(fd) for fd in (0, 1, 2)]
    streams = sys.stdin, sys.stdout, sys.stderr
    cwd = os.getcwd()
    with open(side.input, "rb") as stdin, open(side.out, "ab") as out, open(side.err, "ab") as err:
        for fd, stream in ((0, stdin), (1, out), (2, err)):
            os.dup2(stream.fileno(), fd)
    sys.stdin = open(0, encoding="utf-8", closefd=False)  # noqa: SIM115 - restored below
    sys.stdout = open(1, "w", encoding="utf-8", buffering=1, closefd=False)  # noqa: SIM115
    sys.stderr = open(2, "w", encoding="utf-8", buffering=1, closefd=False)  # noqa: SIM115
    os.chdir(side.work)
    old_mask = os.umask(0o022)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.umask(old_mask)
        os.chdir(cwd)
        sys.stdin, sys.stdout, sys.stderr = streams
        for fd, copy in zip((0, 1, 2), saved, strict=True):
            os.dup2(copy, fd)
            os.close(copy)


def run(case: Case, work: Path) -> Result:
    """Run the case's command in the package, on its own case folder `work`/package."""
    root = work / "package"
    root.mkdir(parents=True)
    with harness.dummies_killed(root) as killed:
        prepared = harness.prepare(case, root, "package", PACKAGE_REPO)
        side = prepared.side
        status = _run([side.resolve(arg) for arg in case.package_argv()], prepared.env, side)
        result = trace.collect("package", side, prepared.before, status)
    result.dummies = killed
    return result


class _TooLong(BaseException):
    """Raised by the alarm when the package runs longer than TIMEOUT (a BaseException: no `except Exception` in the
    package can swallow it)."""


TIMEOUT = 120


@contextlib.contextmanager
def _time_limit(seconds: int) -> Iterator[None]:
    def ring(signum: int, frame: object) -> None:
        raise _TooLong

    old = signal.signal(signal.SIGALRM, ring)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _run(argv: list[str], env: Mapping[str, str], side: materialize.Side) -> int:
    try:
        with _as_the_case(side), _no_sockets(side), _time_limit(TIMEOUT):
            try:
                return _main(argv, env=env, ports=ports_factory(side))
            except Exception:  # the package's crash is its output, as Python prints it: a difference, not ours
                text = io.StringIO()
                traceback.print_exc(file=text)
                sys.stderr.write(text.getvalue())
                return 1
    except _TooLong:
        raise HarnessError(f"the package ran longer than {TIMEOUT} s: {' '.join(argv)}") from None
