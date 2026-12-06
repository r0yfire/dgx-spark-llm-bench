"""Running the package on a case: `spark-llm` through its composition seam (cli.main(argv, env=..., ports=...)), in
this process, on its own copy of the case's tree.

The adapters are the real ones where the stubs already stand in for the machine, and recording ones where they
cannot:
  Commands   the real SubprocessCommands with the case's environment, behind GuardedCommands: its PATH holds only
             the stubs and the allowed tools, and the tree's executables are stubs, so the same bash stubs
             (stubs/stub.sh) record and answer the package's programs as they do the oracle's; a program the harness
             did not make (an absolute /usr/bin/docker, a file the package wrote or copied, any link but the harness's
             own tool links), or a name looked up through a PATH with an empty or relative entry, does not run and is a
             harness error
  Files      the real LocalFiles behind a guard: a change only in the state folder, HOME, the working folder and
             TMPDIR, checked against their physical paths as the harness laid them out (helpers.physical_tops), so
             never the harness's own files and never through a link out, whatever links the package makes (one at a
             writable folder's own name included); /usr/local/cuda reads the case's machine folder (the same fact
             bash_runner.sh gives the oracle)
  Http       WorldHttp: an `http` record and the world's answer (world.http_answer), never a socket
  Clock      fixed at the world's instant; sleep records a `sleep` and returns at once
  Processes  LinuxProcesses (its pgrep, pkill and ss go to the stubs; /proc is real), with launch replaced by the
             harness's recorder and dummy (stubs/helpers.py), the same one the oracle's native_launch gets; a launch
             whose PID file or log is not where a tool may write, or whose folder is outside the case folder, is
             refused and a harness error
An exception in these adapters' own code is a harness fault: recorded as a `harness:` error, so the case fails even
while its owner has not landed (the package's own exceptions are its output, a parity difference).
  Console    the real TerminalConsole, on the case's stdin, stdout and stderr
For the run, file descriptors 0, 1 and 2 are the case's files (so a program the package runs writes where the oracle's
would), the working folder is the case's, the umask is 022, and any socket connect raises (recorded as a harness
error): the package side opens no socket.

PACKAGE_REPO is {REPO} on this side: the repository root. The package's auth-proxy.py and speedtest.py are its own
copies (spark_llm/core/data/, spark_llm/benchmarks/speed/), which trace.Tokens shows as the oracle's
{REPO}/auth-proxy.py and {REPO}/speedtest.py.
"""

import contextlib
import io
import os
import re
import shutil
import signal
import socket
import sys
import traceback
from collections.abc import Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from spark_llm import cli
from spark_llm.adapters import LinuxProcesses, LocalFiles, SubprocessCommands, TerminalConsole
from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.ports import CommandResult, FileLock, HttpHead, HttpResponse, Quiet
from spark_llm.settings import Settings
from tests.parity import harness, materialize, trace, world
from tests.parity import scenario as scenarios
from tests.parity.stubs import helpers
from tests.parity.trace import HarnessError, Result

if TYPE_CHECKING:
    from tests.parity.cases import Case

PACKAGE_REPO = Path(__file__).resolve().parents[2]
CUDA = Path("/usr/local/cuda")
_main = cli.main


def _problem(side: materialize.Side, text: str) -> None:
    helpers.harness_error(side.root, text)


@contextlib.contextmanager
def _harness_code(side: materialize.Side, what: str) -> Iterator[None]:
    """Code of the harness's own adapters: any exception in it is a harness fault, recorded as a `harness:` line (so
    the case fails, even while its owner has not landed) before it goes on to the package."""
    try:
        yield
    except Exception as error:
        _problem(side, f"{what} failed: {type(error).__name__}: {error}")
        raise


def _inside(path: Path, side: materialize.Side, *, follow: bool = True) -> bool:
    return helpers.inside(path, side.root, follow=follow)  # the one case-folder test, shared with the oracle side


def _writable(path: Path, side: materialize.Side, *, follow: bool = True) -> bool:
    return helpers.writable(path, side.root, side.writable, follow=follow)  # shared with the oracle side's launch


class GuardedCommands:
    """SubprocessCommands that runs only what the harness made (helpers.runnable: its stubs, its own tool links and
    guards, the tree's stub nodes, each by path and identity): an absolute argv[0] elsewhere (/usr/bin/docker), a name
    the run's PATH does not find, a name looked up through a PATH with an empty or relative entry (the child would read
    it against its own folder), a file the package wrote or copied into the case folder, or any link but the harness's
    own tool links runs nothing and is a `harness:` error (status 126; `run` raises CommandFailed when `check`). A
    working folder outside the case folder, or a log that is not where a tool may write, is refused the same way,
    before anything is opened (a launch's rule)."""

    def __init__(self, inner: SubprocessCommands, env: Environment, side: materialize.Side) -> None:
        self._inner = inner
        self._env = env
        self._side = side

    def _allowed(self, argv: list[str], cwd: Path | None, env: Environment | None, log: Path | None = None) -> bool:
        """The launch's rule for a program: its folder inside the case folder and its log where a tool may write,
        written and physically (checked before anything is opened, so a log outside, or one of the harness's own files,
        is neither truncated nor appended to), and argv[0] one the harness made (helpers.runnable)."""
        for name, where, ok in (
            ("working folder", cwd, cwd is None or _inside(cwd, self._side)),
            ("log", log, log is None or _writable(log, self._side)),
        ):
            if not ok:
                _problem(
                    self._side,
                    f"the package would run {argv[0]} with its {name} {where}, outside the case folder "
                    "(or one of its own files)",
                )
                return False
        program = argv[0]
        if "/" in program:
            path: Path | None = (cwd or Path.cwd()) / program  # the child reads it against its folder, as here
        else:
            # The child's exec searches these folders (os.get_exec_path, as subprocess does) after changing into `cwd`,
            # so an empty or relative entry would name a folder under `cwd`, where shutil.which here would look under
            # this process's own folder: the program checked would not be the program run. Such a PATH is refused (as
            # the env and timeout stubs refuse it); with absolute entries only, both find the same file.
            search = os.get_exec_path((self._env if env is None else env).as_dict())
            relative = [entry for entry in search if not entry.startswith("/")]
            if relative:
                _problem(
                    self._side,
                    f"the package would run {program} with a PATH whose entry {relative[0]!r} is empty or relative: "
                    f"its exec would read it against the program's folder ({cwd or Path.cwd()}), so it is refused",
                )
                return False
            found = shutil.which(program, path=os.pathsep.join(search))
            path = None if found is None else Path(found)
        if path is not None and helpers.runnable(path, self._side.root):
            return True
        _problem(
            self._side,
            f"the package would run {program} ({path or 'not found on its PATH'}), outside the case folder or not "
            "made by the harness (its stubs, tool links, guards and the tree's stub nodes)",
        )
        return False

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
        if not self._allowed(argv, cwd, env):
            return CommandResult(126, "", f"parity: refused to run {argv[0]}\n")
        return self._inner.query(
            argv,
            cwd=cwd,
            env=env,
            input=input,
            timeout=timeout,
            stderr_to_stdout=stderr_to_stdout,
            input_file=input_file,
            show_stdout=show_stdout,
            show_stderr=show_stderr,
        )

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
        if not self._allowed(argv, cwd, env, log):
            if check:
                raise CommandFailed(list(argv), 126, "", shown=True)
            return 126
        return self._inner.run(
            argv,
            cwd=cwd,
            env=env,
            input=input,
            input_file=input_file,
            log=log,
            append=append,
            quiet=quiet,
            stdout_to_stderr=stdout_to_stderr,
            check=check,
            show_matching=show_matching,
        )

    def describe(self, text: str) -> None:
        self._inner.describe(text)

    def which(self, name: str) -> str | None:
        return self._inner.which(name)


class GuardedFiles(LocalFiles):
    """LocalFiles that changes only the state folder, HOME, the working folder and TMPDIR (helpers.writable: never the
    harness's own files, never through a link out), and reads /usr/local/cuda from the case's machine folder."""

    def __init__(self, side: materialize.Side) -> None:
        self._side = side

    def _map(self, path: Path) -> Path:
        if path == CUDA or CUDA in path.parents:
            return self._side.root / "machine" / path.relative_to("/")
        return path

    def _writable(self, path: Path, *, follow: bool = True) -> Path:
        """`path` when a change there stays where a tool may write, written and physically (helpers.writable);
        `follow` False for a change to the entry itself (remove, rename, a link being made)."""
        if not _writable(path, self._side, follow=follow):
            _problem(
                self._side,
                f"the package would change {path}, outside the case folder, through a link out, or among the "
                "harness's own files",
            )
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
        super().remove(self._writable(path, follow=False))

    def rename(self, source: Path, target: Path) -> None:
        super().rename(self._writable(source, follow=False), self._writable(target, follow=False))

    def symlink(self, target: Path, link: Path) -> None:
        super().symlink(target, self._writable(link, follow=False))  # the link may point out; not what is under it

    def lock(self, path: Path, *, wait: bool) -> FileLock | None:
        return super().lock(self._writable(path), wait=wait)  # it makes the file when missing


class WorldHttp:
    """The Http port answered from the case's world, each request recorded as the curl stub records the oracle's."""

    def __init__(self, side: materialize.Side) -> None:
        self._side = side

    def _request(self, method: str, url: str, key: str | None, body: str, timeout: float) -> HttpResponse:
        with _harness_code(self._side, f"WorldHttp {method} {url}"):
            return self._answer(method, url, key, body, timeout)

    def _answer(self, method: str, url: str, key: str | None, body: str, timeout: float) -> HttpResponse:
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

    def head(
        self, url: str, *, key: str | None = None, headers: Mapping[str, str] | None = None, timeout: float
    ) -> HttpHead:
        """Recorded as a GET is (`pins check` asks a registry's manifests; no case runs it, so the world answers
        none: status 0, an unanswered call). The world's answers have no headers."""
        if headers and any(name.lower() == "authorization" for name in headers):
            raise ValueError("a bearer value goes in `key`, never in `headers`")
        return HttpHead(self._request("HEAD", url, key, "", timeout).status, {})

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
        with _harness_code(self._side, "WorldClock.sleep"):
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
        folder = cwd or Path.cwd()
        for name, path, ok in (
            ("PID file", pid_file, _writable(pid_file, self._side)),
            ("log", log, _writable(log, self._side)),
            ("working folder", folder, _inside(folder, self._side)),
        ):
            if not ok:  # nothing is written, recorded or started
                _problem(
                    self._side,
                    f"the package would launch with its {name} {path}, outside the case folder "
                    "(or one of its own files)",
                )
                raise PermissionError(f"parity: a launch's {name} {path} is outside the case folder")
        for where in ([] if cwd is None else [cwd]) + [log.parent, pid_file.parent]:  # as LinuxProcesses.launch
            if not where.is_dir():
                raise FileNotFoundError(2, "No such file or directory", str(where))
        with _harness_code(self._side, f"the launch recorder for {argv[0]}"):
            helpers.record_launch(
                self._side.root,
                argv,
                cwd=folder,
                env=env.as_dict(),
                pid_file=pid_file,
                log=log,
                tops=self._side.writable,
            )

    def pid_of(self, pid_file: Path, marker: str) -> int | None:
        return self._inner.pid_of(pid_file, marker)

    def stop(self, pid_file: Path, label: str, marker: str) -> None:
        self._inner.stop(pid_file, label, marker)

    def port_listening(self, port: str) -> bool:
        return self._inner.port_listening(port)


def ports_factory(side: materialize.Side) -> cli.PortsFactory:
    def build(settings: Settings) -> cli.Ports:
        console = TerminalConsole(yes=settings.yes)
        env = Environment.inherit(settings.env)
        commands = GuardedCommands(SubprocessCommands(env), env, side)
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
