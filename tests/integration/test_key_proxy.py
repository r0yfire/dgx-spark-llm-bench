"""The key proxy for real: KeyProxySidecar starts the package's auth-proxy.py with LinuxProcesses, in front of the
fake OpenAI-compatible server, with the key file ApiKey.ensure() wrote; readiness and the key check run against it
with UrllibHttp.

Each test has its own state folder under pytest's tmp_path and listens on 127.0.0.1 only: the proxy on the gate's
free PORT (or a free port when the gate gave none), the fake server on a port the system picks. Never 8000-8002,
where a model may be serving. The key ApiKey makes is never shown, even by a failing test: Proxied keeps it out of its
repr, and assertions compare keys as HiddenKey values held in names (a fingerprint) or check a plain bool computed
first (tests/unit/test_no_key_in_failures.py)."""

import contextlib
import hashlib
import http.client
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.adapters import LinuxProcesses, LocalFiles, SubprocessCommands, SystemClock, UrllibHttp
from spark_llm.core.apikey import ApiKey
from spark_llm.core.context import Ctx
from spark_llm.core.proxy import SCRIPT, KeyProxySidecar
from spark_llm.core.pythons import system_python3
from spark_llm.core.serving import wait_ready
from spark_llm.environment import Environment
from spark_llm.errors import EngineExited, SparkLlmError
from spark_llm.paths import StatePaths
from spark_llm.registry import Registry
from spark_llm.settings import Settings
from tests.fakes import ConsoleLine, FakeConsole
from tests.fakes.http import HiddenKey
from tests.integration.fake_openai_server import FakeOpenAI, fake_openai
from tests.integration.test_adapters import LINUX, ORACLE_DIR, wait_for

pytestmark = LINUX
LABEL = "veloGB10's key proxy"
MAX_BODY = 64 << 20  # auth-proxy.py's default --max-body


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def proxy_port() -> str:
    port = os.environ.get("PORT") or str(free_port())
    assert port not in ("8000", "8001", "8002"), "the tests never take a port a model may be serving on"
    return port


def real_ctx(home: Path, console: FakeConsole) -> Ctx:
    env = {"PATH": os.environ["PATH"], "HOME": str(home.parent), "SPARK_LLM_HOME": str(home)}
    settings = Settings.from_env({**env, "PORT": proxy_port(), "BIND": "127.0.0.1"}, yes=False, dry_run=False)
    commands, files, clock = SubprocessCommands(Environment.inherit(settings.env)), LocalFiles(), SystemClock()
    processes = LinuxProcesses(commands, files, clock, console, dry_run=False)
    ports = cli.Ports(commands, files, UrllibHttp(), clock, console, processes)
    return Ctx.build(settings, StatePaths(settings.home), ports, Registry.load())


@dataclass
class Proxied:
    ctx: Ctx
    console: FakeConsole
    proxy: KeyProxySidecar
    server: FakeOpenAI
    key: str = field(repr=False)

    @property
    def port(self) -> int:
        return int(self.ctx.settings.port)

    def connection(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)

    def request(
        self, method: str, path: str, *, key: str | None = None, body: bytes | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        connection = self.connection()
        headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {key}"} if key else {})
        try:
            connection.request(method, path, body, headers)
            response = connection.getresponse()
            return response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
        finally:
            connection.close()


def kill_leftovers(mark: str) -> None:
    """Kill any process whose command line holds `mark` (this test's state folder), read from /proc."""
    for entry in Path("/proc").iterdir():
        with contextlib.suppress(OSError):
            if entry.name.isdigit() and mark.encode() in (entry / "cmdline").read_bytes():
                os.kill(int(entry.name), signal.SIGKILL)


@pytest.fixture
def proxied(tmp_path: Path) -> Iterator[Proxied]:
    home = tmp_path / "spark-llm"
    console = FakeConsole()
    ctx = real_ctx(home, console)
    with fake_openai(served="Fake-Model") as server:
        ApiKey(ctx).ensure()  # the key file the proxy reads: written by the package, never by the test
        ctx.files.mkdir(ctx.paths.logs)
        proxy = KeyProxySidecar(ctx, pid_name=".velogb10-proxy.pid", log_name="velogb10-proxy.log",
                                upstream_port=server.port)  # fmt: skip
        proxy.start()
        try:
            up = wait_for(lambda: UrllibHttp().get(f"http://127.0.0.1:{ctx.settings.port}/health", timeout=1).status)
            assert up, f"the proxy did not come up; its log:\n{proxy.log.read_text(errors='replace')}"
            yield Proxied(ctx, console, proxy, server, ApiKey(ctx).read())
        finally:
            proxy.stop(LABEL)
            kill_leftovers(str(home))


def test_proxy_refuses_without_key(proxied: Proxied) -> None:
    wrong = "sk-local-" + secrets.token_hex(16)

    for method, path, body in (("GET", "/v1/models", None), ("POST", "/v1/chat/completions", b"{}")):
        for key in (None, wrong, "spark-llm-probe-wrong-key"):
            status, headers, reply = proxied.request(method, path, key=key, body=body)
            assert status == 401
            assert headers["www-authenticate"] == "Bearer"
            assert json.loads(reply)["error"]["code"] == "invalid_api_key"
    assert proxied.server.seen == [s for s in proxied.server.seen if s.path == "/health"]  # nothing got through

    status, _, reply = proxied.request("GET", "/v1/models", key=proxied.key)

    assert status == 200
    assert json.loads(reply)["data"][0]["id"] == "Fake-Model"
    [models] = [s for s in proxied.server.seen if s.path == "/v1/models"]
    assert "authorization" not in models.headers  # the key stops at the proxy


def test_proxy_reads_the_key_file_apikey_wrote(proxied: Proxied) -> None:
    text = proxied.ctx.files.read_text(proxied.ctx.paths.key_file)

    got, want = HiddenKey(proxied.key), HiddenKey(text.strip())
    assert got == want
    assert text.startswith("sk-local-")
    assert os.stat(proxied.ctx.paths.key_file).st_mode & 0o777 == 0o600
    assert proxied.request("GET", "/v1/models", key=proxied.key)[0] == 200
    pid = proxied.ctx.procs.pid_of(proxied.proxy.pid_file, KeyProxySidecar.MARKER)
    assert pid is not None
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    key_in_argv = proxied.key.encode() in b" ".join(argv)
    assert not key_in_argv  # the key file's path, never the key
    assert argv[argv.index(b"--key-file") + 1] == str(proxied.ctx.paths.key_file).encode()


def test_proxy_streams_sse_unbuffered(proxied: Proxied) -> None:
    connection = proxied.connection()
    body = json.dumps({"model": "Fake-Model", "messages": [], "stream": True})
    connection.request("POST", "/v1/chat/completions", body, {"Authorization": f"Bearer {proxied.key}"})
    response = connection.getresponse()
    arrivals: list[tuple[float, float]] = []  # (sent by the server, read here), on this process's monotonic clock
    buffer = b""
    try:
        assert response.status == 200
        assert response.getheader("Content-Type") == "text/event-stream"
        while piece := response.read1(65536):
            buffer += piece
            while b"\n\n" in buffer:
                event, buffer = buffer.split(b"\n\n", 1)
                if event != b"data: [DONE]":
                    arrivals.append((json.loads(event.removeprefix(b"data: "))["t"], time.monotonic()))
    finally:
        connection.close()

    assert len(arrivals) == proxied.server.stream_events
    delays = [read - sent for sent, read in arrivals]
    assert max(delays) < proxied.server.stream_gap_s / 2, delays  # each event as it was sent, not in one batch
    assert arrivals[-1][1] - arrivals[0][1] > proxied.server.stream_gap_s * (len(arrivals) - 2)


def test_proxy_body_limit_413(proxied: Proxied) -> None:
    connection = proxied.connection()
    try:
        connection.putrequest("POST", "/v1/echo")
        connection.putheader("Authorization", f"Bearer {proxied.key}")
        connection.putheader("Content-Length", str(MAX_BODY + 1))
        connection.endheaders()  # the body is never sent: the length alone is refused
        response = connection.getresponse()
        assert response.status == 413
        assert json.loads(response.read())["error"]["code"] == "body_too_large"
    finally:
        connection.close()
    assert [s for s in proxied.server.seen if s.path == "/v1/echo"] == []

    data = secrets.token_bytes(1 << 20)
    status, _, reply = proxied.request("POST", "/v1/echo", key=proxied.key, body=data)

    assert status == 200
    assert json.loads(reply) == {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def test_proxy_health_open(proxied: Proxied) -> None:
    for path in ("/health", "/health?probe=1"):
        status, _, reply = proxied.request("GET", path)
        assert (status, json.loads(reply)) == (200, "ok")

    assert proxied.request("POST", "/health", body=b"{}")[0] == 401  # only GET /health is open
    assert proxied.request("GET", "/healthz")[0] == 401


def test_proxy_copy_matches_oracle(proxied: Proxied) -> None:
    oracle = (ORACLE_DIR / "auth-proxy.py").read_bytes()

    assert proxied.proxy.script() == SCRIPT
    assert SCRIPT.read_bytes() == oracle
    assert proxied.proxy.sha256() == hashlib.sha256(oracle).hexdigest()


def test_proxy_runs_on_the_python3_outside_the_package_environment(proxied: Proxied) -> None:
    # The tests run as the package does under `uv run`: in its own virtual environment, first on PATH. The venv's
    # python3 is a link to uv's CPython outside it, so the property is checked on the resolved interpreters: the
    # proxy's is not this one, and it is the first python3 on PATH once the venv's bin folder is left out, found here
    # without the package's own lookup.
    assert sys.prefix != sys.base_prefix, "the integration tests run in the package's virtual environment"
    pid = proxied.ctx.procs.pid_of(proxied.proxy.pid_file, KeyProxySidecar.MARKER)
    assert pid is not None
    interpreter = os.path.realpath(f"/proc/{pid}/exe")
    own_bin = os.path.realpath(Path(sys.prefix) / "bin")
    outside = [p for p in os.environ["PATH"].split(os.pathsep) if p.startswith("/") and os.path.realpath(p) != own_bin]
    independent = shutil.which("python3", path=os.pathsep.join(outside))
    expected = system_python3(proxied.ctx)

    assert interpreter != os.path.realpath(sys.executable)  # not the package's own interpreter
    assert independent is not None and expected is not None
    assert interpreter == os.path.realpath(independent) == os.path.realpath(expected)


def test_proxy_alive_and_stop(proxied: Proxied) -> None:
    pid = proxied.ctx.procs.pid_of(proxied.proxy.pid_file, KeyProxySidecar.MARKER)
    assert proxied.proxy.alive() and pid is not None

    proxied.proxy.stop(LABEL)

    assert not proxied.proxy.alive()
    assert not proxied.proxy.pid_file.exists()
    assert not Path(f"/proc/{pid}").exists() or b"auth-proxy.py" not in Path(f"/proc/{pid}/cmdline").read_bytes()
    assert proxied.console.lines == [ConsoleLine("say", f"Stopping {LABEL}")]
    assert "auth-proxy listening on 127.0.0.1:" in proxied.proxy.log.read_text()


def test_wait_ready_and_auth_check_through_the_proxy(proxied: Proxied) -> None:
    def check_alive() -> None:
        if not proxied.proxy.alive():
            raise EngineExited("auth-proxy.py exited", lambda: proxied.proxy.show_log_tail(20))

    def on_fail() -> None:
        pytest.fail("the proxy served a request without the key")

    wait_ready(proxied.ctx, model="flashnext-abl", served="Fake-Model", engine_name="velogb10", must_refuse=[],
               check_alive=check_alive, on_fail=on_fail)  # fmt: skip

    assert proxied.console.texts("say")[-2:] == [
        "Auth check passed: requests without a valid key are refused (/v1/chat/completions and other inference paths)",
        f"Ready: http://127.0.0.1:{proxied.port}/v1  (model: Fake-Model, engine: velogb10)",
    ]
    [chat] = [s for s in proxied.server.seen if s.path == "/v1/chat/completions"]
    assert json.loads(chat.body) == {"model": "Fake-Model", "messages": [{"role": "user", "content": "ping"}],
                                     "max_tokens": 1}  # fmt: skip


def test_wait_ready_prints_the_tail_of_a_proxy_that_exited(proxied: Proxied, capfd: pytest.CaptureFixture[str]) -> None:
    pid = proxied.ctx.procs.pid_of(proxied.proxy.pid_file, KeyProxySidecar.MARKER)
    assert pid is not None and pid > 1  # never os.kill(0, ...): that is this test's own process group
    os.kill(pid, signal.SIGTERM)
    assert wait_for(lambda: not proxied.proxy.alive())

    def check_alive() -> None:
        if not proxied.proxy.alive():
            raise EngineExited(
                "auth-proxy.py exited", lambda: proxied.proxy.show_log_tail(20), lambda: proxied.proxy.stop(LABEL)
            )

    capfd.readouterr()
    with pytest.raises(SparkLlmError, match=r"^auth-proxy\.py exited$"):
        wait_ready(proxied.ctx, model="flashnext-abl", served="Fake-Model", engine_name="velogb10", must_refuse=[],
                   check_alive=check_alive, on_fail=lambda: None)  # fmt: skip

    kinds = [line.kind for line in proxied.console.lines]
    assert kinds == ["say", "say"]  # waiting, then the cleanup's stale-PID line; the tail is tail's own output
    assert proxied.console.lines[1].text.startswith(f"{LABEL}: not running (removing the stale PID file ")
    tail = subprocess.run(["tail", "-20", str(proxied.proxy.log)], capture_output=True, text=True).stdout
    assert "auth-proxy listening on 127.0.0.1:" in tail
    assert capfd.readouterr().out == tail  # exactly what tail prints, printed by tail
