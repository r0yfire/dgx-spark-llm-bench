"""UrllibHttp uses no proxy. With every proxy variable of the environment naming a loopback "trap" listener (the proxy a
client that honors them would use: urllib's own lookup returns it), each request still reaches its own server
directly, over http and https, and the trap sees no connection at all. The Bash tool's curl honored those variables
(tests/parity/INTENTIONAL_DIFFERENCES.md, http-client-no-proxy); docs/security.md and docs/pins.md cite this test.
Loopback only."""

import contextlib
import socket
import threading
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field

import pytest

from spark_llm.adapters import UrllibHttp
from spark_llm.ports import HttpResponse
from tests.integration.test_adapters.test_http import Seen, Tls, server, tls, tls_server  # noqa: F401 - fixtures

PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
NO_PROXY_VARIABLES = ("NO_PROXY", "no_proxy")  # unset, so nothing exempts 127.0.0.1 from the proxy


@dataclass
class Trap:
    """A loopback listener posing as the environment's proxy: what each connection to it sent first."""

    url: str
    connections: list[bytes] = field(default_factory=list)


@pytest.fixture
def trap(monkeypatch: pytest.MonkeyPatch) -> Iterator[Trap]:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.settimeout(0.1)
    found = Trap(f"http://127.0.0.1:{listener.getsockname()[1]}")
    stop = threading.Event()

    def accept() -> None:
        while not stop.is_set():
            try:
                connection, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with connection:  # what it sent first (a proxy request line, or a TLS hello), then closed: no answer
                connection.settimeout(1)
                first = b""
                with contextlib.suppress(OSError):
                    first = connection.recv(200)
                found.connections.append(first)

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    for name in PROXY_VARIABLES:
        monkeypatch.setenv(name, found.url)
    for name in NO_PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    yield found
    stop.set()
    thread.join(timeout=10)
    assert not thread.is_alive(), "the trap's thread outlived its test"
    listener.close()


def test_the_trap_is_the_proxy_a_client_that_honors_the_environment_would_use(trap: Trap) -> None:
    proxies = urllib.request.getproxies()

    assert (proxies.get("http"), proxies.get("https")) == (trap.url, trap.url)
    assert not urllib.request.proxy_bypass("127.0.0.1")


def test_an_http_request_goes_to_its_server_not_to_the_environments_proxy(
    server: tuple[str, list[Seen]],  # noqa: F811 - the fixture
    trap: Trap,
) -> None:
    url, seen = server
    http = UrllibHttp()

    got = (
        http.get(f"{url}/ok", timeout=5),
        http.post_json(f"{url}/ok", "{}", timeout=5),
        http.head(f"{url}/ok", timeout=5).status,
    )

    assert trap.connections == []  # what the trap got, first: a proxy-form request line, if any
    assert got == (HttpResponse(200, "hello"), HttpResponse(200, "hello"), 200)
    assert [(s.method, s.path) for s in seen] == [("GET", "/ok"), ("POST", "/ok"), ("HEAD", "/ok")]  # not proxy form


def test_an_https_request_goes_to_its_server_not_to_the_environments_proxy(
    tls_server: tuple[str, list[Seen]],  # noqa: F811 - the fixture
    tls: Tls,  # noqa: F811 - the fixture
    trap: Trap,
) -> None:
    url, seen = tls_server
    http = UrllibHttp(cafile=tls.ca)

    got = (
        http.get(f"{url}/ok", timeout=5),
        http.post_json(f"{url}/ok", "{}", timeout=5),
        http.head(f"{url}/ok", timeout=5).status,
    )

    assert trap.connections == []  # a TLS hello sent to the trap, if any
    assert got == (HttpResponse(200, "hello"), HttpResponse(200, "hello"), 200)
    assert [(s.method, s.path) for s in seen] == [("GET", "/ok"), ("POST", "/ok"), ("HEAD", "/ok")]
