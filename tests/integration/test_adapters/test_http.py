"""UrllibHttp against a local HTTP server: curl's statuses, no redirect, one deadline."""

import contextlib
import secrets
import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from spark_llm.adapters import UrllibHttp
from spark_llm.ports import HttpResponse


@dataclass
class Seen:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes


@pytest.fixture
def server() -> Iterator[tuple[str, list[Seen]]]:
    seen: list[Seen] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            self.answer()

        def do_POST(self) -> None:
            self.answer()

        def answer(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            seen.append(Seen(self.command, self.path, {k.lower(): v for k, v in self.headers.items()}, body))
            if self.path == "/empty":
                self.close_connection = True  # no reply at all
                return
            if self.path == "/slow":
                time.sleep(2)
            status, reply = {"/redirect": (302, b"moved"), "/error": (500, b"boom"), "/denied": (401, b"no key")}.get(
                self.path, (200, b"hello")
            )
            self.send_response(status)
            if status == 302:
                self.send_header("Location", "/ok")
            self.send_header("Content-Length", str(50 if self.path == "/trickle" else len(reply)))
            self.end_headers()
            with contextlib.suppress(OSError):
                if self.path != "/trickle":
                    self.wfile.write(reply)
                for _ in range(50 if self.path == "/trickle" else 0):
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.2)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    httpd.block_on_close = False
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", seen
    httpd.shutdown()
    httpd.server_close()


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def test_http_status_zero_when_refused() -> None:
    http = UrllibHttp()
    url = f"http://127.0.0.1:{free_port()}/v1/models"

    assert http.get(url, timeout=5) == HttpResponse(0, "")
    refused = http.post_json(url, "{}", key=secrets.token_hex(8), timeout=5)
    assert refused == HttpResponse(0, "")
    assert http.get("http://[::1", timeout=5) == HttpResponse(0, "")  # not even a URL: curl prints 000 too


def test_http_sends_the_key_as_a_bearer_header(server: tuple[str, list[Seen]]) -> None:
    url, seen = server
    key = secrets.token_hex(16)

    keyed = UrllibHttp().get(f"{url}/ok", key=key, timeout=5)
    assert keyed == HttpResponse(200, "hello")
    assert UrllibHttp().get(f"{url}/ok", timeout=5) == HttpResponse(200, "hello")

    sent = seen[0].headers["authorization"] == f"Bearer {key}"
    assert sent
    assert "authorization" not in seen[1].headers


def test_http_posts_json(server: tuple[str, list[Seen]]) -> None:
    url, seen = server
    body = '{"model":"m","messages":[{"role":"user","content":"ping"}],"max_tokens":1}'

    response = UrllibHttp().post_json(f"{url}/v1/chat/completions", body, headers={"X-Probe": "1"}, timeout=5)

    assert response == HttpResponse(200, "hello")
    assert (seen[0].method, seen[0].path, seen[0].body) == ("POST", "/v1/chat/completions", body.encode())
    assert (seen[0].headers["content-type"], seen[0].headers["x-probe"]) == ("application/json", "1")


def test_http_follows_no_redirect_and_returns_error_statuses(server: tuple[str, list[Seen]]) -> None:
    url, seen = server
    http = UrllibHttp()

    assert http.get(f"{url}/redirect", timeout=5) == HttpResponse(302, "moved")
    assert http.post_json(f"{url}/redirect", "{}", timeout=5) == HttpResponse(302, "moved")
    assert http.get(f"{url}/error", timeout=5) == HttpResponse(500, "boom")
    wrong = http.post_json(f"{url}/denied", "{}", key="spark-llm-probe-wrong-key", timeout=5)
    assert wrong == HttpResponse(401, "no key")
    assert [s.path for s in seen] == ["/redirect", "/redirect", "/error", "/denied"]  # /ok never asked


def test_http_refuses_a_bearer_value_in_headers(server: tuple[str, list[Seen]]) -> None:
    url, seen = server

    for name in ("Authorization", "authorization"):
        with pytest.raises(ValueError, match="key"):
            UrllibHttp().post_json(f"{url}/ok", "{}", headers={name: "Bearer x"}, timeout=5)
    assert seen == []


def test_http_no_reply_or_timeout_is_status_zero(server: tuple[str, list[Seen]]) -> None:
    url, _ = server
    http = UrllibHttp()

    assert http.get(f"{url}/empty", timeout=5) == HttpResponse(0, "")
    started = time.monotonic()
    assert http.get(f"{url}/slow", timeout=0.5) == HttpResponse(0, "")
    assert time.monotonic() - started < 1.5


def test_http_timeout_bounds_the_whole_request(server: tuple[str, list[Seen]]) -> None:
    # curl --max-time: the whole transfer. A status line came, so curl's %{http_code} is that status.
    url, _ = server
    started = time.monotonic()

    response = UrllibHttp().get(f"{url}/trickle", timeout=1)

    assert time.monotonic() - started < 2
    assert response.status == 200
    assert 0 < len(response.body) < 50
    assert response.incomplete  # curl -f fails (28), though %{http_code} is 200


@pytest.fixture
def raw() -> Iterator[Callable[[Callable[[socket.socket], None]], str]]:
    """A one-shot server on 127.0.0.1 that answers each connection with `reply(connection)`, for answers no HTTP
    server library sends: headers that trickle in, a body cut short. Returns its base URL."""
    listeners: list[socket.socket] = []

    def serve(reply: Callable[[socket.socket], None]) -> str:
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listeners.append(listener)

        def accept() -> None:
            with contextlib.suppress(OSError):
                connection, _ = listener.accept()
                with connection:
                    connection.recv(65536)  # the request
                    with contextlib.suppress(OSError):
                        reply(connection)

        threading.Thread(target=accept, daemon=True).start()
        return f"http://127.0.0.1:{listener.getsockname()[1]}"

    yield serve
    for listener in listeners:
        listener.close()


def trickle(data: bytes, gap: float) -> Callable[[socket.socket], None]:
    def reply(connection: socket.socket) -> None:
        for byte in data:
            connection.sendall(bytes([byte]))
            time.sleep(gap)

    return reply


def test_http_timeout_is_a_deadline_for_headers_that_trickle(
    raw: Callable[[Callable[[socket.socket], None]], str],
) -> None:
    # Each byte comes well within the timeout, so a per-read socket timeout would wait for all of them (about 6 s).
    url = raw(trickle(b"HTTP/1.1 200 OK\r\nX-Slow: " + b"x" * 60 + b"\r\nContent-Length: 0\r\n\r\n", 0.1))
    started = time.monotonic()

    response = UrllibHttp().get(f"{url}/v1/models", timeout=1)

    assert time.monotonic() - started < 1.5
    assert response.status == 0  # the headers never all came


def test_http_timeout_is_a_deadline_for_a_status_line_that_trickles(
    raw: Callable[[Callable[[socket.socket], None]], str],
) -> None:
    url = raw(trickle(b"HTTP/1.1 200 OK" + b" " * 60 + b"\r\n\r\n", 0.1))
    started = time.monotonic()

    assert UrllibHttp().post_json(f"{url}/x", "{}", timeout=1) == HttpResponse(0, "")
    assert time.monotonic() - started < 1.5


def test_http_body_shorter_than_its_length_is_incomplete(raw: Callable[[Callable[[socket.socket], None]], str]) -> None:
    url = raw(lambda c: c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n" + b"y" * 10))

    assert UrllibHttp().get(f"{url}/v1/models", timeout=5) == HttpResponse(200, "y" * 10, incomplete=True)


def test_http_chunked_body_cut_short_is_incomplete(raw: Callable[[Callable[[socket.socket], None]], str]) -> None:
    url = raw(lambda c: c.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n"))

    assert UrllibHttp().get(f"{url}/v1/models", timeout=5) == HttpResponse(200, "hello", incomplete=True)


def test_http_whole_bodies_are_complete(raw: Callable[[Callable[[socket.socket], None]], str]) -> None:
    chunked = raw(lambda c: c.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhi\r\n0\r\n\r\n"))
    to_close = raw(lambda c: c.sendall(b"HTTP/1.0 200 OK\r\n\r\nuntil the end"))  # no length: read to the close
    empty = raw(lambda c: c.sendall(b"HTTP/1.1 204 No Content\r\n\r\n"))

    assert UrllibHttp().get(chunked, timeout=5) == HttpResponse(200, "hi")
    assert UrllibHttp().get(to_close, timeout=5) == HttpResponse(200, "until the end")
    assert UrllibHttp().get(empty, timeout=5) == HttpResponse(204, "")


def test_http_reset_before_any_status_is_status_zero(raw: Callable[[Callable[[socket.socket], None]], str]) -> None:
    url = raw(lambda c: c.sendall(b"HTTP/1.1 2"))

    assert UrllibHttp().get(url, timeout=5) == HttpResponse(0, "")
