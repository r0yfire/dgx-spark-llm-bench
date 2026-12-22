"""UrllibHttp against a local HTTP server: curl's statuses, no redirect, one deadline; HEAD; and https, against a
local TLS server whose certificate a certificate authority made for the test signed (trusted by that test only)."""

import contextlib
import os
import secrets
import shutil
import socket
import ssl
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import spark_llm
from spark_llm.adapters import UrllibHttp
from spark_llm.ports import HttpHead, HttpResponse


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

        def do_HEAD(self) -> None:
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
                if self.command == "HEAD":
                    return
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


# ---------------------------------------------------------------- HEAD (pins check: a registry's manifests)


def test_http_head_gives_the_status_and_the_headers(server: tuple[str, list[Seen]]) -> None:
    url, seen = server

    head = UrllibHttp().head(f"{url}/ok", headers={"Accept": "application/x-a, application/x-b"}, timeout=5)

    assert head.status == 200
    assert head.headers["content-length"] == "5"  # names in lower case
    assert (seen[0].method, seen[0].headers["accept"]) == ("HEAD", "application/x-a, application/x-b")
    assert UrllibHttp().head(f"http://127.0.0.1:{free_port()}/x", timeout=5) == HttpHead(0, {})


def test_http_head_sends_the_key_and_refuses_a_bearer_value_in_headers(server: tuple[str, list[Seen]]) -> None:
    url, seen = server
    key = secrets.token_hex(16)

    denied = UrllibHttp().head(f"{url}/denied", key=key, timeout=5)
    assert denied.status == 401
    sent = seen[0].headers["authorization"] == f"Bearer {key}"
    assert sent
    with pytest.raises(ValueError, match="key"):
        UrllibHttp().head(f"{url}/ok", headers={"Authorization": "Bearer x"}, timeout=5)


def test_http_head_joins_a_repeated_header(raw: Callable[[Callable[[socket.socket], None]], str]) -> None:
    url = raw(lambda c: c.sendall(b"HTTP/1.1 401 No\r\nWWW-Authenticate: Bearer a=1\r\nwww-authenticate: Basic b=2\r\n"
                                  b"Content-Length: 0\r\n\r\n"))  # fmt: skip

    assert UrllibHttp().head(url, timeout=5) == HttpHead(401, {"www-authenticate": "Bearer a=1, Basic b=2",
                                                               "content-length": "0"})  # fmt: skip


def test_http_names_the_program_it_is(server: tuple[str, list[Seen]]) -> None:
    # GitHub's API refuses a request without a User-Agent; it names the program, nothing about the user
    url, seen = server

    UrllibHttp().get(f"{url}/ok", timeout=5)

    assert seen[0].headers["user-agent"] == f"spark-llm/{spark_llm.__version__}"


# ---------------------------------------------------------------- https (pins check: the public sources)


@dataclass(frozen=True)
class Tls:
    """A certificate authority made for one test, in its temporary folder, and a certificate it signed for 127.0.0.1:
    trusted by that test only (`UrllibHttp(cafile=ca)`), never by the machine."""

    ca: Path
    cert: Path
    key: Path


@pytest.fixture
def tls(tmp_path: Path) -> Tls:
    openssl = shutil.which("openssl")
    assert openssl is not None, "the https tests make their certificates with openssl"
    folder = tmp_path / "tls"
    folder.mkdir()
    # Configuration files of the test's own (not the machine's openssl.cnf), with the extensions the default
    # context's strict checks want (VERIFY_X509_STRICT): an authority that may sign, a leaf for 127.0.0.1 only
    (folder / "ca.cnf").write_text(
        "[req]\ndistinguished_name = dn\nx509_extensions = ext\nprompt = no\n[dn]\nCN = pins test CA\n"
        "[ext]\nbasicConstraints = critical, CA:TRUE\nkeyUsage = critical, keyCertSign, cRLSign\n"
        "subjectKeyIdentifier = hash\nauthorityKeyIdentifier = keyid:always\n"
    )
    (folder / "leaf.cnf").write_text("[req]\ndistinguished_name = dn\nprompt = no\n[dn]\nCN = 127.0.0.1\n")
    (folder / "leaf.ext").write_text(
        "subjectAltName = IP:127.0.0.1\nbasicConstraints = critical, CA:FALSE\n"
        "keyUsage = critical, digitalSignature\nextendedKeyUsage = serverAuth\n"
        "subjectKeyIdentifier = hash\nauthorityKeyIdentifier = keyid\n"
    )
    key = ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes"]
    for argv in (
        [openssl, "req", "-x509", "-config", "ca.cnf", *key, "-keyout", "ca.key", "-out", "ca.pem", "-days", "1"],
        [openssl, "req", "-new", "-config", "leaf.cnf", *key, "-keyout", "leaf.key", "-out", "leaf.csr"],
        [openssl, "x509", "-req", "-in", "leaf.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-set_serial", "2",
         "-days", "1", "-extfile", "leaf.ext", "-out", "leaf.pem"],
    ):  # fmt: skip
        subprocess.run(argv, cwd=folder, check=True, capture_output=True, env={"PATH": os.environ["PATH"]})
    return Tls(folder / "ca.pem", folder / "leaf.pem", folder / "leaf.key")


@pytest.fixture
def tls_server(server: tuple[str, list[Seen]], tls: Tls) -> Iterator[tuple[str, list[Seen]]]:
    """The same handler as `server`, behind TLS on 127.0.0.1."""
    _, seen = server
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    context.load_cert_chain(tls.cert, tls.key)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.settimeout(0.1)  # Linux wakes no accept() when its socket is closed: the loop looks at `stop` instead
    stop = threading.Event()
    threads: list[threading.Thread] = []

    def start(target: Callable[..., None], *args: object) -> None:
        thread = threading.Thread(target=target, args=args, daemon=True)
        threads.append(thread)
        thread.start()

    def accept() -> None:
        while not stop.is_set():
            try:
                connection, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            connection.settimeout(None)
            start(relay, connection)

    def copy(source: socket.socket, target: socket.socket) -> None:
        # to the end of what `source` sends, then the end of `target`'s writing: the other side sees it at once
        with contextlib.suppress(OSError):
            while chunk := source.recv(65536):
                target.sendall(chunk)
        with contextlib.suppress(OSError):
            target.shutdown(socket.SHUT_WR)

    def relay(connection: socket.socket) -> None:
        # TLS terminated here, the bytes passed to the plain server and back, each way as they come: one handler for
        # both schemes. The client closing ends the plain connection, so no thread outlives its test.
        with contextlib.suppress(OSError), connection, context.wrap_socket(connection, server_side=True) as secure:
            port = int(server[0].rsplit(":", 1)[1])
            with socket.create_connection(("127.0.0.1", port)) as plain:
                plain.settimeout(10)
                secure.settimeout(10)
                start(copy, secure, plain)
                copy(plain, secure)

    start(accept)
    yield f"https://127.0.0.1:{listener.getsockname()[1]}", seen
    stop.set()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive(), "a thread of the TLS server outlived its test"
    listener.close()


def test_https_gets_and_posts_when_the_certificate_is_trusted(tls_server: tuple[str, list[Seen]], tls: Tls) -> None:
    url, seen = tls_server
    http = UrllibHttp(cafile=tls.ca)

    assert http.get(f"{url}/ok", timeout=5) == HttpResponse(200, "hello")
    assert http.post_json(f"{url}/error", "{}", timeout=5) == HttpResponse(500, "boom")
    assert http.head(f"{url}/ok", timeout=5).status == 200
    assert [(s.method, s.path) for s in seen] == [("GET", "/ok"), ("POST", "/error"), ("HEAD", "/ok")]


def test_https_refuses_a_certificate_it_does_not_trust(tls_server: tuple[str, list[Seen]]) -> None:
    # The default context verifies: the test's own authority is not one the machine trusts, so nothing is sent
    url, seen = tls_server

    assert UrllibHttp().get(f"{url}/ok", timeout=5) == HttpResponse(0, "")
    refused = UrllibHttp().head(f"{url}/ok", key=secrets.token_hex(8), timeout=5)
    assert refused == HttpHead(0, {})
    assert seen == []


def test_https_checks_the_name_the_certificate_is_for(tls_server: tuple[str, list[Seen]], tls: Tls) -> None:
    # Signed for 127.0.0.1 only: the same server reached as localhost is refused
    url, seen = tls_server

    assert UrllibHttp(cafile=tls.ca).get(url.replace("127.0.0.1", "localhost") + "/ok", timeout=5).status == 0
    assert seen == []


def test_https_timeout_bounds_the_whole_request(tls: Tls, raw_tls: Callable[..., str]) -> None:
    # The deadline of the http:// path, through TLS: a body that trickles stops at the deadline
    url = raw_tls(b"x" * 50, 0.1, at_once=b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n")
    started = time.monotonic()

    response = UrllibHttp(cafile=tls.ca).get(f"{url}/v1/models", timeout=1)

    assert time.monotonic() - started < 2
    assert response.status == 200 and response.incomplete
    assert 0 < len(response.body) < 50


def test_https_timeout_bounds_a_handshake_that_never_ends(tls: Tls) -> None:
    # A server that accepts the connection and never answers the TLS hello: status 0 at the deadline
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    try:
        started = time.monotonic()
        response = UrllibHttp(cafile=tls.ca).get(f"https://127.0.0.1:{listener.getsockname()[1]}/", timeout=1)
        assert time.monotonic() - started < 2
        assert response == HttpResponse(0, "")
    finally:
        listener.close()


def test_https_timeout_bounds_headers_that_trickle(tls: Tls, raw_tls: Callable[..., str]) -> None:
    url = raw_tls(b"HTTP/1.1 200 OK\r\nX-Slow: " + b"x" * 60 + b"\r\nContent-Length: 0\r\n\r\n", 0.1)
    started = time.monotonic()

    assert UrllibHttp(cafile=tls.ca).head(url, timeout=1) == HttpHead(0, {})
    assert time.monotonic() - started < 1.5


@pytest.fixture
def raw_tls(tls: Tls) -> Iterator[Callable[..., str]]:
    """A one-shot TLS server on 127.0.0.1 that answers a request with `at_once`, then `data` one byte every `gap`
    seconds."""
    listeners: list[socket.socket] = []
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    context.load_cert_chain(tls.cert, tls.key)

    threads: list[threading.Thread] = []

    def serve(data: bytes, gap: float, *, at_once: bytes = b"") -> str:
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listeners.append(listener)

        def accept() -> None:
            with contextlib.suppress(OSError):
                connection, _ = listener.accept()
                with connection, context.wrap_socket(connection, server_side=True) as secure:
                    secure.recv(65536)
                    secure.sendall(at_once)
                    for byte in data:
                        secure.sendall(bytes([byte]))
                        time.sleep(gap)

        threads.append(threading.Thread(target=accept, daemon=True))
        threads[-1].start()
        return f"https://127.0.0.1:{listener.getsockname()[1]}"

    yield serve
    for thread in threads:  # each accepted its one connection; the client gone, its next write fails
        thread.join(timeout=10)
        assert not thread.is_alive(), "a thread of the TLS server outlived its test"
    for listener in listeners:
        listener.close()
