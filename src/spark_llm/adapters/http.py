"""HTTP as the Bash script's curl calls make it (kcurl, noauth_status, wait_ready), and the https requests of
`spark-llm pins check` (the Hugging Face API, image registries, GitHub, PyPI)."""

import http.client
import math
import socket
import ssl
import time
import urllib.parse
from collections.abc import Buffer, Mapping
from pathlib import Path

from spark_llm import __version__
from spark_llm.ports import HttpHead, HttpResponse

_CHUNK = 65536
# Every request names the program (GitHub's API refuses one without a User-Agent), nothing about the user.
USER_AGENT = f"spark-llm/{__version__}"


def _left(deadline: float) -> float:
    """Seconds until `deadline`; TimeoutError once it has passed."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("the request ran out of time")
    return remaining


class _DeadlineSocket(socket.socket):
    """A connected socket whose every blocking call may wait only until the request's deadline. http.client reads
    the status line, the headers and the body through the socket's makefile(), one recv_into per buffer it fills, and
    sends through sendall: with the time left set before each of them, a server that trickles a byte at a time cannot
    hold the request past the deadline (a plain socket timeout bounds each call, not their sum)."""

    def __init__(self, sock: socket.socket, deadline: float) -> None:
        super().__init__(sock.family, sock.type, sock.proto, fileno=sock.detach())
        self._deadline = deadline

    def _arm(self) -> None:
        self.settimeout(_left(self._deadline))

    def recv(self, bufsize: int, flags: int = 0, /) -> bytes:
        self._arm()
        return super().recv(bufsize, flags)

    def recv_into(self, buffer: Buffer, nbytes: int = 0, flags: int = 0, /) -> int:
        self._arm()
        return super().recv_into(buffer, nbytes, flags)

    def send(self, data: Buffer, flags: int = 0, /) -> int:
        self._arm()
        return super().send(data, flags)

    def sendall(self, data: Buffer, flags: int = 0, /) -> None:
        self._arm()
        super().sendall(data, flags)


class _DeadlineTlsSocket(ssl.SSLSocket):
    """_DeadlineSocket for https: OpenSSL reads and writes the socket itself, so the time left is set on the TLS
    socket before each of its blocking calls (the handshake, each read and write), each of which the socket timeout
    bounds as a whole. The context makes these (SSLContext.sslsocket_class); `_deadline` is set before the handshake."""

    _deadline: float = math.inf

    def _arm(self) -> None:
        self.settimeout(_left(self._deadline))

    def do_handshake(self, block: bool = False) -> None:
        self._arm()
        super().do_handshake(block)

    def recv(self, buflen: int = 1024, flags: int = 0) -> bytes:
        self._arm()
        return super().recv(buflen, flags)

    def recv_into(self, buffer: Buffer, nbytes: int | None = None, flags: int = 0) -> int:
        self._arm()
        return super().recv_into(buffer, nbytes, flags)

    def read(self, len: int = 1024, buffer: Buffer | None = None) -> bytes:
        self._arm()
        return super().read(len, buffer)

    def send(self, data: Buffer, flags: int = 0) -> int:
        self._arm()
        return super().send(data, flags)

    def sendall(self, data: Buffer, flags: int = 0) -> None:
        self._arm()
        super().sendall(data, flags)

    def write(self, data: Buffer) -> int:
        self._arm()
        return super().write(data)


class _Connection(http.client.HTTPConnection):
    """An HTTPConnection whose socket keeps the request's deadline (_DeadlineSocket)."""

    def __init__(self, host: str, port: int | None, deadline: float) -> None:
        super().__init__(host, port, timeout=_left(deadline))
        self._deadline = deadline

    def connect(self) -> None:
        sock = socket.create_connection((self.host, self.port), _left(self._deadline))
        self.sock = _DeadlineSocket(sock, self._deadline)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # as HTTPConnection.connect does


class _TlsConnection(http.client.HTTPSConnection):
    """An HTTPSConnection whose TLS socket keeps the request's deadline (_DeadlineTlsSocket), from the TCP connect
    through the handshake to the last byte. `tls` verifies the certificate and the host name."""

    def __init__(self, host: str, port: int | None, deadline: float, tls: ssl.SSLContext) -> None:
        super().__init__(host, port, timeout=_left(deadline), context=tls)
        self._deadline = deadline
        self._tls = tls

    def connect(self) -> None:
        sock = socket.create_connection((self.host, self.port), _left(self._deadline))
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            secure = self._tls.wrap_socket(sock, server_hostname=self.host, do_handshake_on_connect=False)
        except BaseException:
            sock.close()
            raise
        assert isinstance(secure, _DeadlineTlsSocket)  # the context's sslsocket_class (UrllibHttp)
        self.sock = secure
        secure._deadline = self._deadline
        secure.do_handshake()


def _tls_context(cafile: Path | None) -> ssl.SSLContext:
    """The default context (certificates and host names verified against the machine's trusted authorities), or one
    that trusts only `cafile`'s; its sockets keep the request's deadline."""
    tls = ssl.create_default_context(cafile=None if cafile is None else str(cafile))
    tls.sslsocket_class = _DeadlineTlsSocket
    return tls


def _headers(response: http.client.HTTPResponse) -> dict[str, str]:
    """The response's headers by lower-case name, a repeated one's values joined with `, `."""
    found: dict[str, str] = {}
    for name, value in response.getheaders():
        name = name.lower()
        found[name] = f"{found[name]}, {value}" if name in found else value
    return found


class UrllibHttp:
    """The Http port, built on http.client with urllib.parse for the URL rather than on urllib.request, which would
    follow redirects (turning a POST into a GET, and taking a key to wherever the redirect points) and take proxies
    from the process environment. Like the oracle's curl calls (no -L, no proxy for these local servers): no redirect
    is followed; `timeout` is a deadline for the whole request, as `--max-time` is, from connecting to the last byte,
    through TLS too (the name lookup aside: the local servers' URLs name an address or localhost, and a public
    source's lookup is the resolver's own); status 0 means no status line and headers came back (refused, reset,
    timed out, a certificate that does not verify, not a usable URL: anything but http:// and https://), as curl's
    `%{http_code}` is 000. Once they have come, a body cut short (closed or reset before its end, or the time running
    out) keeps that status with the part that came and is `incomplete`, as `curl -f` then fails. https verifies the
    certificate and the host name with the default context (the machine's trusted authorities); `cafile` replaces
    those with one file's (a test's own authority). Nothing is logged, and the key lives only in the request's
    header."""

    def __init__(self, *, cafile: Path | None = None) -> None:
        self._tls = _tls_context(cafile)

    def get(self, url: str, *, key: str | None = None, timeout: float) -> HttpResponse:
        status, _, body, incomplete = self._request("GET", url, None, key, {}, timeout)
        return HttpResponse(status, body, incomplete)

    def head(
        self, url: str, *, key: str | None = None, headers: Mapping[str, str] | None = None, timeout: float
    ) -> HttpHead:
        status, found, _, _ = self._request("HEAD", url, None, key, _no_bearer(headers), timeout)
        return HttpHead(status, found)

    def post_json(
        self,
        url: str,
        body: str,
        *,
        key: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float,
    ) -> HttpResponse:
        sent = {"Content-Type": "application/json", **_no_bearer(headers)}
        status, _, text, incomplete = self._request("POST", url, body.encode("utf-8"), key, sent, timeout)
        return HttpResponse(status, text, incomplete)

    def _request(
        self, method: str, url: str, body: bytes | None, key: str | None, headers: dict[str, str], timeout: float
    ) -> tuple[int, dict[str, str], str, bool]:
        deadline = time.monotonic() + timeout
        status, found, chunks, incomplete = 0, {}, [], False
        connection: http.client.HTTPConnection | None = None
        response: http.client.HTTPResponse | None = None
        try:
            parts = urllib.parse.urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname:
                return 0, {}, "", False
            if parts.scheme == "https":
                connection = _TlsConnection(parts.hostname, parts.port, deadline, self._tls)
            else:
                connection = _Connection(parts.hostname, parts.port, deadline)
            sent = {"Accept": "*/*", "User-Agent": USER_AGENT, **headers}
            if key is not None:
                sent["Authorization"] = f"Bearer {key}"
            connection.request(method, (parts.path or "/") + (f"?{parts.query}" if parts.query else ""), body, sent)
            response = connection.getresponse()
            status, found, incomplete = response.status, _headers(response), True
            while chunk := response.read1(_CHUNK):
                chunks.append(chunk)
            # The body ended: read to its last chunk or to the close (length None), or short of its Content-Length.
            incomplete = bool(response.length)
        except OSError, http.client.HTTPException, ValueError:
            pass  # what came stands; no status line at all is status 0
        finally:
            if response is not None:
                response.close()
            if connection is not None:
                connection.close()
        return status, found, b"".join(chunks).decode("utf-8", errors="replace"), incomplete


def _no_bearer(headers: Mapping[str, str] | None) -> dict[str, str]:
    extra = dict(headers or {})
    if any(name.lower() == "authorization" for name in extra):
        raise ValueError("a bearer value goes in key=, never in headers")
    return extra
