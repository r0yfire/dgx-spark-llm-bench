"""HTTP as the Bash script's curl calls make it (kcurl, noauth_status, wait_ready)."""

import http.client
import time
import urllib.parse
from collections.abc import Mapping

from spark_llm.ports import HttpResponse

_CHUNK = 65536


def _left(deadline: float) -> float:
    """Seconds until `deadline`; TimeoutError once it has passed."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("the request ran out of time")
    return remaining


class UrllibHttp:
    """The Http port, built on http.client with urllib.parse for the URL rather than on urllib.request, which would
    follow redirects (turning a POST into a GET) and take proxies from the process environment. Like the oracle's curl
    calls (no -L, no proxy for these local servers): no redirect is followed; `timeout` bounds the whole request, as
    `--max-time` does, from connecting to the last byte; status 0 means no status line came back (refused, reset,
    timed out, not a usable URL), as curl's `%{http_code}` is 000. Once a status line has come, a body cut short
    (reset, or the time running out) keeps that status with the part that came, as `%{http_code}` does. Nothing is
    logged, and the key lives only in the request's header."""

    def get(self, url: str, *, key: str | None = None, timeout: float) -> HttpResponse:
        return self._request("GET", url, None, key, {}, timeout)

    def post_json(
        self,
        url: str,
        body: str,
        *,
        key: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float,
    ) -> HttpResponse:
        extra = dict(headers or {})
        if any(name.lower() == "authorization" for name in extra):
            raise ValueError("a bearer value goes in key=, never in headers")
        sent = {"Content-Type": "application/json", **extra}
        return self._request("POST", url, body.encode("utf-8"), key, sent, timeout)

    def _request(
        self, method: str, url: str, body: bytes | None, key: str | None, headers: dict[str, str], timeout: float
    ) -> HttpResponse:
        deadline = time.monotonic() + timeout
        status, chunks = 0, []
        connection: http.client.HTTPConnection | None = None
        response: http.client.HTTPResponse | None = None
        try:
            parts = urllib.parse.urlsplit(url)
            kind = {"http": http.client.HTTPConnection, "https": http.client.HTTPSConnection}.get(parts.scheme)
            if kind is None or not parts.hostname:
                return HttpResponse(0, "")
            connection = kind(parts.hostname, parts.port, timeout=_left(deadline))
            connection.connect()
            sock = connection.sock  # kept: a response that closes the connection takes it off `connection`
            if sock is None:
                return HttpResponse(0, "")
            sock.settimeout(_left(deadline))
            sent = {"Accept": "*/*", **headers}
            if key is not None:
                sent["Authorization"] = f"Bearer {key}"
            connection.request(method, (parts.path or "/") + (f"?{parts.query}" if parts.query else ""), body, sent)
            sock.settimeout(_left(deadline))
            response = connection.getresponse()
            status = response.status
            while True:
                sock.settimeout(_left(deadline))
                chunk = response.read1(_CHUNK)
                if not chunk:
                    break
                chunks.append(chunk)
        except (OSError, http.client.HTTPException, ValueError):
            pass  # what came stands; no status line at all is status 0
        finally:
            if response is not None:
                response.close()
            if connection is not None:
                connection.close()
        return HttpResponse(status, b"".join(chunks).decode("utf-8", errors="replace"))
