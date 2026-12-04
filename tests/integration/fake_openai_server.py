"""A fake OpenAI-compatible server: the stand-in for a model server in the integration tests (design, Test-first).

Like veloGB10 it has no key option: it answers every request, so what refuses a request without the key is whatever
stands in front of it (the key proxy). It records each request it gets, so a test can see what reached it (and that
no Authorization header did).

Routes:
  GET  /health                  200 `ok`
  GET  /v1/models               200, one model (the served name)
  POST /v1/chat/completions     200 a one-choice completion; with `"stream": true` a server-sent event stream with no
                                Content-Length (chunked), `stream_events` events `stream_gap_s` seconds apart, each
                                flushed as it is written
  POST /v1/echo                 200 with the request body's size and SHA-256 (large uploads)
  anything else                 404
"""

import contextlib
import hashlib
import json
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@dataclass(frozen=True)
class Seen:
    method: str
    path: str
    headers: dict[str, str]  # names in lower case
    body: bytes


@dataclass
class FakeOpenAI:
    """The server, on 127.0.0.1 at a free port, until `stop`."""

    served: str = "fake-model"
    stream_events: int = 5
    stream_gap_s: float = 0.3
    seen: list[Seen] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._httpd.daemon_threads = True
        self._httpd.block_on_close = False
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                self._answer()

            def do_POST(self) -> None:
                self._answer()

            def _answer(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                headers = {name.lower(): value for name, value in self.headers.items()}
                server.seen.append(Seen(self.command, self.path, headers, body))
                route = (self.command, self.path.split("?", 1)[0])
                if route == ("GET", "/health"):
                    self._json(200, "ok")
                elif route == ("GET", "/v1/models"):
                    self._json(200, {"object": "list", "data": [{"id": server.served, "object": "model"}]})
                elif route == ("POST", "/v1/chat/completions"):
                    request = json.loads(body or b"{}")
                    if request.get("stream"):
                        self._stream()
                    else:
                        choice = {"index": 0, "message": {"role": "assistant", "content": "pong"}}
                        self._json(200, {"object": "chat.completion", "model": server.served, "choices": [choice]})
                elif route == ("POST", "/v1/echo"):
                    self._json(200, {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()})
                else:
                    self._json(404, {"error": {"message": f"no route {self.command} {self.path}"}})

            def _json(self, status: int, value: object) -> None:
                data = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _stream(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                with contextlib.suppress(OSError):
                    for number in range(server.stream_events):
                        event = f"data: {json.dumps({'n': number, 't': time.monotonic()})}\n\n".encode()
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(event), event))
                        self.wfile.flush()
                        time.sleep(server.stream_gap_s)
                    done = b"data: [DONE]\n\n"
                    self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(done), done))
                    self.wfile.flush()

        return Handler


@contextlib.contextmanager
def fake_openai(
    *, served: str = "fake-model", stream_events: int = 5, stream_gap_s: float = 0.3
) -> Iterator[FakeOpenAI]:
    """A FakeOpenAI for the length of a `with` block."""
    server = FakeOpenAI(served=served, stream_events=stream_events, stream_gap_s=stream_gap_s)
    try:
        yield server
    finally:
        server.stop()
