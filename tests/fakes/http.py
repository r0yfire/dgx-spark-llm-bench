"""FakeHttp: the Http port with answers scripted per method and URL."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import pytest

from spark_llm.ports import HttpResponse
from tests.fakes.answers import Answers

type Method = Literal["GET", "POST"]


@dataclass(frozen=True)
class Request:
    method: Method
    url: str
    key: str | None
    body: str | None
    headers: dict[str, str]
    timeout: float


def _with(key: str | None) -> str:
    return "without a key" if key is None else "with a key"  # never the key itself


class FakeHttp:
    """HTTP with answers scripted per (method, URL, key): the key a request sends (None: none) is matched exactly, so
    a keyed request never takes a keyless answer or the reverse, and the auth probe's wrong key is a key of its own.
    Anything unscripted fails the test. Status 0 scripts a refused connection. A bearer value in `headers` is refused,
    as the port says: it goes in `key`."""

    def __init__(self) -> None:
        self.requests: list[Request] = []
        self._answers: Answers[tuple[Method, str, str | None], HttpResponse] = Answers()

    def answer(
        self, method: Method, url: str, status: int, body: str = "", *, key: str | None = None, repeat: bool = False
    ) -> None:
        self._answers.add((method, url, key), HttpResponse(status, body), repeat=repeat)

    def unused(self) -> list[tuple[Method, str, str | None]]:
        return self._answers.unused()

    def get(self, url: str, *, key: str | None = None, timeout: float) -> HttpResponse:
        return self._request(Request("GET", url, key, None, {}, timeout))

    def post_json(
        self,
        url: str,
        body: str,
        *,
        key: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float,
    ) -> HttpResponse:
        if any(name.lower() == "authorization" for name in headers or {}):
            raise ValueError("a bearer value goes in key=, never in headers")
        return self._request(Request("POST", url, key, body, dict(headers or {}), timeout))

    def _request(self, request: Request) -> HttpResponse:
        self.requests.append(request)
        key = (request.method, request.url, request.key)
        response = self._answers.take(key)
        if response is None:
            near = [
                "with another key" if k is not None and request.key is not None else _with(k)
                for m, u, k in self._answers.scripted()
                if (m, u) == key[:2] and k != request.key
            ]
            pytest.fail(
                f"unscripted request: {request.method} {request.url} {_with(request.key)}{self._answers.why_none(key)}"
                + (f"; scripted for this URL: {', '.join(near)}" if near else "")
            )
        return response
