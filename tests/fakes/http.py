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


class FakeHttp:
    """HTTP with scripted answers per (method, URL); anything else fails the test. Status 0 scripts a refused
    connection."""

    def __init__(self) -> None:
        self.requests: list[Request] = []
        self._answers: Answers[tuple[Method, str], HttpResponse] = Answers()

    def answer(self, method: Method, url: str, status: int, body: str = "", *, repeat: bool = False) -> None:
        self._answers.add((method, url), HttpResponse(status, body), repeat=repeat)

    def unused(self) -> list[tuple[Method, str]]:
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
        return self._request(Request("POST", url, key, body, dict(headers or {}), timeout))

    def _request(self, request: Request) -> HttpResponse:
        self.requests.append(request)
        response = self._answers.take((request.method, request.url))
        if response is None:
            why = self._answers.why_none((request.method, request.url))
            pytest.fail(f"unscripted request: {request.method} {request.url}{why}")
        return response
