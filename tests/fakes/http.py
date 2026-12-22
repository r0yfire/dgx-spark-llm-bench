"""FakeHttp: the Http port with answers scripted per method and URL (HEAD's with the headers it answers)."""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import pytest

from spark_llm.ports import HttpHead, HttpResponse
from tests.fakes.answers import Answers

type Method = Literal["GET", "POST", "HEAD"]


class HiddenKey:
    """A bearer value as the fake keeps it: equal to the key itself (and to another HiddenKey of it), hashed like it,
    and shown only as a fingerprint, so no repr, assertion diff or error message prints a key."""

    __slots__ = ("_value",)
    _value: str

    def __init__(self, value: str) -> None:
        object.__setattr__(self, "_value", value)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("a HiddenKey cannot be changed")

    def __eq__(self, other: object) -> bool:
        if isinstance(other, HiddenKey):
            return self._value == other._value
        if isinstance(other, str):
            return self._value == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._value)

    def __repr__(self) -> str:
        return f"<key sha256:{hashlib.sha256(self._value.encode()).hexdigest()[:12]}>"

    __str__ = __repr__


def _hidden(key: str | HiddenKey | None) -> HiddenKey | None:
    return key if key is None or isinstance(key, HiddenKey) else HiddenKey(key)


@dataclass(frozen=True)
class Request:
    """A request the fake got. `key` is kept as a HiddenKey (a str given here becomes one): it compares equal to the
    key, and shows only its fingerprint."""

    method: Method
    url: str
    key: str | HiddenKey | None
    body: str | None
    headers: dict[str, str]
    timeout: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", _hidden(self.key))


def _with(key: str | HiddenKey | None) -> str:
    return "without a key" if key is None else "with a key"  # never the key itself


class FakeHttp:
    """HTTP with answers scripted per (method, URL, key): the key a request sends (None: none) is matched exactly, so
    a keyed request never takes a keyless answer or the reverse, and the auth probe's wrong key is a key of its own.
    Anything unscripted fails the test. Status 0 scripts a refused connection, `incomplete` a body cut short, `headers`
    a HEAD answer's headers (by lower-case name; a HEAD answer has no body). A bearer value in `headers` is refused, as
    the port says: it goes in `key`. A request's own headers are recorded, never matched. Keys are never shown:
    unused(), the requests and every message hold a fingerprint (HiddenKey)."""

    def __init__(self) -> None:
        self.requests: list[Request] = []
        self._answers: Answers[tuple[Method, str, HiddenKey | None], HttpResponse | HttpHead] = Answers()

    def answer(
        self,
        method: Method,
        url: str,
        status: int,
        body: str = "",
        *,
        key: str | None = None,
        incomplete: bool = False,
        repeat: bool = False,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        if method == "HEAD":
            if body or incomplete:
                raise ValueError("a HEAD answer has headers and no body")
            answer: HttpResponse | HttpHead = HttpHead(status, {name.lower(): v for name, v in (headers or {}).items()})
        elif headers is not None:
            raise ValueError("only a HEAD answer is scripted with headers")
        else:
            answer = HttpResponse(status, body, incomplete)
        self._answers.add((method, url, _hidden(key)), answer, repeat=repeat)

    def unused(self) -> list[tuple[Method, str, HiddenKey | None]]:
        return self._answers.unused()

    def get(self, url: str, *, key: str | None = None, timeout: float) -> HttpResponse:
        response = self._request(Request("GET", url, key, None, {}, timeout))
        assert isinstance(response, HttpResponse)
        return response

    def head(
        self, url: str, *, key: str | None = None, headers: Mapping[str, str] | None = None, timeout: float
    ) -> HttpHead:
        if any(name.lower() == "authorization" for name in headers or {}):
            raise ValueError("a bearer value goes in key=, never in headers")
        response = self._request(Request("HEAD", url, key, None, dict(headers or {}), timeout))
        assert isinstance(response, HttpHead)
        return response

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
        response = self._request(Request("POST", url, key, body, dict(headers or {}), timeout))
        assert isinstance(response, HttpResponse)
        return response

    def _request(self, request: Request) -> HttpResponse | HttpHead:
        self.requests.append(request)
        key = (request.method, request.url, _hidden(request.key))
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
