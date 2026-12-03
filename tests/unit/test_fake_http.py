"""FakeHttp: answers per method, URL and key, never a bearer value in headers."""

import secrets

import pytest

from spark_llm.ports import HttpResponse
from tests.fakes import FakeHttp, Request

UNSCRIPTED = pytest.fail.Exception  # what a strict fake raises: a test failure, never caught by `except Exception`


def test_fake_http_answers_scripted_requests_and_records_them() -> None:
    http = FakeHttp()
    key = secrets.token_hex(16)
    http.answer("GET", "http://127.0.0.1:8000/v1/models", 401)
    http.answer("GET", "http://127.0.0.1:8000/v1/models", 200, '{"data": []}', key=key)
    http.answer("POST", "http://127.0.0.1:8000/v1/chat/completions", 0)  # a refused connection

    assert http.get("http://127.0.0.1:8000/v1/models", timeout=2) == HttpResponse(status=401, body="")
    assert http.get("http://127.0.0.1:8000/v1/models", key=key, timeout=2).status == 200
    response = http.post_json("http://127.0.0.1:8000/v1/chat/completions", "{}", headers={"X-Probe": "1"}, timeout=5)
    assert response == HttpResponse(status=0, body="")
    assert http.requests == [
        Request(method="GET", url="http://127.0.0.1:8000/v1/models", key=None, body=None, headers={}, timeout=2),
        Request(method="GET", url="http://127.0.0.1:8000/v1/models", key=key, body=None, headers={}, timeout=2),
        Request(
            method="POST",
            url="http://127.0.0.1:8000/v1/chat/completions",
            key=None,
            body="{}",
            headers={"X-Probe": "1"},
            timeout=5,
        ),
    ]
    assert http.unused() == []


def test_fake_http_unscripted_request_fails() -> None:
    http = FakeHttp()
    http.answer("POST", "http://127.0.0.1:8000/v1/models", 200)

    with pytest.raises(UNSCRIPTED, match=r"unscripted request: GET http://127.0.0.1:8000/v1/models"):
        http.get("http://127.0.0.1:8000/v1/models", timeout=1)
    assert http.unused() == [("POST", "http://127.0.0.1:8000/v1/models", None)]


CHAT = "http://127.0.0.1:8000/v1/chat/completions"
WRONG_KEY = "spark-llm-probe-wrong-key"  # spark-llm.sh noauth_status


def test_fake_http_matches_the_key_exactly() -> None:
    key = secrets.token_hex(16)
    http = FakeHttp()
    http.answer("POST", CHAT, 200, '{"choices": []}', key=key)  # readiness, with the key
    http.answer("POST", CHAT, 401)  # the probe without a key
    http.answer("POST", CHAT, 401, key=WRONG_KEY)  # the probe with a wrong key

    # in another order than scripted, each request still gets its own answer
    assert http.post_json(CHAT, "{}", key=WRONG_KEY, timeout=60).status == 401
    assert http.post_json(CHAT, "{}", timeout=60).status == 401
    assert http.post_json(CHAT, "{}", key=key, timeout=600).status == 200
    assert http.unused() == []


def test_fake_http_a_keyed_request_never_takes_a_keyless_answer() -> None:
    key = secrets.token_hex(16)
    http = FakeHttp()
    http.answer("POST", CHAT, 401)
    http.answer("GET", "http://127.0.0.1:8000/v1/models", 200, key=key)

    with pytest.raises(UNSCRIPTED, match=r"unscripted request: POST .*/v1/chat/completions with a key"):
        http.post_json(CHAT, "{}", key=key, timeout=60)
    http.answer("POST", CHAT, 401, key=WRONG_KEY)
    with pytest.raises(UNSCRIPTED, match=r"scripted for this URL: without a key, with another key$") as raised:
        http.post_json(CHAT, "{}", key=key, timeout=60)
    assert key not in str(raised.value)  # a key is described, never printed
    http.post_json(CHAT, "{}", key=WRONG_KEY, timeout=60)
    with pytest.raises(UNSCRIPTED, match=r"unscripted request: GET .*/v1/models without a key"):
        http.get("http://127.0.0.1:8000/v1/models", timeout=5)
    assert http.unused() == [("POST", CHAT, None), ("GET", "http://127.0.0.1:8000/v1/models", key)]


def test_fake_http_refuses_a_bearer_value_in_headers() -> None:
    http = FakeHttp()

    with pytest.raises(ValueError, match="key="):
        http.post_json(CHAT, "{}", headers={"authorization": f"Bearer {WRONG_KEY}"}, timeout=60)
    assert http.requests == []


def test_fake_http_repeating_answer() -> None:
    http = FakeHttp()
    http.answer("GET", "http://h/health", 0, repeat=True)

    assert [http.get("http://h/health", timeout=1).status for _ in range(3)] == [0, 0, 0]
