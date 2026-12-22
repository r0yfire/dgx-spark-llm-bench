"""FakeHttp: answers per method, URL and key, never a bearer value in headers."""

import secrets

import pytest

from spark_llm.ports import HttpHead, HttpResponse
from tests.fakes import FakeHttp, Request
from tests.fakes.http import HiddenKey

UNSCRIPTED = pytest.fail.Exception  # what a strict fake raises: a test failure, never caught by `except Exception`


def test_fake_http_answers_scripted_requests_and_records_them() -> None:
    http = FakeHttp()
    key = secrets.token_hex(16)
    http.answer("GET", "http://127.0.0.1:8000/v1/models", 401)
    http.answer("GET", "http://127.0.0.1:8000/v1/models", 200, '{"data": []}', key=key)
    http.answer("POST", "http://127.0.0.1:8000/v1/chat/completions", 0)  # a refused connection

    assert http.get("http://127.0.0.1:8000/v1/models", timeout=2) == HttpResponse(status=401, body="")
    keyed = http.get("http://127.0.0.1:8000/v1/models", key=key, timeout=2)
    assert keyed.status == 200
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
    keyed = http.post_json(CHAT, "{}", key=key, timeout=600)
    assert keyed.status == 200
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
    printed = key in str(raised.value)
    assert not printed  # a key is described, never printed
    http.post_json(CHAT, "{}", key=WRONG_KEY, timeout=60)
    with pytest.raises(UNSCRIPTED, match=r"unscripted request: GET .*/v1/models without a key"):
        http.get("http://127.0.0.1:8000/v1/models", timeout=5)
    assert http.unused() == [("POST", CHAT, None), ("GET", "http://127.0.0.1:8000/v1/models", HiddenKey(key))]


def test_fake_http_refuses_a_bearer_value_in_headers() -> None:
    http = FakeHttp()

    with pytest.raises(ValueError, match="key="):
        http.post_json(CHAT, "{}", headers={"authorization": f"Bearer {WRONG_KEY}"}, timeout=60)
    assert http.requests == []


def test_fake_http_repeating_answer() -> None:
    http = FakeHttp()
    http.answer("GET", "http://h/health", 0, repeat=True)

    assert [http.get("http://h/health", timeout=1).status for _ in range(3)] == [0, 0, 0]


def test_fake_http_scripts_a_body_cut_short() -> None:
    http = FakeHttp()
    http.answer("POST", CHAT, 200, '{"cho', incomplete=True)

    assert http.post_json(CHAT, "{}", timeout=600) == HttpResponse(200, '{"cho', incomplete=True)


def test_fake_http_never_shows_a_key() -> None:
    # unused(), the repeat-answer error and a recorded request's repr show a fingerprint of the key, never the key
    key = secrets.token_hex(16)
    http = FakeHttp()
    http.answer("GET", "http://127.0.0.1:8000/v1/models", 200, key=key, repeat=True)
    http.answer("POST", CHAT, 200, key=key)
    http.get("http://127.0.0.1:8000/v1/models", key=key, timeout=5)

    with pytest.raises(ValueError, match="already has an answer that repeats") as raised:
        http.answer("GET", "http://127.0.0.1:8000/v1/models", 200, key=key)
    shown = [str(raised.value), repr(http.unused()), str(http.unused()), repr(http.requests), str(http.requests)]

    hidden = all(key not in text for text in shown)
    assert hidden
    assert all("sha256:" in text for text in shown)
    assert http.unused() == [("POST", CHAT, HiddenKey(key))]
    found = http.requests[0].key == key  # still equal to the key itself
    assert found
    assert http.requests == [Request("GET", "http://127.0.0.1:8000/v1/models", key, None, {}, 5)]


def test_fake_http_key_fingerprints_tell_keys_apart() -> None:
    one, other = secrets.token_hex(16), secrets.token_hex(16)

    assert repr(Request("GET", "u", one, None, {}, 1)) != repr(Request("GET", "u", other, None, {}, 1))
    assert repr(Request("GET", "u", one, None, {}, 1)) == repr(Request("GET", "u", one, None, {}, 1))
    assert "key=None" in repr(Request("GET", "u", None, None, {}, 1))


def test_fake_http_answers_a_head_with_its_headers_and_records_the_request() -> None:
    http = FakeHttp()
    http.answer("HEAD", "https://r.example/v2/a/manifests/1", 200, headers={"Docker-Content-Digest": "sha256:1"})

    head = http.head("https://r.example/v2/a/manifests/1", headers={"Accept": "x/y"}, timeout=5)

    assert head == HttpHead(200, {"docker-content-digest": "sha256:1"})  # names in lower case, as the adapter's
    assert http.requests == [Request("HEAD", "https://r.example/v2/a/manifests/1", None, None, {"Accept": "x/y"}, 5)]
    with pytest.raises(pytest.fail.Exception, match="unscripted request: HEAD"):
        http.head("https://r.example/v2/a/manifests/2", timeout=5)


def test_fake_http_head_answers_have_no_body_and_only_they_have_headers() -> None:
    http = FakeHttp()

    with pytest.raises(ValueError, match="no body"):
        http.answer("HEAD", "https://r.example/", 200, "body")
    with pytest.raises(ValueError, match="only a HEAD"):
        http.answer("GET", "https://r.example/", 200, headers={"a": "b"})
    with pytest.raises(ValueError, match="key"):
        http.head("https://r.example/", headers={"Authorization": "Bearer x"}, timeout=5)
