"""speedtest.py's measuring code, the package's byte copy of the oracle's (benchmarks/speed/speedtest.py), driven with
recorded server-sent event streams instead of a server (design, Test-first item 7: measuring code gets unit tests from
recorded streams before it moves).

The streams in tests/unit/sse/ are the bytes an OpenAI-compatible server sends for a streamed chat completion with
`stream_options.include_usage` (a `data:` line per chunk, a blank line after each, the usage on the last chunk, then
`data: [DONE]`), in the shapes the engines here stream them: vLLM (usage on a last chunk whose choices are empty;
several drafted tokens per chunk with MTP), llama.cpp (reasoning_content deltas, usage and timings on the chunk with
the finish reason), a model reasoning inside its content (<think>...</think>), and an engine that sends no usage. The
hand-written streams there (vllm-mtp, no-usage, reasoning-content, think-tag) are written for these tests; the
`recorded-*` ones are the Spark's, one per engine family, and test_recorded_sse.py replays them. No test sends a
request to a real server. The arrival time of each chunk is the test's own clock (speedtest's time.perf_counter,
replaced): one reading when the request is sent, one per chunk as the client reads it, one at the end."""

import hashlib
import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from urllib.parse import urlparse

import pytest

from spark_llm.benchmarks.speed.plugin import SCRIPT
from tests.parity import materialize, trace
from tests.unit.oracle_shell import ORACLE

STREAMS = Path(__file__).parent / "sse"
BASE_URL = "http://127.0.0.1:8000/v1"
KEY = "test-key-not-a-secret"


class Recorded:
    """A server's response: status 200 and the recorded stream's bytes, read line by line as http.client gives them."""

    status = 200

    def __init__(self, data: bytes) -> None:
        self._lines = data.splitlines(keepends=True)

    def __iter__(self) -> Iterator[bytes]:
        return iter(self._lines)

    def read(self) -> bytes:
        return b"".join(self._lines)


class Connection:
    """http.client's connection as stream_chat uses it: one request, its recorded response."""

    def __init__(self, stream: str) -> None:
        self.stream = stream
        self.sent: list[tuple[str, str, dict[str, object], dict[str, str]]] = []
        self.closed = False

    def request(self, method: str, path: str, body: str, headers: dict[str, str]) -> None:
        self.sent.append((method, path, json.loads(body), headers))

    def getresponse(self) -> Recorded:
        return Recorded((STREAMS / self.stream).read_bytes())

    def close(self) -> None:
        self.closed = True


class Clock:
    """time.perf_counter as stream_chat reads it: the given readings, in order, every one of them used."""

    def __init__(self, readings: list[float]) -> None:
        self._readings = list(readings)

    def perf_counter(self) -> float:
        return self._readings.pop(0)

    def left(self) -> list[float]:
        return self._readings


@pytest.fixture
def speedtest() -> ModuleType:
    """A fresh load of the package's speedtest.py (its REASONING_MODE starts at the default every time)."""
    spec = importlib.util.spec_from_file_location("speedtest_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stream(
    speedtest: ModuleType, monkeypatch: pytest.MonkeyPatch, name: str, readings: list[float]
) -> tuple[dict[str, object], Connection]:
    """stream_chat's run record for the recorded stream `name`, its chunks read at `readings` (after the request's
    own reading first, before the end's last)."""
    connection = Connection(name)
    clock = Clock(readings)
    monkeypatch.setattr(speedtest, "connect", lambda base, timeout: (connection, urlparse(base)))
    monkeypatch.setattr(speedtest, "time", SimpleNamespace(perf_counter=clock.perf_counter))
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    messages = [{"role": "user", "content": "Request n.\nExplain TCP congestion control."}]

    record = speedtest.stream_chat(BASE_URL, KEY, "served", messages, 512, extra, 60)

    assert clock.left() == [] and connection.closed
    return record, connection


# The vLLM stream: the request at 0, the role chunk (no token) at 0.25, five content chunks from 0.5 to 1.0 holding
# 13 tokens between them (MTP drafts several per chunk), the usage chunk at 1.0625, the end at 1.125.
VLLM_READINGS = [0.0, 0.25, 0.5, 0.625, 0.75, 0.875, 1.0, 1.0625, 1.125]


def test_decode_rate_uses_completion_tokens_minus_one(speedtest: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    # decode tok/s = (completion_tokens - 1) / (last token time - first token time): the server's own count, never
    # the chunks (5 here, for 13 tokens), and the first token's own time is the start of the window, not a token in it
    record, connection = stream(speedtest, monkeypatch, "vllm-mtp.sse", VLLM_READINGS)

    assert (record["completion_tokens"], record["chunks"]) == (13, 5)
    assert record["decode_tps"] == (13 - 1) / (1.0 - 0.5) == 24.0
    assert record["total_s"] == 1.125 and record["finish_reason"] == "length"
    assert (record["flags"], record["excluded"], record["reasoning_counted"]) == ([], False, False)
    [(method, path, body, headers)] = connection.sent
    assert (method, path) == ("POST", "/v1/chat/completions")
    assert body["stream_options"] == {"include_usage": True} and body["stream"] is True
    assert body["temperature"] == 0 and body["max_tokens"] == 512
    assert body["chat_template_kwargs"] == {"enable_thinking": False}  # --extra-body, merged into the request
    sent_the_key = headers["Authorization"] == f"Bearer {KEY}"  # a bool: a failure prints no key
    assert sent_the_key


def test_prefill_rate_prompt_over_ttft(speedtest: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    # prefill tok/s = prompt_tokens / time to first token; the role chunk at 0.25 holds no token, so the first token
    # is the first content at 0.5
    record, _ = stream(speedtest, monkeypatch, "vllm-mtp.sse", VLLM_READINGS)

    assert record["ttft_s"] == 0.5 and record["first_answer_s"] == 0.5
    assert record["prompt_tokens"] == 4096
    assert record["prefill_tps"] == 4096 / 0.5 == 8192.0
    assert record["usage_reported"] is True and record["cached_tokens"] is None  # no prompt_tokens_details


# The reasoning streams: the request at 0, the role chunk at 0.125, three reasoning pieces from 0.5, two answer pieces
# from 1.0, the last (usage) chunk at 1.75, the end at 2.0.
REASONING = {
    "reasoning-content.sse": [0.0, 0.125, 0.5, 0.625, 0.75, 1.0, 1.5, 1.75, 2.0],
    "think-tag.sse": [0.0, 0.125, 0.5, 0.625, 0.75, 1.0, 1.5, 1.75, 2.0],
}


@pytest.mark.parametrize(
    ("name", "flag"), [("reasoning-content.sse", "reasoning_streamed"), ("think-tag.sse", "think_tag")]
)
@pytest.mark.parametrize("mode", ["count", "exclude"])
def test_reasoning_counted_flag(
    speedtest: ModuleType, monkeypatch: pytest.MonkeyPatch, name: str, flag: str, mode: str
) -> None:
    # Reasoning a model streams although thinking off was asked is generated tokens: by default (--reasoning count)
    # the run is kept and marked reasoning_counted, its first token is the first reasoning token and its decode window
    # covers reasoning and answer; --reasoning exclude leaves such a run out of the medians instead
    speedtest.REASONING_MODE = mode

    record, _ = stream(speedtest, monkeypatch, name, REASONING[name])

    assert record["flags"] == [flag]
    assert (record["excluded"], record["reasoning_counted"]) == ((False, True) if mode == "count" else (True, False))
    assert record["ttft_s"] == 0.5  # the first reasoning token
    assert record["decode_tps"] == (21 - 1) / (1.5 - 0.5)
    assert record["text"].startswith("Slow start doubles")  # the answer: the content after any </think>
    assert "TCP" in record["reasoning_text"] and "TCP" not in record["text"]
    assert speedtest.reasoning_note(record["flags"]) == (
        "  [reasoning counted]" if mode == "count" else f"  [flagged: {flag}; excluded from the medians]"
    )


def test_reasoning_streamed_first_answer_comes_after_the_reasoning(
    speedtest: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    record, _ = stream(speedtest, monkeypatch, "reasoning-content.sse", REASONING["reasoning-content.sse"])

    assert record["first_answer_s"] == 1.0 and record["reasoning_chars"] == len(record["reasoning_text"])


def test_no_usage_gives_no_rates(speedtest: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    # An engine that ignores include_usage: no token counts, so no rates at all (counting chunks would understate
    # decode for engines that stream several drafted tokens per chunk), flagged no_usage and always excluded
    record, _ = stream(speedtest, monkeypatch, "no-usage.sse", [0.0, 0.25, 0.5, 0.625, 0.75, 0.875, 1.0, 1.125])

    assert record["usage_reported"] is False and record["chunks"] == 5
    assert (record["prompt_tokens"], record["completion_tokens"]) == (None, None)
    assert (record["prefill_tps"], record["decode_tps"]) == (None, None)
    assert record["ttft_s"] == 0.5  # the time to first token is still measured
    assert (record["flags"], record["excluded"], record["reasoning_counted"]) == (["no_usage"], True, False)


# ---------------------------------------------------------------- the copy


def test_speedtest_copy_matches_oracle() -> None:
    # The package's speedtest.py is the oracle's byte for byte (design, Anti-goals: what is measured and how does not
    # change), under its own name, and not executable (the oracle's is not: it runs as `python3 <file>`)
    oracle = ORACLE / "speedtest.py"

    assert SCRIPT.name == "speedtest.py"
    assert SCRIPT.read_bytes() == oracle.read_bytes()
    assert hashlib.sha256(SCRIPT.read_bytes()).hexdigest() == hashlib.sha256(oracle.read_bytes()).hexdigest()
    assert SCRIPT.stat().st_mode & 0o111 == oracle.stat().st_mode & 0o111 == 0


def test_parity_normalizes_the_package_copy_to_the_oracles_path(tmp_path: Path) -> None:
    # The oracle runs {REPO}/speedtest.py (beside spark-llm.sh); the package runs its own copy. The parity harness
    # shows both as {REPO}/speedtest.py, as it does auth-proxy.py.
    oracle_side = materialize.Side(tmp_path / "bash")
    package_side = materialize.Side(tmp_path / "package", repo=Path("/somewhere/else"))
    argv = f"python3 {SCRIPT} --base-url {BASE_URL} --label m-e"

    assert (
        trace.Tokens.of(package_side).normalize(argv)
        == f"python3 {{REPO}}/speedtest.py --base-url {BASE_URL} --label m-e"
    )
    oracle_argv = f"python3 {oracle_side.repo / 'speedtest.py'} --base-url {BASE_URL} --label m-e"
    assert trace.Tokens.of(oracle_side).normalize(oracle_argv) == trace.Tokens.of(package_side).normalize(argv)
