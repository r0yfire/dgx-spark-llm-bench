"""Streams recorded from the engines, replayed through speedtest.py (carry-forward of Task 21, concern 1).

A recording (tests/unit/sse_recording.py) is one streamed chat response as speedtest.py's own stream_chat read it from
a serving engine: the lines it read, every clock reading it made, the request, and the run record it returned. Each
`<name>.json` in tests/unit/sse/ names its stream (`<name>.sse` beside it); replaying the stream at its readings must
give back the record speedtest.py computed on the Spark for the same run, rates included. The verification on the Spark
records one per engine family (vLLM, llama.cpp, SGLang, Strata's server, TensorFold, veloGB10) with
verify/record_sse.py; until then the one here is vllm-mtp.sse, the hand-written vLLM stream test_speedtest.py checks
by hand, at its readings there."""

import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from urllib.parse import urlparse

import pytest

from spark_llm.benchmarks.speed.plugin import SCRIPT
from tests.unit import sse_recording
from tests.unit.sse_recording import Recording

STREAMS = Path(__file__).parent / "sse"
SIDECARS = sorted(STREAMS.glob("*.json"))
BASE_URL = "http://127.0.0.1:8000/v1"


@pytest.fixture
def speedtest() -> ModuleType:
    return sse_recording.load_speedtest(SCRIPT)


class Response:
    status = 200

    def __init__(self, data: bytes) -> None:
        self._lines = data.splitlines(keepends=True)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self._lines)

    def read(self) -> bytes:
        return b"".join(self._lines)


class Server:
    """A connection whose response is `data`, as http.client gives it."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.requests: list[tuple[str, str, dict[str, object]]] = []

    def connect(self, base: str, timeout: float) -> tuple[object, object]:
        server = self

        class Connection:
            def request(self, method: str, path: str, body: str, headers: dict[str, str]) -> None:
                server.requests.append((method, path, json.loads(body)))

            def getresponse(self) -> Response:
                return Response(server.data)

            def close(self) -> None:
                pass

        return Connection(), urlparse(base)


def short_request() -> dict[str, object]:
    return {
        "model": "served-name",
        "messages": [{"role": "user", "content": "Request 0123.\nExplain TCP congestion control."}],
        "max_tokens": 64,
        "extra": {"chat_template_kwargs": {"enable_thinking": False}},
        "timeout": 60,
    }


def test_a_recording_replays_to_the_record_it_was_made_with(speedtest: ModuleType, tmp_path: Path) -> None:
    data = (STREAMS / "think-tag.sse").read_bytes() + b"data: after the end, never read\n\n"
    server = Server(data)
    speedtest.connect = server.connect
    request = short_request()

    recording = sse_recording.record(speedtest, BASE_URL, "a-key", request, about={"engine": "llamacpp"})

    assert recording.stream == data[: data.index(b"data: [DONE]") + len(b"data: [DONE]\n")]
    assert len(recording.readings) == recording.stream.count(b"data: {") + 2  # sent, each chunk, the end
    assert recording.record["completion_tokens"] == 21 and recording.record["decode_tps"] is not None
    assert server.requests[0][2]["max_tokens"] == 64
    assert speedtest.connect == server.connect  # put back as it was
    json_path = sse_recording.save(recording, tmp_path, "llamacpp")
    loaded = sse_recording.load(json_path)
    assert (loaded.stream, loaded.readings, loaded.record) == (recording.stream, recording.readings, recording.record)
    assert loaded.about["engine"] == "llamacpp" and loaded.about["family"] == "llamacpp"
    assert sse_recording.replay(sse_recording.load_speedtest(SCRIPT), loaded) == recording.record


def test_a_recording_holds_no_key(speedtest: ModuleType, tmp_path: Path) -> None:
    speedtest.connect = Server((STREAMS / "vllm-mtp.sse").read_bytes()).connect
    secret = "sk-local-" + "5e" * 16

    recording = sse_recording.record(speedtest, BASE_URL, secret, short_request(), about={"engine": "vllm"})
    json_path = sse_recording.save(recording, tmp_path, "vllm")

    assert secret not in json_path.read_text() and secret.encode() not in json_path.with_suffix(".sse").read_bytes()


def test_replay_refuses_readings_left_over(speedtest: ModuleType) -> None:
    recording = sse_recording.load(STREAMS / "vllm-mtp.json")
    longer = Recording(recording.stream, [*recording.readings, 9.0], recording.request, recording.record, {})

    with pytest.raises(AssertionError, match="readings"):
        sse_recording.replay(speedtest, longer)


@pytest.mark.parametrize("sidecar", SIDECARS, ids=lambda path: path.stem)
def test_every_recorded_stream_replays_to_speedtests_own_record(speedtest: ModuleType, sidecar: Path) -> None:
    recording = sse_recording.load(sidecar)

    replayed = sse_recording.replay(speedtest, recording)

    assert replayed == recording.record
    for rate in ("decode_tps", "prefill_tps", "ttft_s"):
        assert replayed[rate] == recording.record[rate], rate


def test_the_example_is_the_hand_checked_vllm_stream() -> None:
    """vllm-mtp.json is the vLLM stream test_speedtest.py checks by hand: 13 tokens, decode (13 - 1) / (1.0 - 0.5)."""
    recording = sse_recording.load(STREAMS / "vllm-mtp.json")

    assert recording.about["synthetic"] is True
    assert recording.record["decode_tps"] == 24.0 and recording.record["prefill_tps"] == 8192.0


def test_families_cover_every_engine() -> None:
    from spark_llm.registry import Registry

    assert set(sse_recording.FAMILIES) == set(Registry.load().engines)
    assert sorted(set(sse_recording.FAMILIES.values())) == [
        "llamacpp",
        "sglang",
        "strata",
        "tensorfold",
        "velogb10",
        "vllm",
    ]


def test_speedtest_is_loaded_fresh(speedtest: ModuleType) -> None:
    speedtest.connect = SimpleNamespace()

    assert sse_recording.load_speedtest(SCRIPT).connect is not speedtest.connect
