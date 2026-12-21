"""Streams recorded from the engines, replayed through speedtest.py (carry-forward of Task 21, concern 1).

A recording (tests/unit/sse_recording.py) is one streamed chat response as speedtest.py's own stream_chat read it from
a serving engine: the lines it read, every clock reading it made, the request, and the run record it returned. Each
`<name>.json` in tests/unit/sse/ names its stream (`<name>.sse` beside it); replaying the stream at its readings must
give back the record speedtest.py computed on the Spark for the same run, rates included. The verification on the Spark
(Task 30, commit 90feca2) recorded one per engine family (vLLM, llama.cpp, SGLang, Strata's server, TensorFold,
veloGB10) with verify/record_sse.py: the `recorded-<family>` files. vllm-mtp.sse is the hand-written vLLM stream
test_speedtest.py checks by hand, at its readings there; it stays beside them.

The recorded readings are the Spark's monotonic clock in seconds (about 2.2 million), not counted from the request: a
time in the record is a difference of two of them, so nothing here needs them zero-based.
"""

import json
from itertools import pairwise
from pathlib import Path
from types import ModuleType, SimpleNamespace
from urllib.parse import urlparse

import pytest

from spark_llm.benchmarks.speed.plugin import SCRIPT
from tests.unit import sse_recording
from tests.unit.oracle_shell import ORACLE
from tests.unit.sse_recording import Recording

STREAMS = Path(__file__).parent / "sse"
SIDECARS = sorted(STREAMS.glob("*.json"))
BASE_URL = "http://127.0.0.1:8000/v1"
ORACLE_SPEEDTEST = ORACLE / "speedtest.py"  # v1.0.0's (tests/oracle/ORACLE_COMMIT): the package's copy repeats it


@pytest.fixture
def speedtest() -> ModuleType:
    return sse_recording.load_speedtest(SCRIPT)


@pytest.fixture
def oracle_speedtest() -> ModuleType:
    """A fresh load of the oracle's own speedtest.py, as `speedtest` loads the package's."""
    return sse_recording.load_speedtest(ORACLE_SPEEDTEST)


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


# ---------------------------------------------------------------- the streams recorded on the Spark (Task 30)

SPARK_COMMIT = "90feca2286fa9deb8f58ba56815dbf61a4009d57"
FAMILY_NAMES = ["llamacpp", "sglang", "strata", "tensorfold", "velogb10", "vllm"]

# What each family's recorded run measured: one 64-token answer to the fixed TCP prompt, thinking off asked, as
# speedtest.py computed it on the Spark. The server's own token counts (never the chunk count: four of the six stream
# several tokens a chunk or reasoning in its own chunks), the first token's time, the two rates (rounded) and the flags.
# SGLang streamed its 64 tokens as reasoning although reasoning_effort none was asked: the one family whose run is
# flagged and counted. llama.cpp's prefill counts the 179 prompt tokens its prefix cache held (264 / ttft).
MEASURED: dict[str, dict[str, object]] = {
    "llamacpp": {
        "prompt_tokens": 264, "completion_tokens": 64, "cached_tokens": 179, "chunks": 64,
        "ttft_s": 0.1735, "prefill_tps": 1521.21, "decode_tps": 74.51, "flags": [],
    },
    "sglang": {
        "prompt_tokens": 81, "completion_tokens": 64, "cached_tokens": None, "chunks": 15,
        "ttft_s": 0.2038, "prefill_tps": 397.46, "decode_tps": 71.07,
        "flags": ["reasoning_streamed", "reasoning_tokens"],
    },
    "strata": {
        "prompt_tokens": 265, "completion_tokens": 64, "cached_tokens": 0, "chunks": 63,
        "ttft_s": 0.2075, "prefill_tps": 1276.87, "decode_tps": 78.92, "flags": [],
    },
    "tensorfold": {
        "prompt_tokens": 87, "completion_tokens": 64, "cached_tokens": 0, "chunks": 19,
        "ttft_s": 2.7499, "prefill_tps": 31.64, "decode_tps": 44.41, "flags": [],
    },
    "velogb10": {
        "prompt_tokens": 88, "completion_tokens": 64, "cached_tokens": 0, "chunks": 64,
        "ttft_s": 0.1716, "prefill_tps": 512.72, "decode_tps": 84.73, "flags": [],
    },
    "vllm": {
        "prompt_tokens": 84, "completion_tokens": 64, "cached_tokens": None, "chunks": 26,
        "ttft_s": 0.1399, "prefill_tps": 600.60, "decode_tps": 14.41, "flags": [],
    },
}  # fmt: skip


def recorded(name: str) -> Recording:
    return sse_recording.load(STREAMS / f"recorded-{name}.json")


def events(stream: bytes) -> list[dict[str, object]]:
    """The JSON payloads of a stream's `data:` lines, in order (comments, blank lines and [DONE] are not events)."""
    return [json.loads(line.removeprefix(b"data:")) for line in stream.splitlines() if line.startswith(b"data: {")]


def test_every_family_has_its_recording_made_on_the_spark() -> None:
    assert sorted(path.name for path in STREAMS.glob("recorded-*")) == sorted(
        f"recorded-{name}.{kind}" for name in FAMILY_NAMES for kind in ("json", "sse")
    )
    for name in FAMILY_NAMES:
        recording = recorded(name)
        sidecar = json.loads((STREAMS / f"recorded-{name}.json").read_text())
        assert sidecar["stream"] == f"recorded-{name}.sse"
        assert recording.about["family"] == name == sse_recording.FAMILIES[recording.about["engine"]]
        assert recording.about["commit"] == SPARK_COMMIT and "synthetic" not in recording.about
        assert set(recording.request) == {"model", "messages", "max_tokens", "extra", "timeout"}  # no key, no header
        assert recording.request["max_tokens"] == 64 and recording.stream.endswith(b"data: [DONE]\n")
        assert all(a <= b for a, b in pairwise(recording.readings))  # a monotonic clock
        assert recording.readings[0] > 1_000_000  # seconds of the Spark's clock, not counted from the request


def test_loading_the_oracles_speedtest_adds_no_file_to_tests_oracle() -> None:
    # tests/oracle/ holds exactly the oracle's files (test_oracle_copy): loading a script there must not leave its
    # bytecode in a __pycache__ beside it
    before = set(ORACLE.rglob("*"))

    sse_recording.load_speedtest(ORACLE_SPEEDTEST)

    added = sorted(str(path.relative_to(ORACLE)) for path in set(ORACLE.rglob("*")) - before)
    assert not added, f"loading the oracle's speedtest.py left {added} in tests/oracle/ (bytecode?)"


@pytest.mark.parametrize("sidecar", SIDECARS, ids=lambda path: path.stem)
def test_every_recorded_stream_replays_the_same_through_the_oracles_speedtest(
    speedtest: ModuleType, oracle_speedtest: ModuleType, sidecar: Path
) -> None:
    # v1.0.0's speedtest.py, run on the same stream at the same readings, gives the record written at the time, and
    # the one the package's copy gives (the copy is byte for byte the oracle's, test_speedtest_copy_matches_oracle)
    recording = sse_recording.load(sidecar)

    from_oracle = sse_recording.replay(oracle_speedtest, recording)

    assert from_oracle == recording.record
    assert from_oracle == sse_recording.replay(speedtest, recording)


@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_each_family_measured_what_the_spark_printed(speedtest: ModuleType, name: str) -> None:
    recording = recorded(name)

    record = sse_recording.replay(speedtest, recording)

    assert {
        "prompt_tokens": record["prompt_tokens"],
        "completion_tokens": record["completion_tokens"],
        "cached_tokens": record["cached_tokens"],
        "chunks": record["chunks"],
        "ttft_s": round(record["ttft_s"], 4),
        "prefill_tps": round(record["prefill_tps"], 2),
        "decode_tps": round(record["decode_tps"], 2),
        "flags": record["flags"],
    } == MEASURED[name]
    # every family reported usage, ended on the token cap, and streamed events speedtest.py could all read (strata's
    # stream opens with a `: keep-alive` comment, which is no event)
    assert (record["usage_reported"], record["finish_reason"], record["bad_events"]) == (True, "length", 0)
    assert record["completion_tokens"] == recording.request["max_tokens"]


@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_the_rates_are_those_of_the_streams_own_tokens_and_times(speedtest: ModuleType, name: str) -> None:
    # Derived here from the stream and its readings, apart from speedtest.py: one reading for the request, one per
    # event as it was read, one for the end. ttft = first token chunk - request; prefill = prompt tokens / ttft;
    # decode = (the usage's completion tokens - 1) / (last token chunk - first token chunk). A token chunk is one
    # whose delta holds content or reasoning (the role chunk, the finish chunk and the usage chunk hold none).
    recording = recorded(name)
    sent, *arrivals, end = recording.readings
    read = events(recording.stream)
    assert len(arrivals) == len(read)
    usage = next(event["usage"] for event in reversed(read) if event.get("usage"))
    tokens = [
        at
        for at, event in zip(arrivals, read, strict=True)
        if any(
            (delta := choice.get("delta") or {}).get("content")
            or delta.get("reasoning_content")
            or delta.get("reasoning")
            for choice in event["choices"]
        )
    ]
    first, last = tokens[0], tokens[-1]

    record = sse_recording.replay(speedtest, recording)

    assert record["chunks"] == len(tokens)
    assert record["ttft_s"] == first - sent and record["total_s"] == end - sent
    assert record["prefill_tps"] == usage["prompt_tokens"] / (first - sent)
    assert record["decode_tps"] == (usage["completion_tokens"] - 1) / (last - first)


def engine_decode_rate(stream: bytes) -> float | None:
    """The decode rate an engine put in its own stream, when it does: llama.cpp, Strata and veloGB10 in `timings`,
    TensorFold in its own object. vLLM and SGLang put none."""
    for event in reversed(events(stream)):
        timings = event.get("timings")
        if isinstance(timings, dict) and "predicted_per_second" in timings:
            return float(timings["predicted_per_second"])
        if isinstance(event.get("tensorfold"), dict):
            return float(event["tensorfold"]["tokens_per_second"])
    return None


@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_the_decode_rate_agrees_with_the_engines_own_where_it_gives_one(speedtest: ModuleType, name: str) -> None:
    # speedtest.py divides the 63 intervals between the first and the last token by the window from the first token
    # chunk's arrival to the last's. llama.cpp and TensorFold divide 63 tokens by their own decode time too (0.06% and
    # 0.05% from the client); Strata and veloGB10 divide all 64 (the client is 1.2% and 1.6% lower). Within 3%.
    recording = recorded(name)
    own = engine_decode_rate(recording.stream)

    record = sse_recording.replay(speedtest, recording)

    if name in ("vllm", "sglang"):
        assert own is None
    else:
        assert own is not None and record["decode_tps"] == pytest.approx(own, rel=0.03)


@pytest.mark.parametrize("mode", ["count", "exclude"])
@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_the_reasoning_flag_and_its_mode_on_a_real_stream(
    speedtest: ModuleType, oracle_speedtest: ModuleType, name: str, mode: str
) -> None:
    # SGLang's stream is all reasoning_content (its first_answer_s is None, its text empty): kept and marked
    # reasoning_counted under --reasoning count, left out of the medians under exclude. No other family flags anything.
    recording = recorded(name)
    reasoning = name == "sglang"
    excluded, counted = (reasoning and mode == "exclude", reasoning and mode == "count")
    speedtest.REASONING_MODE = oracle_speedtest.REASONING_MODE = mode

    records = [sse_recording.replay(module, recording) for module in (speedtest, oracle_speedtest)]

    assert records[0] == records[1] == {**recording.record, "excluded": excluded, "reasoning_counted": counted}
    assert records[0]["flags"] == MEASURED[name]["flags"]
    assert (records[0]["first_answer_s"] is None, records[0]["text"] == "") == (reasoning, reasoning)


@pytest.mark.parametrize("name", FAMILY_NAMES)
def test_only_the_differences_between_readings_matter(speedtest: ModuleType, name: str) -> None:
    # The readings are the Spark's monotonic clock (about 2.2 million seconds), not zero-based; the same stream at
    # readings counted from the request gives the same times, to the rounding of the larger numbers
    recording = recorded(name)
    origin = recording.readings[0]
    zero_based = Recording(
        recording.stream, [reading - origin for reading in recording.readings], recording.request, recording.record, {}
    )

    record = sse_recording.replay(speedtest, zero_based)

    for key, value in recording.record.items():
        if key in ("ttft_s", "total_s", "first_answer_s", "prefill_tps", "decode_tps") and value is not None:
            assert record[key] == pytest.approx(value, rel=1e-6), key
        else:
            assert record[key] == value, key
