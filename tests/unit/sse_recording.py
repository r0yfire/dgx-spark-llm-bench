"""One streamed chat response, recorded as speedtest.py's own stream_chat reads it, and replayed through it.

The verification on the Spark (verify/record_sse.py, outside the repository) records one response per engine family
while a build serves; tests/unit/test_recorded_sse.py replays each one in tests/unit/sse/. Recording wraps the
connection and the clock stream_chat uses (its module's `connect` and `time`), so what is kept is exactly what it read
(every line up to `data: [DONE]`) and exactly the clock readings it made; replaying gives those back in place of the
server and the clock, and must give the run record stream_chat returned on the Spark.

Files, under one name: `<name>.sse`, the stream's bytes, and `<name>.json`: the stream's file name, the readings, the
request (model, messages, max_tokens, extra, timeout), the run record, and `about` (the engine, its family, the build,
when). Neither holds the key: it went only into the request's Authorization header, which is not kept."""

import importlib.util
import json
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from urllib.parse import urlparse

# Engines whose servers stream alike: the vLLM builds share vLLM's server, PolyStrata and Strata share Strata's.
FAMILIES = {
    "vllm": "vllm",
    "vllm-flash": "vllm",
    "vllm-myllmbox": "vllm",
    "llamacpp": "llamacpp",
    "sglang": "sglang",
    "polystrata": "strata",
    "strata": "strata",
    "tensorfold": "tensorfold",
    "velogb10": "velogb10",
}
DONE = b"data: [DONE]"


@dataclass(frozen=True)
class Recording:
    stream: bytes
    readings: list[float]
    request: dict[str, Any]
    record: dict[str, Any]
    about: dict[str, Any] = field(default_factory=dict)


def load_speedtest(script: Path) -> ModuleType:
    """A fresh load of a speedtest.py (the package's copy, or the oracle's), as a module of its own. No bytecode is
    written beside the script: tests/oracle/ must hold only the oracle's files (test_oracle_copy)."""
    spec = importlib.util.spec_from_file_location("speedtest_recorded", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    kept = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = kept
    return module


class _Tee:
    """A response whose lines are kept as the client reads them."""

    def __init__(self, response: Any, lines: list[bytes]) -> None:
        self._response = response
        self._lines = lines
        self.status = response.status

    def __iter__(self) -> Iterator[bytes]:
        for line in self._response:
            self._lines.append(line)
            yield line

    def read(self) -> bytes:
        return bytes(self._response.read())


class _Connection:
    def __init__(self, connection: Any, lines: list[bytes]) -> None:
        self._connection = connection
        self._lines = lines

    def request(self, *args: Any, **kwargs: Any) -> None:
        self._connection.request(*args, **kwargs)

    def getresponse(self) -> _Tee:
        return _Tee(self._connection.getresponse(), self._lines)

    def close(self) -> None:
        self._connection.close()


def _call(speedtest: Any, base_url: str, bearer: str, request: Mapping[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = speedtest.stream_chat(
        base_url,
        bearer,
        request["model"],
        request["messages"],
        request["max_tokens"],
        request["extra"],
        request["timeout"],
    )
    return record


def record(
    speedtest: Any, base_url: str, bearer: str, request: Mapping[str, Any], *, about: Mapping[str, Any]
) -> Recording:
    """stream_chat's run against `base_url`, kept: the lines it read, the clock readings it made, its record.
    `speedtest` is put back as it was."""
    lines: list[bytes] = []
    readings: list[float] = []
    connect, clock = speedtest.connect, speedtest.time

    def tee_connect(base: str, timeout: float) -> tuple[_Connection, Any]:
        connection, url = connect(base, timeout)
        return _Connection(connection, lines), url

    def perf_counter() -> float:
        readings.append(clock.perf_counter())
        return readings[-1]

    speedtest.connect, speedtest.time = tee_connect, SimpleNamespace(perf_counter=perf_counter)
    try:
        result = _call(speedtest, base_url, bearer, request)
    finally:
        speedtest.connect, speedtest.time = connect, clock
    engine = str(about.get("engine", ""))
    details = {"family": FAMILIES.get(engine, engine), **about}
    return Recording(b"".join(lines), readings, dict(request), result, details)


class _Recorded:
    status = 200

    def __init__(self, data: bytes) -> None:
        self._lines = data.splitlines(keepends=True)

    def __iter__(self) -> Iterator[bytes]:
        return iter(self._lines)

    def read(self) -> bytes:
        return b"".join(self._lines)


def replay(speedtest: Any, recording: Recording) -> dict[str, Any]:
    """stream_chat's record with the recording's stream in place of the server and its readings in place of the
    clock; every reading must be used."""
    readings = list(recording.readings)

    class Connection:
        def request(self, *args: Any) -> None:
            pass

        def getresponse(self) -> _Recorded:
            return _Recorded(recording.stream)

        def close(self) -> None:
            pass

    def connect(base: str, timeout: float) -> tuple[Connection, Any]:
        return Connection(), urlparse(base)

    take: Callable[[], float] = lambda: readings.pop(0)  # noqa: E731 - the clock, one reading per call
    speedtest.connect, speedtest.time = connect, SimpleNamespace(perf_counter=take)
    result = _call(speedtest, "http://127.0.0.1:8000/v1", "replayed", recording.request)
    assert readings == [], f"{len(readings)} readings left over: the stream was read differently"
    return result


def save(recording: Recording, folder: Path, name: str) -> Path:
    """`<name>.sse` and `<name>.json` in `folder`; the path of the latter."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.sse").write_bytes(recording.stream)
    sidecar = {
        "stream": f"{name}.sse",
        "readings": recording.readings,
        "request": recording.request,
        "record": recording.record,
        "about": recording.about,
    }
    path = folder / f"{name}.json"
    path.write_text(json.dumps(sidecar, indent=1) + "\n")
    return path


def load(path: Path) -> Recording:
    sidecar = json.loads(path.read_text())
    stream = (path.parent / sidecar["stream"]).read_bytes()
    return Recording(stream, sidecar["readings"], sidecar["request"], sidecar["record"], sidecar.get("about", {}))
