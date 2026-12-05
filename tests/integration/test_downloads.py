"""Downloads with the real adapters: the real curl against a local HTTP server, the real sha256sum, tar and ln on
temporary files (ruling R11-1). Nothing reaches the internet: the server listens on 127.0.0.1 at a port the system
picks (a free high port, never 8000-8002), and `hf`, which would, is a stub that records its argv and writes the file.

The server serves each file with HTTP Range support (curl -C - resumes with `Range: bytes=N-`), and can cut a response
short: it promises the whole body, sends part of it and closes, as a broken transfer does."""

import hashlib
import io
import os
import re
import shlex
import subprocess
import sys
import tarfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.adapters import LocalFiles, SubprocessCommands
from spark_llm.core.context import Ctx
from spark_llm.core.downloads import VERIFIED, Downloads
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from spark_llm.paths import StatePaths
from spark_llm.registry import Registry
from spark_llm.settings import Settings
from tests.fakes import FakeClock, FakeConsole, FakeHttp, FakeProcesses

LINUX = pytest.mark.skipif(sys.platform != "linux", reason="needs GNU df (-BG --output=avail)")


@dataclass
class Served:
    """What the server holds and saw: each path's bytes, how many responses of each path to cut short, and every
    request as (path, its Range header or None)."""

    files: dict[str, bytes] = field(default_factory=dict)
    cut: dict[str, int] = field(default_factory=dict)
    requests: list[tuple[str, str | None]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _handler(served: Served) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            ranged = self.headers.get("Range")
            with served.lock:
                served.requests.append((self.path, ranged))
                body = served.files.get(self.path)
                cut = served.cut.get(self.path, 0) > 0
                if cut:
                    served.cut[self.path] -= 1
            if body is None:
                self._send(404, b"", {})
                return
            start = 0
            if ranged is not None:
                match = re.fullmatch(r"bytes=([0-9]+)-", ranged)
                assert match is not None, ranged
                start = int(match[1])
                if start >= len(body):
                    self._send(416, b"", {"Content-Range": f"bytes */{len(body)}"})
                    return
            rest = body[start:]
            headers = {"Content-Range": f"bytes {start}-{len(body) - 1}/{len(body)}"} if ranged else {}
            self.send_response(206 if ranged else 200)
            for name, value in {**headers, "Content-Length": str(len(rest)), "Connection": "close"}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(rest[: len(rest) // 2] if cut else rest)  # cut: half of what it promised, then closed
            self.wfile.flush()
            self.close_connection = True

        def _send(self, status: int, body: bytes, headers: dict[str, str]) -> None:
            self.send_response(status)
            for name, value in {**headers, "Content-Length": str(len(body)), "Connection": "close"}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

    return Handler


@pytest.fixture
def server() -> Iterator[tuple[str, Served]]:
    served = Served()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(served))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}", served
    finally:
        httpd.shutdown()
        httpd.server_close()


@dataclass
class Real:
    ctx: Ctx
    console: FakeConsole
    clock: FakeClock
    home: Path


@pytest.fixture
def real(tmp_path: Path) -> Real:
    """A real run's context on a temporary state folder: real commands and files, a clock that only records sleeps,
    and an environment of PATH and HOME alone (no proxy variable, no ~/.curlrc)."""
    home = tmp_path / "spark-llm"
    home.mkdir()
    env = {"HOME": str(tmp_path), "SPARK_LLM_HOME": str(home), "PATH": os.environ["PATH"]}
    settings = Settings.from_env(env, yes=True, dry_run=False)
    console, clock = FakeConsole(), FakeClock()
    commands = SubprocessCommands(Environment.inherit(settings.env))
    ports = cli.Ports(commands, LocalFiles(), FakeHttp(), clock, console, FakeProcesses())
    return Real(Ctx.build(settings, StatePaths(home), ports, Registry.load()), console, clock, home)


def payload(size: int) -> bytes:
    return hashlib.sha256(b"seed").digest() * (size // 32) + b"x" * (size % 32)


# ---------------------------------------------------------------- curl -C - until the pinned size


def test_fetch_resumes_partial_file(real: Real, server: tuple[str, Served]) -> None:
    # st_curl: a .part left by an earlier break is continued from its size, not fetched again.
    url, served = server
    body = payload(300_000)
    served.files["/engram.gguf"] = body
    dest = real.home / "models" / "shared" / "engram.gguf"
    dest.parent.mkdir(parents=True)
    Path(f"{dest}.part").write_bytes(body[:100_000])

    fetched = Downloads(real.ctx).fetch(f"{url}/engram.gguf", dest, resume=True, size=len(body))

    assert fetched
    assert dest.read_bytes() == body
    assert not Path(f"{dest}.part").exists()
    assert served.requests == [("/engram.gguf", "bytes=100000-")]
    assert real.clock.sleeps == []


def test_fetch_takes_another_pass_after_a_short_read(real: Real, server: tuple[str, Served]) -> None:
    # A transfer that breaks off (curl exits 18) is resumed after 20 s from what arrived.
    url, served = server
    body = payload(200_000)
    served.files["/engram.gguf"] = body
    served.cut["/engram.gguf"] = 1
    dest = real.home / "engram.gguf"

    Downloads(real.ctx).fetch(f"{url}/engram.gguf", dest, resume=True, size=len(body))

    assert dest.read_bytes() == body
    assert served.requests == [("/engram.gguf", None), ("/engram.gguf", "bytes=100000-")]
    assert real.clock.sleeps == [20]


def test_fetch_refuses_a_larger_part(real: Real, server: tuple[str, Served]) -> None:
    url, served = server
    served.files["/engram.gguf"] = payload(1000)
    dest = real.home / "engram.gguf"
    Path(f"{dest}.part").write_bytes(payload(1001))

    with pytest.raises(SparkLlmError) as raised:
        Downloads(real.ctx).fetch(f"{url}/engram.gguf", dest, resume=True, size=1000)

    larger = f"{dest}.part is larger than the pinned file (1000 bytes): delete it and run --install again"
    assert str(raised.value) == larger
    assert served.requests == []
    assert Path(f"{dest}.part").stat().st_size == 1001 and not dest.exists()


def test_fetch_loops_while_the_file_stays_short_of_its_size(real: Real, server: tuple[str, Served]) -> None:
    # A server whose file is shorter than the pin: every later pass asks for the rest and gets nothing, until the
    # loop gives up after 40 tries.
    url, served = server
    served.files["/engram.gguf"] = payload(5000)
    dest = real.home / "engram.gguf"

    with pytest.raises(SparkLlmError) as raised:
        Downloads(real.ctx).fetch(f"{url}/engram.gguf", dest, resume=True, size=8000)

    assert str(raised.value) == "the download of engram.gguf broke off 40 times: run --install again to resume it"
    assert served.requests == [("/engram.gguf", None)] + [("/engram.gguf", "bytes=5000-")] * 39
    assert set(real.clock.sleeps) <= {20}
    assert Path(f"{dest}.part").stat().st_size == 5000 and not dest.exists()


# ---------------------------------------------------------------- pinned release tarballs


def tarball(members: dict[str, tuple[bytes, int]]) -> bytes:
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        for name, (content, mode) in members.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(content), mode
            archive.addfile(info, io.BytesIO(content))
    return data.getvalue()


def test_release_fetches_checks_and_unpacks(real: Real, server: tuple[str, Served]) -> None:
    url, served = server
    archive = tarball({"tool-1.0/bin/tool": (b"#!/bin/sh\necho tool\n", 0o755), "tool-1.0/README": (b"hi\n", 0o644)})
    served.files["/v1.0/tool-1.0.tar.gz"] = archive
    folder = real.home / "tool"
    binary = folder / "tool-1.0" / "bin" / "tool"
    pin = hashlib.sha256(archive).hexdigest()

    Downloads(real.ctx).release(f"{url}/v1.0/tool-1.0.tar.gz", pin, folder, expect=binary, name="Tool", version="1.0")

    assert binary.is_file() and os.access(binary, os.X_OK)
    assert (folder / "tool-1.0.tar.gz").read_bytes() == archive
    assert served.requests == [("/v1.0/tool-1.0.tar.gz", None)]


def test_release_deletes_a_tarball_off_its_pin(real: Real, server: tuple[str, Served]) -> None:
    url, served = server
    served.files["/tool-1.0.tar.gz"] = tarball({"tool-1.0/bin/tool": (b"x", 0o755)})
    folder = real.home / "tool"
    pin = "0" * 64

    with pytest.raises(SparkLlmError) as raised:
        Downloads(real.ctx).release(
            f"{url}/tool-1.0.tar.gz", pin, folder, expect=folder / "tool-1.0/bin/tool", name="Tool", version="1.0"
        )

    assert str(raised.value) == f"Tool 1.0 tarball does not match the pinned SHA-256 ({pin}); deleted it"
    assert sorted(path.name for path in folder.iterdir()) == []


def test_release_names_a_failed_download(real: Real, server: tuple[str, Served]) -> None:
    url, _ = server
    folder = real.home / "tool"

    with pytest.raises(SparkLlmError) as raised:
        Downloads(real.ctx).release(
            f"{url}/missing.tar.gz", "0" * 64, folder, expect=folder / "bin/tool", name="Tool", version="1.0"
        )

    assert str(raised.value) == f"Tool download failed ({url}/missing.tar.gz)"


def test_release_without_its_binary_fails(real: Real, server: tuple[str, Served]) -> None:
    url, served = server
    archive = tarball({"tool-1.0/README": (b"hi\n", 0o644)})
    served.files["/tool-1.0.tar.gz"] = archive
    folder = real.home / "tool"
    binary = folder / "tool-1.0" / "bin" / "tool"
    pin = hashlib.sha256(archive).hexdigest()

    with pytest.raises(SparkLlmError) as raised:
        Downloads(real.ctx).release(f"{url}/tool-1.0.tar.gz", pin, folder, expect=binary, name="Tool", version="1.0")

    assert str(raised.value) == f"the Tool 1.0 tarball has no {binary}"


# ---------------------------------------------------------------- the verified cache and linking


def test_verify_hashes_once_then_trusts_size_and_time(real: Real) -> None:
    folder = real.home / "models" / "set"
    folder.mkdir(parents=True)
    data = payload(70_000)
    shard = folder / "a.gguf"
    shard.write_bytes(data)
    os.utime(shard, (1_700_000_000, 1_700_000_000))
    sha = hashlib.sha256(data).hexdigest()
    downloads = Downloads(real.ctx)

    first = downloads.verify(folder, "a.gguf", sha, len(data))
    second = downloads.verify(folder, "a.gguf", sha, len(data))
    os.utime(shard, (1_700_000_100, 1_700_000_100))
    third = downloads.verify(folder, "a.gguf", sha, len(data))

    assert (first, second, third) == (False, True, False)
    assert (folder / VERIFIED).read_text() == f"{sha} {len(data)} 1700000100 a.gguf\n"
    assert real.console.texts("say") == ["Checking a.gguf against its pinned SHA-256"] * 2
    shard.write_bytes(data[:-1] + b"!")
    os.utime(shard, (1_700_000_200, 1_700_000_200))
    with pytest.raises(SparkLlmError, match=r"does not match its pinned SHA-256"):
        downloads.verify(folder, "a.gguf", sha, len(data))


def test_verify_records_the_seconds_stat_prints(real: Real) -> None:
    # The verified cache's mtime field is what `stat -L -c %Y` prints (spark-llm.sh 591), even for a time whose float
    # rounds up to the next second (review of Task 11, F1).
    folder = real.home / "models" / "set"
    folder.mkdir(parents=True)
    data = payload(1000)
    shard = folder / "a.gguf"
    shard.write_bytes(data)
    rounds_up = 1_700_000_000_999_999_900
    os.utime(shard, ns=(rounds_up, rounds_up))
    form = ["-c", "%Y"] if sys.platform == "linux" else ["-f", "%m"]  # GNU stat on the Spark, BSD stat on the Mac
    printed = subprocess.run(["stat", "-L", *form, str(shard)], capture_output=True, text=True, check=True).stdout
    sha = hashlib.sha256(data).hexdigest()

    Downloads(real.ctx).verify(folder, "a.gguf", sha, len(data))

    assert printed == "1700000000\n"
    assert (folder / VERIFIED).read_text() == f"{sha} {len(data)} {printed.strip()} a.gguf\n"


def test_link_or_fetch_links_a_verified_sibling_and_fetches_the_rest(real: Real) -> None:
    sets = real.home / "models" / "deepseek41"
    (sets / "ista").mkdir(parents=True)
    data = payload(5000)
    sha = hashlib.sha256(data).hexdigest()
    (sets / "ista" / "a.gguf").write_bytes(data)
    downloads = Downloads(real.ctx)
    downloads.verify(sets / "ista", "a.gguf", sha, len(data))
    # The stub hf: records its argv and writes the file it was asked for into --local-dir.
    record = real.home / "hf.argv"
    hf = real.home / "venv" / "bin" / "hf"
    hf.parent.mkdir(parents=True)
    hf.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$@" > {shlex.quote(str(record))}\n'
        'for last; do :; done\nprintf "fetched" > "$last/$3"\n'
    )
    hf.chmod(0o755)
    siblings = [sets / "atomic", sets / "ista"]

    downloads.link_or_fetch(sets / "atomic", "a.gguf", sha, len(data), source="o/r@x", siblings=siblings, resume=False)
    downloads.link_or_fetch(sets / "atomic", "b.gguf", sha, 7, source="org/repo@rev", siblings=siblings, resume=False)

    link = sets / "atomic" / "a.gguf"
    assert link.is_symlink() and os.readlink(link) == "../ista/a.gguf" and link.read_bytes() == data
    assert record.read_text().split("\n")[:-1] == [
        "download", "org/repo", "b.gguf", "--revision", "rev", "--local-dir", str(sets / "atomic"),
    ]  # fmt: skip
    assert (sets / "atomic" / "b.gguf").read_text() == "fetched"
    assert real.console.texts("say")[-2:] == [
        "Linking a.gguf from ista (the same file)",
        "Downloading b.gguf from org/repo at rev",
    ]


# ---------------------------------------------------------------- disk preflight


@LINUX
def test_preflight_reads_the_real_df(real: Real) -> None:
    native = real.ctx.registry.engines["tensorfold"]
    downloads = Downloads(real.ctx)

    too_much = rf"^need ~999999999 GB free in {re.escape(str(real.home))} \(have [0-9]+ GB\)$"

    downloads.preflight(native, 0)
    with pytest.raises(SparkLlmError, match=too_much):
        downloads.preflight(native, 999_999_999)

    assert all((real.home / name).is_dir() for name in ("models", "logs", "results", "speed"))
