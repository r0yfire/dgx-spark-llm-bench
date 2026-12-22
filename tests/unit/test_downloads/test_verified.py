"""The verified cache and the SHA-256 checks (spark-llm.sh st_ok, st_verify 590-612)."""

import hashlib
import os
from pathlib import Path

import pytest

from spark_llm.core.downloads import VERIFIED, Downloads
from spark_llm.errors import CommandFailed, SparkLlmError
from tests.fakes import ConsoleLine
from tests.unit.machine import HOME, machine
from tests.unit.oracle_shell import BASE as ORACLE_BASE
from tests.unit.oracle_shell import call
from tests.unit.test_downloads.helpers import (
    ROUNDS_UP_NS,
    SHA,
    STAT,
    STAT_ENV,
    oracle_machine,
    oracle_run,
    oracle_shown,
    shown,
)

# ---------------------------------------------------------------- the verified cache


def _stamp_case(tmp_path: Path, linked: bool, mtime_ns: int) -> tuple[Path, Path, bytes, str]:
    """A file on real disk as the oracle needs it: (the folder it is named in, the file itself, its bytes, its
    SHA-256). With `linked`, the name is a link to a file of another name in another folder."""
    data = b"a pinned shard\n" * 7
    store = tmp_path / ("store" if linked else "set")
    store.mkdir()
    real = store / ("a-real.gguf" if linked else "a.gguf")
    real.write_bytes(data)
    os.utime(real, ns=(mtime_ns, mtime_ns))
    folder = store
    if linked:
        folder = tmp_path / "set"
        folder.mkdir()
        (folder / "a.gguf").symlink_to(Path("..") / "store" / "a-real.gguf")
    return folder, real, data, hashlib.sha256(data).hexdigest()


# Lines already in the file: the same name with older values (dropped), others kept as awk keeps them: a blank line, a
# line whose fourth field is the name followed by more (dropped: awk compares $4 only), the name inside another name
# or in another field (kept), spaces around fields, and a last line without its newline (awk ends it with one).
EARLIER = (
    "{zero} 105 1600000000 {name}\n{one} 5 1600000000 b.gguf\n\n"
    "   {two}  7  9  c.gguf\n{three} 1 2 {name} extra\n{one} 3 4 x{name}\n{name} 3 4 d.gguf\n{four} 1 2"
)


@pytest.mark.parametrize("mtime_ns", [1_700_000_000_500_000_000, ROUNDS_UP_NS], ids=["mtime", "mtime-rounds-up"])
@pytest.mark.parametrize("linked", [False, True], ids=["file", "link"])
def test_verified_cache_line_format_matches_oracle(tmp_path: Path, linked: bool, mtime_ns: int) -> None:
    folder, real, data, sha = _stamp_case(tmp_path, linked, mtime_ns)
    earlier = EARLIER.format(zero="0" * 64, one="1" * 64, two="2" * 64, three="3" * 64, four="4" * 64, name=real.name)
    stamp = real.parent / VERIFIED
    stamp.write_text(earlier)
    status, output = oracle_run(call("st_verify", str(folder), sha, str(len(data)), "a.gguf"), STAT_ENV, STAT)
    oracle_stamp = stamp.read_bytes()
    # The package, on a machine holding the same file, link and earlier lines.
    m = machine()
    m.files.add_file(real, data, mtime_ns=mtime_ns)
    if linked:
        m.files.add_symlink(folder / "a.gguf", Path("..") / "store" / "a-real.gguf")
    m.files.add_file(stamp, earlier)
    m.commands.answer(["sha256sum"], f"{sha}  -\n", input_file=real)

    hashed_now = not Downloads(m.ctx).verify(folder, "a.gguf", sha, len(data))

    assert (status, oracle_shown(output)) == (0, [("say", "Checking a.gguf against its pinned SHA-256")])
    assert hashed_now and shown(m) == oracle_shown(output)
    assert m.files.read_bytes(stamp) == oracle_stamp
    assert oracle_stamp.endswith(f"{sha} {len(data)} 1700000000 {real.name}\n".encode())
    assert not m.files.exists(Path(f"{stamp}.new"))
    # Each tool trusts the other's line: the oracle's st_ok accepts it, and so does the package's verified().
    ok_status, _ = oracle_run(call("st_ok", str(folder), sha, str(len(data)), "a.gguf"), STAT_ENV, STAT)
    assert ok_status == 0
    assert Downloads(m.ctx).verified(folder, "a.gguf", sha, len(data))


def test_verified_cache_takes_whole_seconds_as_stat_does() -> None:
    # The field is `stat -L -c %Y`: whole seconds of the nanoseconds, truncated, never a rounded float; otherwise the
    # two tools never accept each other's line for such a file (review of Task 11, F1).
    m = machine()
    shard = HOME / "models" / "set" / "a.gguf"
    m.files.add_file(shard, size=1000, mtime_ns=ROUNDS_UP_NS)
    m.files.add_file(shard.parent / VERIFIED, f"{SHA} 1000 1700000000 a.gguf\n")  # as the oracle writes it
    m.commands.answer(["sha256sum"], f"{SHA}  -\n", input_file=shard)
    downloads = Downloads(m.ctx)

    trusted = downloads.verified(shard.parent, "a.gguf", SHA, 1000)
    m.files.remove(shard.parent / VERIFIED)
    downloads.verify(shard.parent, "a.gguf", SHA, 1000)

    assert trusted
    assert m.files.read_text(shard.parent / VERIFIED) == f"{SHA} 1000 1700000000 a.gguf\n"


def test_verified_cache_rehashes_after_mtime_change() -> None:
    # The cache holds while the file keeps its size and modification time (spark-llm.sh 584-586): a touched file is
    # hashed again and its line replaced.
    m = machine()
    shard = HOME / "models" / "set" / "a.gguf"
    m.files.add_file(shard, size=1000, mtime=1_700_000_000.0)
    m.commands.answer(["sha256sum"], f"{SHA}  -\n", input_file=shard, repeat=True)
    downloads = Downloads(m.ctx)
    stamp = shard.parent / VERIFIED

    first = downloads.verify(shard.parent, "a.gguf", SHA, 1000)
    second = downloads.verify(shard.parent, "a.gguf", SHA, 1000)
    hashes_so_far = len(m.commands.queries)
    m.files.remove(shard)
    m.files.add_file(shard, size=1000, mtime=1_700_000_500.0)  # touched: same size, new time
    stale = downloads.verified(shard.parent, "a.gguf", SHA, 1000)
    third = downloads.verify(shard.parent, "a.gguf", SHA, 1000)

    assert (first, second, third) == (False, True, False)  # True: known good from the cache, nothing hashed
    assert (hashes_so_far, len(m.commands.queries), stale) == (1, 2, False)
    assert m.files.read_text(stamp) == f"{SHA} 1000 1700000500 a.gguf\n"
    assert m.console.texts("say") == ["Checking a.gguf against its pinned SHA-256"] * 2


@pytest.mark.parametrize(
    "case",
    ["missing", "wrong-size", "wrong-hash", "wrong-size-cached-line"],
)
def test_verify_refusals_are_the_oracles(tmp_path: Path, case: str) -> None:
    # The file is never deleted here (the message says to); a line for another size never vouches for it.
    folder = tmp_path / "set"
    folder.mkdir()
    data = b"twelve bytes"
    pinned_size = len(data) + (1 if case.startswith("wrong-size") else 0)
    if case != "missing":
        (folder / "a.gguf").write_bytes(data)
        os.utime(folder / "a.gguf", (1_700_000_000, 1_700_000_000))
    if case == "wrong-size-cached-line":
        (folder / VERIFIED).write_text(f"{SHA} {pinned_size} 1700000000 a.gguf\n")
    sha = hashlib.sha256(data).hexdigest() if case != "wrong-hash" else SHA
    status, output = oracle_run(call("st_verify", str(folder), sha, str(pinned_size), "a.gguf"), STAT_ENV, STAT)
    m = machine()
    m.files.add_dir(folder)
    if case != "missing":
        m.files.add_file(folder / "a.gguf", data, mtime=1_700_000_000.0)
    if case == "wrong-size-cached-line":
        m.files.add_file(folder / VERIFIED, f"{SHA} {pinned_size} 1700000000 a.gguf\n")
    m.commands.answer(["sha256sum"], f"{hashlib.sha256(data).hexdigest()}  -\n", input_file=folder / "a.gguf")

    with pytest.raises(SparkLlmError) as raised:
        Downloads(m.ctx).verify(folder, "a.gguf", sha, pinned_size)

    assert status == 1
    assert oracle_shown(output)[-1] == ("info", f"error: {raised.value}")
    assert shown(m) == oracle_shown(output)[:-1]  # what it said before failing (the Checking line, once hashed)
    assert m.files.exists(folder / "a.gguf") == (case != "missing")


def test_verify_a_failing_sha256sum_ends_the_run() -> None:
    # `got=$(sha256sum < "$f")` under set -e: sha256sum's own status and message end the script.
    m = machine()
    shard = HOME / "models" / "set" / "a.gguf"
    m.files.add_file(shard, size=10)
    m.commands.answer(["sha256sum"], stderr="sha256sum: -: Input/output error\n", returncode=1, input_file=shard)

    with pytest.raises(CommandFailed) as raised:
        Downloads(m.ctx).verify(shard.parent, "a.gguf", SHA, 10)

    assert (raised.value.argv, raised.value.returncode) == (["sha256sum"], 1)
    # its stderr went to the terminal as sha256sum wrote it (the oracle leaves it there: Task 13); not printed again
    assert (raised.value.stderr, raised.value.shown) == ("", True)
    assert m.commands.queries[-1].show_stderr
    assert m.console.lines[-1] == ConsoleLine("err", "sha256sum: -: Input/output error\n")
    assert not m.files.exists(shard.parent / VERIFIED)


def test_verify_under_dry_run_describes_the_check() -> None:
    # spark-llm.sh 599: `+ check sha256 of <dir>/<name> is <sha>`, nothing hashed; a file the cache vouches for
    # prints nothing at all.
    folder = Path(ORACLE_BASE) / "models" / "deepseek41" / "shared"
    m = oracle_machine()
    m.files.add_file(Path(f"{folder}/known.gguf"), size=4, mtime=1_700_000_000.0)
    m.files.add_file(folder / VERIFIED, f"{SHA} 4 1700000000 known.gguf\n")
    status, output = oracle_run(f"DRY=1; {call('st_verify', str(folder), SHA, '5', 'UD-Q8_K_XL/a.gguf')}")

    unknown = Downloads(m.ctx).verify(folder, "UD-Q8_K_XL/a.gguf", SHA, 5)
    known = Downloads(m.ctx).verify(folder, "known.gguf", SHA, 4)

    assert status == 0
    assert oracle_shown(output) == [("info", f"+ check sha256 of {folder}/UD-Q8_K_XL/a.gguf is {SHA}")]
    assert shown(m) == oracle_shown(output)
    assert (unknown, known) == (False, True)
    assert m.commands.queries == []


def test_verified_is_false_for_anything_but_a_vouched_file() -> None:
    m = machine()
    folder = HOME / "models" / "set"
    m.files.add_file(folder / "a.gguf", size=4, mtime=1_700_000_000.0)
    m.files.add_dir(folder / "dir.gguf")
    m.files.add_symlink(folder / "gone.gguf", folder / "nowhere.gguf")
    m.files.add_symlink(folder / "loop.gguf", folder / "loop.gguf")
    downloads = Downloads(m.ctx)

    assert not downloads.verified(folder, "a.gguf", SHA, 4)  # no .spark-llm-verified at all
    m.files.add_file(folder / VERIFIED, f"{SHA} 4 1700000000 a.gguf\r\n{SHA} 4 1700000000 dir.gguf\n")
    assert not downloads.verified(folder, "a.gguf", SHA, 4)  # grep -x: the CR is part of the line
    for name in ("dir.gguf", "gone.gguf", "loop.gguf", "missing.gguf"):
        assert not downloads.verified(folder, name, SHA, 4)
    m.files.write_text(folder / VERIFIED, f"x\n{SHA} 4 1700000000 a.gguf\n")
    assert downloads.verified(folder, "a.gguf", SHA, 4)
    assert not downloads.verified(folder, "a.gguf", SHA, 5)  # the pinned size first
    assert not downloads.verified(folder, "a.gguf", "b" * 64, 4)


def test_hashing_is_a_query_on_the_file_itself() -> None:
    # The hash comes from sha256sum reading the file (`< "$f"`), never from the package reading ~110 GB into memory.
    m = machine()
    shard = HOME / "models" / "shared" / "engram.gguf"
    m.files.add_file(shard, size=110_595_290_816)  # a placeholder: reading its bytes fails the test
    m.commands.answer(["sha256sum"], f"{SHA}  -\n", input_file=shard)

    Downloads(m.ctx).verify(shard.parent, "engram.gguf", SHA, 110_595_290_816)

    [query] = m.commands.queries
    assert (query.argv, query.input, query.input_file) == (["sha256sum"], None, shard)
