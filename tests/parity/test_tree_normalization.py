"""The tree comparison of the two sides (trace.collect, compare.compare) on files whose bytes name the case folder:
the oracle runs in `<work>/bash`, the package in `<work>/package`, and the harness's own stub nodes name the stub core
in this repository. Such a file compares equal when its normalized bytes are equal, a real difference in it still
shows, and a large file, compared by its size only, still shows a size difference. Like test_harness.py, these need
the Spark (tools/gate.sh --spark)."""

import secrets
import shutil
from collections.abc import Callable
from pathlib import Path

from tests.parity import cases, compare, harness, materialize, package_runner, trace
from tests.parity import scenario as scenarios

CASE = cases.Case(scenario="empty-home", action="list")

type Write = Callable[[materialize.Side], None]


def sides(tmp_path: Path, write_bash: Write, write_package: Write) -> compare.Diff:
    """Both sides prepared as their runners prepare them (each with its own case folder and {REPO}), the given files
    written into each as a run would leave them, then compared as a case is."""
    results = []
    for name, repo, write in (
        ("bash", materialize.ORACLE_DIR, write_bash),
        ("package", package_runner.PACKAGE_REPO, write_package),
    ):
        prepared = harness.prepare(CASE, tmp_path / "work" / name, name, repo)
        prepared.side.base.mkdir()  # empty-home has none: an install's make_dirs makes it, on both sides alike
        write(prepared.side)
        results.append(trace.collect(name, prepared.side, prepared.before, 0))
    return compare.compare(results[0], results[1], items=[])


def holds_its_base(model: str) -> Write:
    """A run config naming a file in the side's state folder (as .active.json's recipe_used does)."""

    def write(side: materialize.Side) -> None:
        (side.base / "run.json").write_text(f'{{"recipe_used": "{side.base}/myllmbox/{model}.yaml"}}')

    return write


def stub_node(side: materialize.Side) -> None:
    """A stub node a world effect writes (python3 -m venv's $BASE/venv/bin/hf): it names its case folder and the
    harness's stub core."""
    hf = side.base / "venv" / "bin" / "hf"
    hf.parent.mkdir(parents=True)
    hf.write_text(materialize.stub_script(side, "tree"))
    hf.chmod(0o755)


def large(size: int) -> Write:
    def write(side: materialize.Side) -> None:
        with open(side.base / "shard.gguf", "wb") as f:
            f.truncate(size)

    return write


def test_a_file_naming_the_case_folder_compares_equal_when_its_normalized_bytes_are(tmp_path: Path) -> None:
    found = sides(tmp_path, holds_its_base("x"), holds_its_base("x"))

    assert found.tree == [], found.report()


def test_a_stub_node_written_on_each_side_compares_equal(tmp_path: Path) -> None:
    found = sides(tmp_path, stub_node, stub_node)

    assert found.tree == [], found.report()


def test_a_one_byte_difference_in_such_a_file_still_shows(tmp_path: Path) -> None:
    found = sides(tmp_path, holds_its_base("x"), holds_its_base("y"))

    assert [line.split(":", 1)[0] for line in found.tree] == ["{BASE}/run.json"]
    assert "/myllmbox/x.yaml" in found.tree[0] and "/myllmbox/y.yaml" in found.tree[0]


def test_a_large_file_differing_only_in_size_still_shows(tmp_path: Path) -> None:
    size = materialize.SMALL + 1  # compared by its size, not its bytes
    found = sides(tmp_path, large(size), large(size + 1))

    assert [line.split(":", 1)[0] for line in found.tree] == ["{BASE}/shard.gguf"]
    assert f'"size": {size}' in found.tree[0] and f'"size": {size + 1}' in found.tree[0]


# ---------------------------------------------------------------- what the content's normalization maps many to one
# The content is decoded (U+FFFD for bytes that are not UTF-8) and normalized ({KEY}, {TS}): different bytes can show
# the same text. Their sizes, the folder paths replaced in the raw bytes and nothing else, still tell them apart.


def writes(name: str, data: bytes) -> Write:
    def write(side: materialize.Side) -> None:
        (side.base / name).write_bytes(data)

    return write


def test_a_key_file_differing_only_in_length_shows(tmp_path: Path) -> None:
    # both texts are their side's key, so both show as {KEY}
    found = sides(tmp_path, writes(".api_key", b"sk-local-" + b"a" * 32 + b"\n"), writes(".api_key", b"abc\n"))

    assert [line.split(":", 1)[0] for line in found.tree] == ["{BASE}/.api_key"], found.report()


def test_a_started_time_in_the_other_of_the_oracles_formats_shows(tmp_path: Path) -> None:
    iso = f'{{"started": "{scenarios.NOW}"}}'.encode()
    stamp = f'{{"started": "{scenarios.NOW_STAMP}"}}'.encode()  # both are {TS}
    found = sides(tmp_path, writes(".active.json", iso), writes(".active.json", stamp))

    assert [line.split(":", 1)[0] for line in found.tree] == ["{BASE}/.active.json"], found.report()


def test_invalid_utf8_runs_of_different_lengths_show(tmp_path: Path) -> None:
    # a truncated three-byte sequence and a lone first byte both decode to one U+FFFD
    found = sides(tmp_path, writes("blob.bin", b"a\xe2\x82b"), writes("blob.bin", b"a\xe2b"))

    assert [line.split(":", 1)[0] for line in found.tree] == ["{BASE}/blob.bin"], found.report()


def test_a_key_file_a_run_removed_compares_by_its_normalized_content(tmp_path: Path) -> None:
    # `cleanup all` removes the state folder, the key file with it: each side's key (a fresh one per side, as
    # harness.prepare writes it) is still {KEY} in the removed file's content, normalized with the key the run started
    # with (trace.started_key), which read_key no longer finds after the run
    results = []
    for name, repo in (("bash", materialize.ORACLE_DIR), ("package", package_runner.PACKAGE_REPO)):
        prepared = harness.prepare(CASE, tmp_path / "work" / name, name, repo)
        prepared.side.base.mkdir()
        (prepared.side.base / ".api_key").write_text("sk-local-" + secrets.token_hex(16) + "\n")
        before = materialize.snapshot(prepared.side)
        shutil.rmtree(prepared.side.base)
        results.append(trace.collect(name, prepared.side, before, 0))
    found = compare.compare(results[0], results[1], items=[])

    assert found.ok, found.report()
    assert results[0].tree["{BASE}/.api_key"]["content"] == "{KEY}\n"
