"""The tree comparison of the two sides (trace.collect, compare.compare) on files whose bytes name the case folder:
the oracle runs in `<work>/bash`, the package in `<work>/package`, and the harness's own stub nodes name the stub core
in this repository. Such a file compares equal when its normalized bytes are equal, a real difference in it still
shows, and a large file, compared by its size only, still shows a size difference. Like test_harness.py, these need
the Spark (tools/gate.sh --spark)."""

from collections.abc import Callable
from pathlib import Path

from tests.parity import cases, compare, harness, materialize, package_runner, trace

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
