"""du's sizes in the comparison (ruling CP4-3; README, "How a case runs"): the size `du -sh` prints for a path of the
state folder counts the blocks the file system gives the materialized tree, which on the Spark's ext4 now and then
holds one block more on one side (a folder's extent-tree block), so it is masked as {DU} on both sides
(trace.du_sizes_masked). The path stays compared, and a real difference in the tree still fails the case: every file a
run adds, removes or changes is compared with its size. Like test_harness.py, these need the Spark (tools/gate.sh
--spark)."""

import subprocess
from collections.abc import Callable
from pathlib import Path

from tests.parity import cases, compare, harness, materialize, package_runner, trace

CASE = cases.Case(scenario="empty-home", action="status")

type Change = Callable[[materialize.Side], None]


def nothing(side: materialize.Side) -> None:
    """A run that changes nothing in the tree (status)."""


def a_file_of(size: int) -> Change:
    """A run that leaves a file of `size` bytes, written (its blocks allocated), in the state folder's logs/."""

    def write(side: materialize.Side) -> None:
        (side.base / "logs" / "left.log").write_bytes(b"x" * size)

    return write


def compared(tmp_path: Path, change_bash: Change, change_package: Change, *, du: Callable[[Path], str]) -> compare.Diff:
    """Both sides prepared as their runners prepare them, with a state folder holding logs/; each side's run makes
    its change, then prints `du(<its state folder>)` as its stdout; compared as a case is."""
    results = []
    for name, repo, change in (
        ("bash", materialize.ORACLE_DIR, change_bash),
        ("package", package_runner.PACKAGE_REPO, change_package),
    ):
        prepared = harness.prepare(CASE, tmp_path / "work" / name, name, repo)
        side = prepared.side
        (side.base / "logs").mkdir(parents=True)  # empty-home has no state folder: made alike on both sides
        before = materialize.snapshot(side)
        change(side)
        side.out.write_text(du(side.base))
        results.append(trace.collect(name, side, before, 0))
    return compare.compare(results[0], results[1], items=[])


def real_du(base: Path) -> str:
    """status's `du -sh <paths>` on the side's own tree."""
    return subprocess.run(["du", "-sh", str(base / "logs"), str(base)], capture_output=True, text=True,
                          check=True).stdout  # fmt: skip


def test_the_same_tree_compares_equal_whatever_du_says_of_its_blocks(tmp_path: Path) -> None:
    # The sides' du lines as the flaky case had them: 80K on one side, 84K on the other, for the same tree
    sizes = iter(["80K", "84K"])

    def du(base: Path) -> str:
        return f"{next(sizes)}\t{base}/blazux-hf\n4.0K\t{base}/logs\n"

    found = compared(tmp_path, nothing, nothing, du=du)

    assert found.ok, found.report()


def test_a_real_tree_difference_still_fails_the_case(tmp_path: Path) -> None:
    # The package's run leaves a 1 MB file the oracle's does not: du's sizes differ (masked), the tree does not hide it
    found = compared(tmp_path, nothing, a_file_of(1 << 20), du=real_du)

    assert not found.ok
    assert found.stdout == [], found.report()  # the du lines compare equal once their sizes are masked
    assert [line.split(":")[0] for line in found.tree] == ["{BASE}/logs/left.log"], found.report()
    assert '"size": 1048576' in found.tree[0]


def test_a_file_of_another_size_still_fails_the_case(tmp_path: Path) -> None:
    found = compared(tmp_path, a_file_of(4096), a_file_of(8192), du=real_du)

    assert not found.ok and found.stdout == []
    assert [line.split(":")[0] for line in found.tree] == ["{BASE}/logs/left.log"], found.report()


def test_du_naming_another_path_still_shows(tmp_path: Path) -> None:
    # Only the size is masked: a du line for another folder (or one more line) is a difference in stdout
    folders = iter(["logs", "models"])

    def du(base: Path) -> str:
        return f"4.0K\t{base}/{next(folders)}\n"

    found = compared(tmp_path, nothing, nothing, du=du)

    assert found.stdout[1:] == ["-{DU}\t{BASE}/logs", "+{DU}\t{BASE}/models"], found.report()  # after the @@ line


def test_only_du_lines_for_the_state_folder_are_masked() -> None:
    text = (
        "80K\t{BASE}/blazux-hf\n  4.0K\t{BASE}\n80K\t{HOME}/x\n80K {BASE}/y\nAPI key file: {BASE}/.api_key\n"
        "12K\t{BASE}x\n"
    )

    assert trace.du_sizes_masked(text) == (
        "{DU}\t{BASE}/blazux-hf\n  {DU}\t{BASE}\n80K\t{HOME}/x\n80K {BASE}/y\nAPI key file: {BASE}/.api_key\n"
        "12K\t{BASE}x\n"
    )
