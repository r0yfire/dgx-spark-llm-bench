"""Files.lock in the fake and under dry run: MemoryFiles keeps flock(2)'s rules (a lock belongs to one open of the
file, so even this process's second lock on it is refused; the file is opened for append, never truncated; a lock is
on the file, not its path) and lets a test stand in for another process holding the lock, or for a parent whose
descriptor this process inherited; DryRunFiles takes no lock and makes no file. The real adapter's lock is tested
across processes in tests/integration/test_lock.py; the parity runner's guard of it is here too (Task 12 review, F4).
"""

from pathlib import Path

import pytest

from spark_llm.adapters import DryRunFiles
from spark_llm.ports import text_bytes
from tests.fakes import MemoryFiles
from tests.parity import materialize, package_runner

HOME = Path("/home/ada/spark-llm")
LOCK = HOME / ".bench.lock"


def files_with_home() -> MemoryFiles:
    files = MemoryFiles()
    files.add_dir(HOME)
    return files


def test_lock_creates_the_file_and_holds_it() -> None:
    files = files_with_home()

    held = files.lock(LOCK, wait=False)

    assert held is not None
    assert (files.read_text(LOCK), files.mode(LOCK)) == ("", 0o644)  # `exec 9>>` with a umask of 022
    assert files.locked_by(LOCK) == "us"
    held.release()
    held.release()  # a second release does nothing
    assert files.locked_by(LOCK) is None


def test_lock_never_truncates() -> None:
    files = files_with_home()
    files.add_file(LOCK, "4242 spark-llm speed\n")

    held = files.lock(LOCK, wait=True)

    assert held is not None
    assert files.read_text(LOCK) == "4242 spark-llm speed\n"


def test_lock_needs_its_folder() -> None:
    files = MemoryFiles()

    with pytest.raises(FileNotFoundError):
        files.lock(LOCK, wait=False)
    files.add_dir(LOCK)
    with pytest.raises(IsADirectoryError):
        files.lock(LOCK, wait=False)


def test_a_second_lock_in_this_process_is_refused() -> None:
    # flock(2): two opens of one file are independent, even in one process.
    files = files_with_home()
    held = files.lock(LOCK, wait=False)
    assert held is not None

    assert files.lock(LOCK, wait=False) is None
    with pytest.raises(pytest.fail.Exception, match="would wait for itself forever"):
        files.lock(LOCK, wait=True)


def test_another_process_holds_it() -> None:
    files = files_with_home()
    files.hold_lock(LOCK, released_on_wait=False)

    assert files.lock(LOCK, wait=False) is None
    assert files.locked_by(LOCK) == "other"
    assert files.read_text(LOCK) == ""  # created by the other holder's `>>`, nothing written
    with pytest.raises(pytest.fail.Exception, match="would wait forever"):
        files.lock(LOCK, wait=True)


def test_waiting_until_the_other_holder_lets_go() -> None:
    files = files_with_home()
    files.add_file(LOCK, "not ours\n")
    files.hold_lock(LOCK)

    held = files.lock(LOCK, wait=True)

    assert held is not None
    assert files.lock_waits == [LOCK]
    assert files.locked_by(LOCK) == "us"
    assert files.read_text(LOCK) == "not ours\n"


def test_lock_follows_a_link() -> None:
    files = files_with_home()
    files.add_symlink(HOME / "link.lock", LOCK)
    held = files.lock(HOME / "link.lock", wait=False)
    assert held is not None

    assert files.lock(LOCK, wait=False) is None  # the same file


def test_dry_run_files_take_no_lock() -> None:
    inner = files_with_home()
    files = DryRunFiles(inner)

    held = files.lock(LOCK, wait=True)

    assert held is not None
    assert not inner.exists(LOCK)
    assert inner.locked_by(LOCK) is None
    held.release()


# ---------------------------------------------------------------- fix round 1


def test_a_lock_inherited_from_the_parent() -> None:
    # `exec 9>>lock; flock 9; spark-llm ...` or `flock lock spark-llm ...`: the parent's open file, which holds the
    # lock, is open in this process too (review F1).
    files = files_with_home()
    files.hold_lock(LOCK, inherited=True)

    assert files.lock(LOCK, wait=False) is None  # a new open of the file is refused, as any other
    assert files.locked_by(LOCK) == "inherited"
    assert files.holds_lock(LOCK)
    with pytest.raises(pytest.fail.Exception, match="waits for this process"):
        files.lock(LOCK, wait=True)


def test_holds_lock_only_through_a_descriptor_this_process_has() -> None:
    files = files_with_home()
    assert not files.holds_lock(LOCK)  # no file
    files.hold_lock(LOCK, released_on_wait=False)
    assert not files.holds_lock(LOCK)  # another process's
    other = files_with_home()
    held = other.lock(LOCK, wait=False)
    assert held is not None

    assert other.holds_lock(LOCK)  # this process's own, earlier lock
    held.release()
    assert not other.holds_lock(LOCK)


def test_write_goes_through_the_lock() -> None:
    files = files_with_home()
    held = files.lock(LOCK, wait=False)
    assert held is not None

    held.write("4242 spark-llm speed\n")
    assert files.read_text(LOCK) == "4242 spark-llm speed\n"
    held.write("")
    assert files.read_text(LOCK) == ""


def test_write_changes_only_the_file_it_locked() -> None:
    # The lock is on the file, not on its path (review F6): once the path names another file, or nothing, the lock's
    # writes go to the file it locked and nowhere else.
    files = files_with_home()
    held = files.lock(LOCK, wait=False)
    assert held is not None
    files.remove(LOCK)
    files.add_file(LOCK, "4242 spark-llm start\n")
    files.hold_lock(LOCK, released_on_wait=False)  # another run locks the new file

    held.write("")
    held.release()

    assert (files.read_text(LOCK), files.locked_by(LOCK)) == ("4242 spark-llm start\n", "other")
    files.delete_tree(HOME)
    files.lock(Path("/home/ada/elsewhere.lock"), wait=False)  # (an unrelated lock, so the tree is not empty)
    held.write("x")  # a lock on a file whose folder is gone: nothing raised
    held.release()
    assert not files.exists(LOCK)


def test_the_new_file_is_another_lock() -> None:
    files = files_with_home()
    held = files.lock(LOCK, wait=False)
    assert held is not None
    files.remove(LOCK)

    second = files.lock(LOCK, wait=False)

    assert second is not None  # flock: another inode, another lock
    assert files.locked_by(LOCK) == "us"


@pytest.mark.parametrize(
    ("text", "written"),
    [
        ("spark-llm speed \udcff", b"spark-llm speed \xff"),  # a byte that was not UTF-8, as Python decodes it
        ("caf\u00e9", b"caf\xc3\xa9"),
        ("x \ud800", b"x \\ud800"),  # a lone surrogate no byte decodes to: a backslash escape
    ],
)
def test_text_bytes(text: str, written: bytes) -> None:
    assert text_bytes(text) == written


def test_write_never_fails_on_text_that_is_not_utf8() -> None:
    files = files_with_home()
    held = files.lock(LOCK, wait=False)
    assert held is not None

    held.write("4242 spark-llm speed \udcff\n")

    assert files.read_bytes(LOCK) == b"4242 spark-llm speed \xff\n"


def test_dry_run_lock_writes_nothing() -> None:
    inner = files_with_home()
    inner.add_file(LOCK, "kept\n")
    files = DryRunFiles(inner)
    held = files.lock(LOCK, wait=False)
    assert held is not None

    held.write("4242 spark-llm\n")

    assert inner.read_text(LOCK) == "kept\n"


def test_dry_run_files_ask_the_inner_files_who_holds() -> None:
    inner = files_with_home()
    inner.hold_lock(LOCK, inherited=True)

    assert DryRunFiles(inner).holds_lock(LOCK)


def test_parity_runner_guards_the_lock(tmp_path: Path) -> None:
    # A lock creates its file: the parity runner refuses one outside the case folder like any other change (F4).
    side = materialize.Side(tmp_path / "package")
    side.base.mkdir(parents=True)
    files = package_runner.GuardedFiles(side)

    with pytest.raises(PermissionError):
        files.lock(tmp_path / "outside.lock", wait=False)

    assert not (tmp_path / "outside.lock").exists()
    assert "harness: the package would change" in side.errors.read_text()
    held = files.lock(side.base / ".bench.lock", wait=False)
    assert held is not None
    held.release()
