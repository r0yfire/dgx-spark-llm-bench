"""Files.lock in the fake and under dry run: MemoryFiles keeps flock(2)'s rules (a lock belongs to one open of the
file, so even this process's second lock on it is refused; the file is opened for append, never truncated) and lets
a test stand in for another process holding the lock; DryRunFiles takes no lock and makes no file. The real
adapter's lock is tested across processes in tests/integration/test_lock.py."""

from pathlib import Path

import pytest

from spark_llm.adapters import DryRunFiles
from tests.fakes import MemoryFiles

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
