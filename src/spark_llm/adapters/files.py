"""The file system: LocalFiles acts on it; DryRunFiles reads it and drops every change, as a dry run skips the Bash
script's own file writes (the ones a dry run shows go through Commands.run)."""

import contextlib
import errno
import fcntl
import os
import signal
from pathlib import Path
from types import FrameType

from spark_llm.ports import FileLock, Files, glob_match, glob_parts, glob_sort_key, has_magic, text_bytes


def _is_real_dir(path: Path) -> bool:
    """A folder, not a link to one."""
    return os.path.isdir(path) and not os.path.islink(path)


# The signals whose default action ends the process and that a handler can catch: while a lock's file holds text,
# each one first empties it (FileLock.write). SIGKILL cannot be caught.
_ENDING = (signal.SIGTERM, signal.SIGHUP)
_written: set[_Flock] = set()  # the locks whose file holds text, in this process
_handled: set[int] = set()  # the signals whose handler is _empty_then_end, installed in place of the default


def _empty_then_end(signum: int, frame: FrameType | None) -> None:
    """SIGTERM or SIGHUP while a lock's file holds text: empty it, then end the process by the signal as the default
    action would have (the same exit status)."""
    for held in list(_written):
        held.empty_now()
    signal.signal(signum, signal.SIG_DFL)
    signal.raise_signal(signum)


def _watch(held: _Flock, written: bool) -> None:
    """Count `held` among the locks whose file holds text (or no longer), installing the handlers with the first and
    putting the default back with the last. Only the main thread may change a handler (ValueError elsewhere), and a
    handler that is not the default (SIG_IGN under nohup, or the program's own) is left as it is."""
    if written:
        _written.add(held)
    else:
        _written.discard(held)
    for signum in _ENDING:
        with contextlib.suppress(ValueError):
            if _written and signum not in _handled and signal.getsignal(signum) is signal.SIG_DFL:
                signal.signal(signum, _empty_then_end)
                _handled.add(signum)
            elif not _written and signum in _handled:
                if signal.getsignal(signum) is _empty_then_end:
                    signal.signal(signum, signal.SIG_DFL)
                _handled.discard(signum)


class _Flock:
    """A flock(2) held through one open file descriptor (O_APPEND, so a write after truncating lands at 0)."""

    def __init__(self, fd: int) -> None:
        self._fd: int | None = fd

    def write(self, text: str) -> None:
        if self._fd is None:
            return
        os.ftruncate(self._fd, 0)
        data = text_bytes(text)
        while data:
            data = data[os.write(self._fd, data) :]
        _watch(self, bool(text))

    def empty_now(self) -> None:
        """What the signal handler does: empty the file, ignoring any failure (the process is about to end)."""
        if self._fd is not None:
            with contextlib.suppress(OSError):
                os.ftruncate(self._fd, 0)

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        _watch(self, False)
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)  # unlocks the open file, whichever descriptors still share it
        finally:
            os.close(fd)


class _NoLock:
    """What a dry run holds: nothing, and it writes nothing."""

    def write(self, text: str) -> None:
        pass

    def release(self) -> None:
        pass


def _open_descriptors() -> list[int]:
    """This process's open file descriptors (/proc/self/fd on Linux, /dev/fd on macOS)."""
    for folder in ("/proc/self/fd", "/dev/fd"):
        with contextlib.suppress(OSError):
            return sorted(int(name) for name in os.listdir(folder) if name.isdigit())
    return []


class LocalFiles:
    """The Files port on the local file system, with the shell's test semantics (see the port)."""

    def exists(self, path: Path) -> bool:
        return os.path.exists(path)

    def is_file(self, path: Path) -> bool:
        return os.path.isfile(path)

    def is_dir(self, path: Path) -> bool:
        return os.path.isdir(path)

    def is_executable(self, path: Path) -> bool:
        return os.access(path, os.X_OK)

    def is_symlink(self, path: Path) -> bool:
        return os.path.islink(path)

    def size(self, path: Path) -> int:
        return os.stat(path).st_size

    def mtime(self, path: Path) -> float:
        """Its caller: Cybench's summary, which orders a run's logs by it (Files.mtime)."""
        return os.stat(path).st_mtime

    def mtime_ns(self, path: Path) -> int:
        """Its callers: Downloads' verified cache, which Strata's install and missing files read, and Aider's stats
        (`-nt`) (Files.mtime_ns)."""
        return os.stat(path).st_mtime_ns

    def read_text(self, path: Path) -> str:
        return self.read_bytes(path).decode("utf-8")  # bytes first: no newline translation

    def read_bytes(self, path: Path) -> bytes:
        return Path(path).read_bytes()

    def resolve(self, path: Path) -> Path:
        resolved = Path(os.path.realpath(path))
        try:  # realpath leaves a link loop unresolved (Path.resolve() reports it only on some Python versions)
            os.stat(resolved)
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path)) from None
        return resolved

    def readlink(self, path: Path) -> Path:
        return Path(os.readlink(path))

    def glob(self, directory: Path, pattern: str) -> list[Path]:
        found = [directory]
        for part in glob_parts(pattern):
            step: list[Path] = []
            for base in found:
                if not has_magic(part):
                    step.append(base / part)  # a plain name is not listed, only checked at the end, as bash does
                    continue
                try:
                    names = os.listdir(base)
                except OSError:  # not a folder, not there or not readable: nothing matches under it
                    continue
                step += [base / name for name in names if glob_match(name, part)]
            found = step
        return sorted((path for path in found if os.path.lexists(path)), key=glob_sort_key)

    def iterdir(self, directory: Path) -> list[Path]:
        return sorted((directory / name for name in os.listdir(directory)), key=glob_sort_key)

    def write_text(self, path: Path, text: str, *, mode: int | None = None) -> None:
        # Created with `mode` less the umask, never wider, then set to exactly `mode` before a byte is written.
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC, 0o666 if mode is None else mode)
        with open(fd, "wb") as stream:
            if mode is not None:
                os.fchmod(fd, mode)
            stream.write(text.encode("utf-8"))

    def mkdir(self, path: Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)

    def remove(self, path: Path) -> None:
        if _is_real_dir(path):
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(path))
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)

    def rename(self, source: Path, target: Path) -> None:
        os.replace(source, target)

    def symlink(self, target: Path, link: Path) -> None:
        os.symlink(target, link)

    def lock(self, path: Path, *, wait: bool) -> FileLock | None:
        # O_APPEND without O_TRUNC, as `>>` opens it; os.open makes the descriptor close-on-exec (PEP 446).
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:  # EWOULDBLOCK: another open of the file holds it
            os.close(fd)
            return None
        except BaseException:  # Ctrl-C while waiting, or any other failure: nothing stays open
            os.close(fd)
            raise
        return _Flock(fd)

    def holds_lock(self, path: Path) -> bool:
        try:
            probe = os.open(path, os.O_RDONLY | os.O_CLOEXEC)  # flock takes any open mode; nothing is created
        except OSError:
            return False
        try:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                return False  # nobody holds it (closing the probe lets the lock it just took go)
            target = os.fstat(probe)
            for fd in _open_descriptors():
                if fd == probe:
                    continue
                try:
                    found = os.fstat(fd)
                    if (found.st_dev, found.st_ino) != (target.st_dev, target.st_ino):
                        continue
                    # On a held lock this succeeds only for the open file that holds it (a no-op there).
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    continue
                return True
            return False
        finally:
            os.close(probe)


class DryRunFiles:
    """Reads go to `inner`; every change is dropped without a word."""

    def __init__(self, inner: Files) -> None:
        self._inner = inner

    def exists(self, path: Path) -> bool:
        return self._inner.exists(path)

    def is_file(self, path: Path) -> bool:
        return self._inner.is_file(path)

    def is_dir(self, path: Path) -> bool:
        return self._inner.is_dir(path)

    def is_executable(self, path: Path) -> bool:
        return self._inner.is_executable(path)

    def is_symlink(self, path: Path) -> bool:
        return self._inner.is_symlink(path)

    def size(self, path: Path) -> int:
        return self._inner.size(path)

    def mtime(self, path: Path) -> float:
        """Its caller: Cybench's summary, which orders a run's logs by it (Files.mtime)."""
        return self._inner.mtime(path)

    def mtime_ns(self, path: Path) -> int:
        """Its callers: Downloads' verified cache, which Strata's install and missing files read, and Aider's stats
        (`-nt`) (Files.mtime_ns)."""
        return self._inner.mtime_ns(path)

    def read_text(self, path: Path) -> str:
        return self._inner.read_text(path)

    def read_bytes(self, path: Path) -> bytes:
        return self._inner.read_bytes(path)

    def resolve(self, path: Path) -> Path:
        return self._inner.resolve(path)

    def readlink(self, path: Path) -> Path:
        return self._inner.readlink(path)

    def glob(self, directory: Path, pattern: str) -> list[Path]:
        return self._inner.glob(directory, pattern)

    def iterdir(self, directory: Path) -> list[Path]:
        return self._inner.iterdir(directory)

    def write_text(self, path: Path, text: str, *, mode: int | None = None) -> None:
        pass

    def mkdir(self, path: Path) -> None:
        pass

    def remove(self, path: Path) -> None:
        pass

    def rename(self, source: Path, target: Path) -> None:
        pass

    def symlink(self, target: Path, link: Path) -> None:
        pass

    def lock(self, path: Path, *, wait: bool) -> FileLock | None:
        return _NoLock()

    def holds_lock(self, path: Path) -> bool:
        return self._inner.holds_lock(path)
