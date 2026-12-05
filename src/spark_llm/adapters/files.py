"""The file system: LocalFiles acts on it; DryRunFiles reads it and drops every change, as a dry run skips the Bash
script's own file writes (the ones a dry run shows go through Commands.run)."""

import contextlib
import errno
import fcntl
import os
import shutil
from pathlib import Path

from spark_llm.ports import FileLock, Files, glob_match, glob_parts, glob_sort_key, has_magic


def _is_real_dir(path: Path) -> bool:
    """A folder, not a link to one."""
    return os.path.isdir(path) and not os.path.islink(path)


class _Flock:
    """A flock(2) held through one open file descriptor."""

    def __init__(self, fd: int) -> None:
        self._fd: int | None = fd

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)  # unlocks the open file, whichever descriptors still share it
        finally:
            os.close(fd)


class _NoLock:
    """What a dry run holds: nothing."""

    def release(self) -> None:
        pass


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
        return os.stat(path).st_mtime

    def mtime_ns(self, path: Path) -> int:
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

    def remove_tree(self, path: Path) -> None:
        if _is_real_dir(path):
            shutil.rmtree(path)
            return
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)

    def rename(self, source: Path, target: Path) -> None:
        os.replace(source, target)

    def symlink(self, target: Path, link: Path) -> None:
        os.symlink(target, link)

    def chmod(self, path: Path, mode: int) -> None:
        os.chmod(path, mode)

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
        return self._inner.mtime(path)

    def mtime_ns(self, path: Path) -> int:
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

    def remove_tree(self, path: Path) -> None:
        pass

    def rename(self, source: Path, target: Path) -> None:
        pass

    def symlink(self, target: Path, link: Path) -> None:
        pass

    def chmod(self, path: Path, mode: int) -> None:
        pass

    def lock(self, path: Path, *, wait: bool) -> FileLock | None:
        return _NoLock()
