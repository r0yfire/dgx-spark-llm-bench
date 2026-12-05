"""MemoryFiles: the Files port as an in-memory tree of files, folders and symbolic links."""

import errno
import math
import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

import pytest

from spark_llm.ports import Clock, FileLock, glob_match, glob_parts, glob_sort_key, has_magic, text_bytes


@dataclass
class _File:
    data: bytes | None  # None: a placeholder of `size` bytes without contents
    size: int
    mode: int
    mtime_ns: int


@dataclass
class _Dir:
    mode: int
    mtime_ns: int


@dataclass
class _Link:
    target: Path


type _Node = _File | _Dir | _Link
type LockHolder = Literal["us", "other", "inherited"]


@dataclass(frozen=True)
class _Other:
    """Another process holding a lock; `released_on_wait`: it lets go when this process waits for it. `inherited`:
    a parent of this process, whose open file (and so its lock) this process inherited."""

    released_on_wait: bool
    inherited: bool


class _FakeLock:
    """A lock this process holds in a MemoryFiles, on one file (a node, as flock is on an inode, not a path)."""

    def __init__(self, files: MemoryFiles, file: _File) -> None:
        self._files: MemoryFiles | None = files
        self._file = file

    def write(self, text: str) -> None:
        if self._files is not None:
            data = text_bytes(text)
            self._file.data, self._file.size, self._file.mtime_ns = data, len(data), self._files._now()

    def release(self) -> None:
        files, self._files = self._files, None
        if files is not None:
            del files._locks[id(self._file)]


_ROOT = Path("/")
_NS = 1_000_000_000


def _ns(seconds: float) -> int:
    """A time given as a float, in whole nanoseconds (exactly, rounded down)."""
    return math.floor(Fraction(seconds) * _NS)


def _seconds(ns: int) -> float:
    """A time in nanoseconds as os.stat's st_mtime gives it: sec + nsec * 1e-9 in a double, as CPython builds it, so a
    time just before a whole second can round up to it."""
    return ns // _NS + (ns % _NS) * 1e-9


_MAX_LINKS = 40  # Linux's limit on the links followed in one lookup


def _oserror[E: OSError](kind: type[E], code: int, path: Path, message: str | None = None) -> E:
    return kind(code, message or os.strerror(code), str(path))


def _absolute(path: Path) -> None:
    if not path.is_absolute():
        raise ValueError(f"MemoryFiles takes absolute paths, not {str(path)!r}")


class MemoryFiles:
    """An in-memory file system: files (bytes, mode, mtime), folders and symbolic links, with the semantics the Files
    port states. New files and folders get the modes a umask of 022 gives (0o644, 0o755) and the mtime of `clock`
    (0.0 without one). Set it up with `add_file`, `add_dir` and `add_symlink`, which create missing parent folders,
    and `delete_tree`."""

    def __init__(self, *, clock: Clock | None = None) -> None:
        self._clock = clock
        self._nodes: dict[Path, _Node] = {_ROOT: _Dir(0o755, 0)}  # keyed by paths whose folders are not links
        # flock(2) locks, by the id() of the file (node) they are on; each keeps its node alive
        self._locks: dict[int, tuple[_File, _FakeLock | _Other]] = {}
        self.lock_waits: list[Path] = []  # every `lock(..., wait=True)` that had to wait for another holder

    # -- setting up

    def add_file(
        self,
        path: Path,
        content: bytes | str = b"",
        *,
        size: int | None = None,
        mode: int = 0o644,
        mtime: float | None = None,
        mtime_ns: int | None = None,
    ) -> None:
        """A file holding `content`, or, with `size`, a placeholder of that size whose contents cannot be read (a
        model shard). Its modification time is `mtime` (seconds) or `mtime_ns` (nanoseconds, exact), else the
        clock's."""
        if size is not None and content:
            raise ValueError("a file gets contents or a placeholder size, not both")
        if mtime is not None and mtime_ns is not None:
            raise ValueError("a file gets mtime or mtime_ns, not both")
        data = content.encode() if isinstance(content, str) else content
        stamp = mtime_ns if mtime_ns is not None else self._now() if mtime is None else _ns(mtime)
        file = _File(None, size, mode, stamp) if size is not None else _File(data, len(data), mode, stamp)
        self._add(path, file)

    def add_dir(self, path: Path, *, mode: int = 0o755) -> None:
        self.mkdir(path)
        node = self._walk(path, follow=True)[1]
        assert isinstance(node, _Dir)
        node.mode = mode

    def add_symlink(self, link: Path, target: Path) -> None:
        self._add(link, _Link(target))

    def delete_tree(self, path: Path) -> None:
        """Set-up, not a port method: what another program's `rm -rf path` leaves (a folder and everything in it, a
        file, or a link, never what it points to; nothing there is fine), for a test's tree or a FakeCommands effect.
        The package removes no tree itself: its `rm -rf` is a Commands.run, as the oracle's is a `run`."""
        physical, node = self._walk(path, follow=False)
        if physical == _ROOT:
            raise _oserror(PermissionError, errno.EPERM, path, "MemoryFiles will not remove /")
        for key in self._tree(physical) if node is not None else []:
            del self._nodes[key]

    def require_folder(self, path: Path) -> None:
        """Raise what starting a program in `path` raises when it is not a folder (FileNotFoundError, or
        NotADirectoryError for a file): for the fakes that share this MemoryFiles."""
        node = self._stat(path)
        if node is None:
            raise _oserror(FileNotFoundError, errno.ENOENT, path)
        if not isinstance(node, _Dir):
            raise _oserror(NotADirectoryError, errno.ENOTDIR, path)

    def mode(self, path: Path) -> int:
        """The permission bits of what `path` names (following links)."""
        node = self._existing(path)
        assert not isinstance(node, _Link)
        return node.mode

    def hold_lock(self, path: Path, *, released_on_wait: bool = True, inherited: bool = False) -> None:
        """Another process takes the lock on `path` (`exec 9>>path; flock 9`: the file is made when missing, and
        nothing is written). With `released_on_wait` it lets go as soon as this process waits for it (`lock` with
        `wait`); without, such a wait fails the test, since it would never end. With `inherited` it is this
        process's parent, whose locked descriptor this process has too (`holds_lock` is then True): waiting for it
        fails the test, since the parent waits for this process."""
        file = self._open_for_lock(path)
        if id(file) in self._locks:
            raise ValueError(f"the lock on {path} is already held")
        self._locks[id(file)] = (file, _Other(released_on_wait and not inherited, inherited))

    def locked_by(self, path: Path) -> LockHolder | None:
        """Who holds the lock on the file `path` names: "us" (a lock `lock` gave and not yet released), "other"
        (`hold_lock`), "inherited" (`hold_lock(..., inherited=True)`), or None."""
        held = self._held(path)
        if held is None:
            return None
        return "us" if isinstance(held, _FakeLock) else "inherited" if held.inherited else "other"

    def _held(self, path: Path) -> _FakeLock | _Other | None:
        node = self._stat(path)
        entry = self._locks.get(id(node)) if isinstance(node, _File) else None
        return None if entry is None else entry[1]

    # -- reads

    def exists(self, path: Path) -> bool:
        return self._stat(path) is not None

    def is_file(self, path: Path) -> bool:
        return isinstance(self._stat(path), _File)

    def is_dir(self, path: Path) -> bool:
        return isinstance(self._stat(path), _Dir)

    def is_executable(self, path: Path) -> bool:
        node = self._stat(path)  # the files here are the user's own: the owner's execute bit decides
        return isinstance(node, _File | _Dir) and bool(node.mode & 0o100)

    def is_symlink(self, path: Path) -> bool:
        return isinstance(self._lstat(path), _Link)

    def size(self, path: Path) -> int:
        node = self._existing(path)
        if not isinstance(node, _File):
            pytest.fail(f"MemoryFiles has no size for the folder {path}")
        return node.size

    def mtime(self, path: Path) -> float:
        return _seconds(self.mtime_ns(path))

    def mtime_ns(self, path: Path) -> int:
        node = self._existing(path)
        assert not isinstance(node, _Link)
        return node.mtime_ns

    def read_bytes(self, path: Path) -> bytes:
        node = self._existing(path)
        if isinstance(node, _Dir):
            raise _oserror(IsADirectoryError, errno.EISDIR, path)
        assert isinstance(node, _File)
        if node.data is None:
            pytest.fail(f"{path} is a placeholder of {node.size} bytes: the test gave it no contents to read")
        return node.data

    def read_text(self, path: Path) -> str:
        return self.read_bytes(path).decode("utf-8")

    def resolve(self, path: Path) -> Path:
        return self._walk(path, follow=True)[0]

    def readlink(self, path: Path) -> Path:
        node = self._lstat(path)
        if node is None:
            raise _oserror(FileNotFoundError, errno.ENOENT, path)
        if not isinstance(node, _Link):
            raise _oserror(OSError, errno.EINVAL, path, "not a symbolic link")
        return node.target

    def glob(self, directory: Path, pattern: str) -> list[Path]:
        parts = glob_parts(pattern)
        _absolute(directory)
        found = [directory]
        for part in parts:
            step: list[Path] = []
            for base in found:
                if not has_magic(part):
                    step.append(base / part)  # a plain name is not listed, only checked at the end, as bash does
                    continue
                physical, node = self._walk_quiet(base)
                if isinstance(node, _Dir):
                    step += [base / name for name in self._names(physical) if glob_match(name, part)]
            found = step
        return sorted((path for path in found if self._lstat(path) is not None), key=glob_sort_key)

    def iterdir(self, directory: Path) -> list[Path]:
        physical, node = self._walk(directory, follow=True)
        if node is None:
            raise _oserror(FileNotFoundError, errno.ENOENT, directory)
        if not isinstance(node, _Dir):
            raise _oserror(NotADirectoryError, errno.ENOTDIR, directory)
        return sorted((directory / name for name in self._names(physical)), key=glob_sort_key)

    # -- writes

    def write_text(self, path: Path, text: str, *, mode: int | None = None) -> None:
        physical, node = self._walk(path, follow=True)  # through a link, even a dangling one, to its target
        data = text.encode("utf-8")
        if isinstance(node, _Dir):
            raise _oserror(IsADirectoryError, errno.EISDIR, path)
        if isinstance(node, _File):
            node.data, node.size, node.mtime_ns = data, len(data), self._now()
            node.mode = node.mode if mode is None else mode
            return
        self._parent_dir(physical, path)
        self._nodes[physical] = _File(data, len(data), 0o644 if mode is None else mode, self._now())

    def mkdir(self, path: Path) -> None:
        if isinstance(self._stat(path), _Dir):
            return
        if self._lstat(path) is not None:
            raise _oserror(FileExistsError, errno.EEXIST, path)
        if path.parent != path and self._lstat(path.parent) is None:
            self.mkdir(path.parent)
        physical, _ = self._walk(path, follow=True)
        self._parent_dir(physical, path)
        self._nodes[physical] = _Dir(0o755, self._now())

    def remove(self, path: Path) -> None:
        physical, node = self._walk(path, follow=False)
        if isinstance(node, _Dir):
            raise _oserror(IsADirectoryError, errno.EISDIR, path)
        if node is not None:
            del self._nodes[physical]

    def rename(self, source: Path, target: Path) -> None:
        src, node = self._walk(source, follow=False)
        dst, existing = self._walk(target, follow=False)
        if node is None:
            raise _oserror(FileNotFoundError, errno.ENOENT, source)
        self._parent_dir(dst, target)
        if dst == src:
            return
        if isinstance(node, _Dir) and dst.is_relative_to(src):
            raise _oserror(OSError, errno.EINVAL, target, "cannot move a folder into itself")
        if isinstance(existing, _Dir):
            if not isinstance(node, _Dir):
                raise _oserror(IsADirectoryError, errno.EISDIR, target)
            if self._names(dst):
                raise _oserror(OSError, errno.ENOTEMPTY, target)
        elif existing is not None and isinstance(node, _Dir):
            raise _oserror(NotADirectoryError, errno.ENOTDIR, target)
        self._nodes.pop(dst, None)
        for key in self._tree(src):
            self._nodes[dst / key.relative_to(src)] = self._nodes.pop(key)

    def symlink(self, target: Path, link: Path) -> None:
        physical, node = self._walk(link, follow=False)
        if node is not None:
            raise _oserror(FileExistsError, errno.EEXIST, link)
        self._parent_dir(physical, link)
        self._nodes[physical] = _Link(target)

    def lock(self, path: Path, *, wait: bool) -> FileLock | None:
        file = self._open_for_lock(path)
        entry = self._locks.get(id(file))
        held = None if entry is None else entry[1]
        if held is not None and not wait:
            return None
        if isinstance(held, _FakeLock):
            pytest.fail(f"this process would wait for itself forever: it already holds the lock on {path}")
        if isinstance(held, _Other):
            if held.inherited:
                pytest.fail(
                    f"waiting for the lock on {path}, which this process's parent holds and waits for this process"
                )
            if not held.released_on_wait:
                pytest.fail(f"waiting for the lock on {path}, which another holder keeps: it would wait forever")
            self.lock_waits.append(path)
        lock = _FakeLock(self, file)
        self._locks[id(file)] = (file, lock)
        return lock

    def holds_lock(self, path: Path) -> bool:
        held = self._held(path)
        return isinstance(held, _FakeLock) or (isinstance(held, _Other) and held.inherited)

    def _open_for_lock(self, path: Path) -> _File:
        """Open `path` as `>>` does (made when missing, never truncated): the file."""
        physical, node = self._walk(path, follow=True)
        if isinstance(node, _Dir):
            raise _oserror(IsADirectoryError, errno.EISDIR, path)
        if node is None:
            self._parent_dir(physical, path)
            node = self._nodes[physical] = _File(b"", 0, 0o644, self._now())
        assert isinstance(node, _File)
        return node

    # -- the tree

    def _now(self) -> int:
        """The clock's time in nanoseconds (0 without a clock)."""
        return _ns(self._clock.now().timestamp()) if self._clock is not None else 0

    def _walk(self, path: Path, *, follow: bool) -> tuple[Path, _Node | None]:
        """The path with its links followed (the last one only with `follow`), and its node or None. Once a part is
        missing, or a file stands where a folder should, the rest is kept as written and the node is None."""
        _absolute(path)
        pending = list(reversed(path.parts[1:]))
        current, missing, links = _ROOT, False, 0
        while pending:
            part = pending.pop()
            if part == "..":
                current = current.parent
                continue
            candidate = current / part
            node = None if missing else self._nodes.get(candidate)
            if isinstance(node, _Link) and (pending or follow):
                links += 1
                if links > _MAX_LINKS:
                    raise _oserror(OSError, errno.ELOOP, path)
                if node.target.is_absolute():
                    current = _ROOT
                pending += reversed(node.target.parts[1:] if node.target.is_absolute() else node.target.parts)
                continue
            if node is None or (pending and not isinstance(node, _Dir)):
                missing = True
            current = candidate
        return current, None if missing else self._nodes[current]

    def _walk_quiet(self, path: Path) -> tuple[Path, _Node | None]:
        """`_walk` following links, with a link loop read as nothing there, as `[ -e ]` reads it."""
        try:
            return self._walk(path, follow=True)
        except OSError as error:
            if error.errno != errno.ELOOP:
                raise
            return path, None

    def _stat(self, path: Path) -> _Node | None:
        return self._walk_quiet(path)[1]

    def _lstat(self, path: Path) -> _Node | None:
        try:
            return self._walk(path, follow=False)[1]
        except OSError as error:
            if error.errno != errno.ELOOP:
                raise
            return None

    def _existing(self, path: Path) -> _Node:
        node = self._walk(path, follow=True)[1]
        if node is None:
            raise _oserror(FileNotFoundError, errno.ENOENT, path)
        return node

    def _parent_dir(self, physical: Path, path: Path) -> None:
        """Raise what the system raises when the folder `path` goes into (at `physical.parent`) is not a folder."""
        parent = self._nodes.get(physical.parent)
        if parent is None:
            raise _oserror(FileNotFoundError, errno.ENOENT, path)
        if not isinstance(parent, _Dir):
            raise _oserror(NotADirectoryError, errno.ENOTDIR, path)

    def _names(self, physical: Path) -> list[str]:
        return [key.name for key in self._nodes if key != _ROOT and key.parent == physical]

    def _tree(self, physical: Path) -> list[Path]:
        """`physical` and, for a folder, everything under it."""
        if not isinstance(self._nodes.get(physical), _Dir):
            return [physical]
        return [key for key in self._nodes if key.is_relative_to(physical)]

    def _add(self, path: Path, node: _Node) -> None:
        if self._lstat(path) is not None:
            raise ValueError(f"{path} is already there")
        self.mkdir(path.parent)
        self._nodes[self._walk(path, follow=False)[0]] = node
