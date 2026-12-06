"""The scratch state (review of Task 29, F6; its re-review, N2 and N8): what the Spark tier works on unless told to use
the real state, and what the verification harness's negative cases and fresh install change.

An overlay mount: the real state folder is the read-only lower layer, the upper and work layers sit in a scratch area
on one file system, and the merged mount is the scratch state. Every write to the merged tree lands in the upper layer
(a write to a file of the lower layer copies it up first), so the real state's files are never written through it, and
a Docker bind mount of a merged path sees the merged tree (the mount is made in the host's mount namespace). The
mount and unmount run as `sudo -n mount|umount` (Overlay).

What the overlay cannot do by itself, prepare() does in the merged tree before anything runs:
- a link whose target resolves outside the state, to a folder or to a file this user can write (a venv's interpreter
  aside), is refused (ScratchError): a write through it would land outside the scratch;
- every absolute reference into the real state is rewritten to the merged path, in the upper layer: an absolute link,
  and the state's path in every text file (a file whose first 8 KiB hold no NUL byte): a venv script's shebang (a copied
  `bin/pip` names the real venv's python, which installs into the real site-packages), `bin/activate`, `pyvenv.cfg`,
  `.pth` files, editable-install finders, `direct_url.json`, a build's generated Makefiles. So the scratch's venvs and
  tools are its own. A binary file naming the state (a compiled RPATH, a .pyc's source path) is not rewritten: the
  fingerprint below is what catches a write through one;
- only the run markers at the top level are hidden (the key, `.active`, `.active.json`, the lock, PID files), or, with
  `keep`, everything but the paths kept. Nothing else is left out, and nothing falls back silently: anything that
  cannot be done raises, a folder or file of the state this user cannot read included.

fingerprint() is the check that the real state is as it was: every entry's type, size, mtime, inode, mode and link
target (the evidence folder aside), taken before the mount and after the unmount."""

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

MARKERS = (".api_key", ".active", ".active.json", ".bench.lock")  # and every top-level *.pid
EVIDENCE = ("verification",)  # the harness's own evidence, written while a scratch runs: not part of the fingerprint
TEXT_PROBE = 8192  # a file whose first TEXT_PROBE bytes hold a NUL is binary, and is not searched
PATH_CHAR = rb"[A-Za-z0-9._+-]"  # a character that would make a longer name of the state's path (`spark-llm-old`)
RECORD = "scratch.json"  # in the area: the real state's path and fingerprint, for a close by another process


class ScratchError(Exception):
    """The scratch state cannot be made safely: nothing has been run on it."""


@dataclass
class Prepared:
    hidden: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)  # absolute links into the state, retargeted
    texts: list[str] = field(default_factory=list)  # files whose references to the state were rewritten


def _refuse(error: OSError) -> None:
    raise ScratchError(f"cannot read {error.filename}: {error.strerror}; nothing of the state may be left unchecked")


def _walk(root: Path) -> Iterator[tuple[str, Path, os.stat_result]]:
    """Every entry under `root`, links not followed: (relative path, path, lstat). A folder it cannot read raises."""
    for folder, dirs, files in os.walk(root, onerror=_refuse):
        dirs.sort()
        for name in sorted(dirs) + sorted(files):
            path = Path(folder) / name
            yield path.relative_to(root).as_posix(), path, path.lstat()


def _spellings(lower: Path) -> list[str]:
    """How the real state's path may be written: as given, and resolved (a home reached through a link)."""
    return list(dict.fromkeys((str(lower), str(lower.resolve()))))


def _inside(target: str, spellings: Sequence[str]) -> str | None:
    """The part of `target` under the real state, or None when it is not there."""
    for spelled in spellings:
        if target == spelled:
            return ""
        if target.startswith(spelled + "/"):
            return target[len(spelled) + 1 :]
    return None


def _writable_outside(path: Path, lower: Path) -> bool:
    """Whether a link leads out of the state to something a write could change: a folder, or a file this user can
    write. A venv's interpreter (`bin/python*`) is the one kind of writable file allowed (nothing writes it)."""
    try:
        resolved = path.resolve(strict=True)
    except OSError, RuntimeError:
        return False  # a broken link writes nothing
    if resolved == lower.resolve() or resolved.is_relative_to(lower.resolve()):
        return False
    if resolved.is_dir():
        return True
    if path.parent.name == "bin" and path.name.startswith("python"):
        return False
    return os.access(resolved, os.W_OK)


def _referring_text(path: Path, spellings: Sequence[str]) -> bytes | None:
    """The file's bytes when it is text (no NUL in its first TEXT_PROBE bytes) naming the state; None otherwise."""
    try:
        with path.open("rb") as handle:
            head = handle.read(TEXT_PROBE)
            if b"\0" in head:
                return None
            data = head + handle.read()
    except OSError as error:
        _refuse(error)
    return data if any(spelled.encode() in data for spelled in spellings) else None


def _rewrite(data: bytes, spellings: Sequence[str], merged: Path) -> bytes:
    """`data` with every whole mention of the state's path (not a longer name it begins) made the merged path."""
    for spelled in spellings:
        data = re.sub(re.escape(spelled.encode()) + b"(?!" + PATH_CHAR + b")", str(merged).encode(), data)
    return data


def _write_in_scratch(dest: Path, data: bytes, info: os.stat_result) -> None:
    """Write through the merged mount (into the upper layer), a read-only file made writable for it and back, its
    times kept as the real file's (`info`): to a tool that compares times, the scratch's file is the one it knows."""
    mode = stat.S_IMODE(info.st_mode)
    if not os.access(dest, os.W_OK):
        dest.chmod(mode | stat.S_IWUSR)
    dest.write_bytes(data)
    dest.chmod(mode)
    os.utime(dest, ns=(info.st_atime_ns, info.st_mtime_ns))


def prepare(lower: Path, merged: Path, keep: Sequence[str] = ()) -> Prepared:
    """Make the merged tree (the overlay of `lower`) safe to run on: refuse links out of the state, rewrite every
    absolute reference into the state to `merged`, and hide the run markers at the top level (or, with `keep`,
    everything but those paths). Reads the lower layer, writes only through `merged`."""
    spellings = _spellings(lower)
    prepared = Prepared()
    escapes = [
        f"{rel} -> {os.readlink(path)}"
        for rel, path, info in _walk(lower)
        if stat.S_ISLNK(info.st_mode) and _writable_outside(path, lower)
    ]
    if escapes:
        raise ScratchError(
            "the state holds links out of it that a write could follow; a scratch of it is not safe:\n  "
            + "\n  ".join(escapes)
        )
    for rel, path, info in _walk(lower):
        if rel.split("/", 1)[0] in EVIDENCE:
            continue
        if stat.S_ISLNK(info.st_mode):
            target = os.readlink(path)
            inner = _inside(target, spellings) if os.path.isabs(target) else None
            if inner is not None:
                dest = merged / rel
                dest.unlink()
                dest.symlink_to(str(merged / inner) if inner else str(merged))
                prepared.links.append(rel)
        elif stat.S_ISREG(info.st_mode):
            data = _referring_text(path, spellings)
            text = None if data is None else _rewrite(data, spellings, merged)
            if text is not None and text != data:
                _write_in_scratch(merged / rel, text, info)
                prepared.texts.append(rel)
    prepared.hidden = _hide(merged, keep)
    return prepared


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        for child in path.iterdir():
            _remove(child)
        path.rmdir()
    else:
        path.unlink()


def _hide(merged: Path, keep: Sequence[str]) -> list[str]:
    """Remove from the merged tree the run markers at its top level, or, with `keep`, everything not on the way to a
    kept path. In an overlay, a removal is a whiteout in the upper layer: the lower layer is untouched."""
    hidden = []
    if not keep:
        for entry in sorted(merged.iterdir()):
            if entry.name in MARKERS or (entry.name.endswith(".pid") and not entry.is_dir()):
                _remove(entry)
                hidden.append(entry.name)
        return hidden
    wanted = [Path(rel).parts for rel in keep]

    def prune(folder: Path, depth: int, prefixes: list[tuple[str, ...]]) -> None:
        for entry in sorted(folder.iterdir()):
            here = [parts for parts in prefixes if parts[depth] == entry.name]
            if not here:
                _remove(entry)
                hidden.append(entry.relative_to(merged).as_posix())
            elif all(len(parts) > depth + 1 for parts in here) and entry.is_dir() and not entry.is_symlink():
                prune(entry, depth + 1, here)

    prune(merged, 0, wanted)
    missing = [rel for rel in keep if not (merged / rel).exists()]
    if missing:
        raise ScratchError(f"the state has no {', '.join(missing)} to keep")
    return hidden


@dataclass(frozen=True)
class Overlay:
    """The overlay mount of the real state `lower` in the scratch area `area` (upper/, work/, merged/)."""

    lower: Path
    area: Path

    @property
    def upper(self) -> Path:
        return self.area / "upper"

    @property
    def work(self) -> Path:
        return self.area / "work"

    @property
    def merged(self) -> Path:
        return self.area / "merged"

    def _checked(self, path: Path) -> str:
        text = str(path)
        if any(char in text for char in ",:\\\n"):
            raise ScratchError(f"an overlay mount cannot name {text!r}: it holds a comma, colon or backslash")
        return text

    def mount_argv(self) -> list[str]:
        options = (
            f"lowerdir={self._checked(self.lower)},upperdir={self._checked(self.upper)},"
            f"workdir={self._checked(self.work)}"
        )
        return ["sudo", "-n", "mount", "-t", "overlay", "overlay", "-o", options, self._checked(self.merged)]

    def unmount_argv(self) -> list[str]:
        return ["sudo", "-n", "umount", self._checked(self.merged)]

    def mount(self, run: Callable[[list[str]], int]) -> None:
        for folder in (self.upper, self.work, self.merged):
            folder.mkdir(parents=True, exist_ok=False)
        if run(self.mount_argv()) != 0:
            raise ScratchError(f"could not mount the overlay at {self.merged} ({' '.join(self.mount_argv())})")

    def unmount(self, run: Callable[[list[str]], int]) -> None:
        if run(self.unmount_argv()) != 0:
            raise ScratchError(f"could not unmount {self.merged}: something may still use it; it is left as it is")


type Fingerprint = dict[str, tuple[str, int, int, int, int, str]]


def fingerprint(root: Path) -> Fingerprint:
    """Every entry under the real state (the evidence folder aside): type, size, mtime, inode, mode, link target."""
    found: Fingerprint = {}
    for folder, dirs, files in os.walk(root, onerror=_refuse):
        base = Path(folder)
        if base == root:
            dirs[:] = [d for d in dirs if d not in EVIDENCE]
        for name in dirs + files:
            path = base / name
            info = path.lstat()
            kind = "link" if stat.S_ISLNK(info.st_mode) else "dir" if stat.S_ISDIR(info.st_mode) else "file"
            target = os.readlink(path) if kind == "link" else ""
            size = info.st_size if kind == "file" else 0
            mtime = info.st_mtime_ns if kind != "dir" else 0
            found[path.relative_to(root).as_posix()] = (kind, size, mtime, info.st_ino, info.st_mode, target)
    return found


def fingerprint_changes(before: Fingerprint, after: Fingerprint) -> list[str]:
    lines = []
    for rel in sorted(before.keys() | after.keys()):
        if rel not in after:
            lines.append(f"{rel}: removed")
        elif rel not in before:
            lines.append(f"{rel}: added")
        elif before[rel] != after[rel]:
            lines.append(f"{rel}: changed")
    return lines


def run_argv(argv: list[str]) -> int:
    return subprocess.run(argv, stdin=subprocess.DEVNULL, check=False).returncode


class ScratchHome:
    """One scratch state's life: open() fingerprints the real state, mounts the overlay in a new scratch area under
    `parent` and prepares it (a failure unmounts and removes it, then raises). close(), called once nothing runs from
    the scratch, unmounts (an unmount that fails, the mount busy, raises and leaves everything as it is), removes the
    area (with `sudo -n rm -rf --one-file-system` for the overlay's work folder and files a container wrote as root)
    and returns what changed in the real state ([] when nothing). `run` runs the sudo commands (an argv; its exit
    status)."""

    def __init__(self, real: Path, parent: Path, *, run: Callable[[list[str]], int] = run_argv) -> None:
        self.real = real
        self.parent = parent
        self.run = run
        self.area = parent / "spark-llm-scratch.unmade"
        self.overlay: Overlay | None = None
        self.before: Fingerprint = {}
        self.prepared = Prepared()
        self.live_changes: list[str] = []

    def open(self, keep: Sequence[str] = ()) -> Path:
        real = self.real.resolve()
        if self.parent.resolve() == real or self.parent.resolve().is_relative_to(real):
            raise ScratchError(f"the scratch area cannot be inside the state it overlays ({self.parent})")
        self.parent.mkdir(parents=True, exist_ok=True)
        self.area = Path(tempfile.mkdtemp(prefix="spark-llm-scratch.", dir=self.parent))
        overlay = Overlay(self.real, self.area)
        try:
            self.before = fingerprint(self.real)
            overlay.mount(self.run)  # raises having mounted nothing
        except BaseException:
            shutil.rmtree(self.area, ignore_errors=True)
            raise
        self.overlay = overlay
        try:
            self.prepared = prepare(self.real, overlay.merged, keep)
        except BaseException:
            self.close()
            raise
        return overlay.merged

    def save(self) -> None:
        """Write the area's record (RECORD), so another process can close it (verify/vtool.py overlay-close)."""
        (self.area / RECORD).write_text(json.dumps({"real": str(self.real), "before": self.before}))

    @classmethod
    def load(cls, area: Path, *, run: Callable[[list[str]], int] = run_argv) -> ScratchHome:
        """The scratch state an area's record describes; its overlay is the mount at merged/, when there is one."""
        record = json.loads((area / RECORD).read_text())
        home = cls(Path(record["real"]), area.parent, run=run)
        home.area = area
        home.before = {
            rel: (k, size, mtime, ino, mode, target)
            for rel, (k, size, mtime, ino, mode, target) in record["before"].items()
        }
        if os.path.ismount(area / "merged"):
            home.overlay = Overlay(home.real, area)
        return home

    def close(self, live: Sequence[str] = ()) -> list[str]:
        """Unmount, remove the area, and return what changed in the real state. `live` names top folders a server
        serving from the real state writes to while the scratch is mounted (its log folder, for the harness's cases,
        which need one serving): their changes are kept in live_changes, not returned."""
        if self.overlay is not None:
            self.overlay.unmount(self.run)
            self.overlay = None
        found = fingerprint_changes(self.before, fingerprint(self.real))
        self.live_changes = [line for line in found if line.split(":", 1)[0].split("/", 1)[0] in live]
        changes = [line for line in found if line not in self.live_changes]
        merged = self.area / "merged"
        if os.path.ismount(merged):
            raise ScratchError(f"{merged} is still mounted; the scratch area is left as it is")
        if self.area.exists():
            try:
                shutil.rmtree(self.area)
            except OSError:  # the overlay's work folder and a container's files are root's
                if self.run(["sudo", "-n", "rm", "-rf", "--one-file-system", "--", str(self.area)]) != 0:
                    raise ScratchError(f"could not remove the scratch area {self.area}") from None
        return changes
