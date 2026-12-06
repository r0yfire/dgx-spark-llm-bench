"""A scratch state folder made from the real one (review of Task 29, F6): what the Spark tier works on unless told to
use the real state, and what the verification harness's negative cases change.

Every folder is made anew, every small file copied (its mtime kept, so remembered SHA-256 checks still hold), and
every large file linked: a hard link by default, which a container sees as the file itself (a link to a host path is
broken inside a container), or a symbolic link (`hard_links=False`, or a hard link across file systems). Links are
kept, one into the real state retargeted into the scratch. The tools' writes then land in the scratch: a small file
is a copy, and a download replaces a large file's name, never its content. Left out: the key, what says a server
runs (`.active`, `.active.json`, PID files), the lock, the verification evidence, and the folders no start reads
(logs, results, speed, Cybench's and Aider's checkouts)."""

import fnmatch
import os
import shutil
import stat
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

SMALL = 1 << 20  # a file up to this size is copied; a larger one is linked
SKIP = (
    ".api_key",
    ".active",
    ".active.json",
    "*.pid",
    ".bench.lock",
    "verification",
    "logs",
    "results",
    "speed",
    "cybench",
    "aider-bench",
)


@dataclass
class Made:
    """What make() linked (large files, by path under the state) and where a hard link fell back to a symbolic one."""

    linked: list[str] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)


def _skipped(rel: str, patterns: Iterable[str]) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(name, pattern) for pattern in patterns)


def _walk(root: Path, skip: Sequence[str]) -> Iterator[tuple[str, Path, str]]:
    """Everything under `root`, links not followed: (relative path, path, "dir" | "file" | "link" | "other")."""
    for folder, dirs, files in os.walk(root):
        base = Path(folder)
        kept = []
        for name in sorted(dirs):
            path = base / name
            rel = path.relative_to(root).as_posix()
            if _skipped(rel, skip):
                continue
            if path.is_symlink():
                yield rel, path, "link"
            else:
                yield rel, path, "dir"
                kept.append(name)
        dirs[:] = kept
        for name in sorted(files):
            path = base / name
            rel = path.relative_to(root).as_posix()
            if _skipped(rel, skip):
                continue
            mode = path.lstat().st_mode
            yield rel, path, "link" if stat.S_ISLNK(mode) else "file" if stat.S_ISREG(mode) else "other"


def _place(path: Path, dest: Path, rel: str, source: Path, target: Path, hard: bool, made: Made) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        link = os.readlink(path)
        for spelled in dict.fromkeys((str(source), str(source.resolve()))):
            if link == spelled or link.startswith(spelled + "/"):
                link = str(target) + link[len(spelled) :]
                break
        os.symlink(link, dest)
    elif stat.S_ISREG(info.st_mode) and info.st_size <= SMALL:
        shutil.copy2(path, dest)
    elif stat.S_ISREG(info.st_mode):
        made.linked.append(rel)
        if hard:
            try:
                os.link(path, dest)
                return
            except OSError:
                made.fallbacks.append(rel)
        os.symlink(path.resolve(), dest)


def make(source: Path, target: Path, *, hard_links: bool, only: Sequence[str] = ()) -> Made:
    """The scratch copy of the state folder `source` at `target`, which must not hold anything yet. With `only`,
    just those paths of the state, whole (nothing left out)."""
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"the scratch state {target} is not empty")
    target.mkdir(parents=True, exist_ok=True)
    made = Made()
    for rel in only or ["."]:
        root = source / rel
        base = target / rel
        if root.is_symlink() or not root.is_dir():
            _place(root, base, Path(rel).as_posix(), source, target, hard_links, made)
            continue
        base.mkdir(parents=True, exist_ok=True)
        for inner, path, kind in _walk(root, () if only else SKIP):
            full = (Path(rel) / inner).as_posix() if rel != "." else inner
            if kind == "dir":
                (base / inner).mkdir(parents=True, exist_ok=True)
            elif kind in ("file", "link"):
                _place(path, base / inner, full, source, target, hard_links, made)
    return made
