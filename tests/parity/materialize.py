"""Scenario trees on real disk: one side's case folder, the tree written into it, snapshots and their differences.

Each side (the Bash oracle, the package) gets a case folder of its own:

  <root>/home/    the state folder, SPARK_LLM_HOME ({BASE}; another name for a variant whose home has a space)
  <root>/user/    HOME ({HOME})
  <root>/work/    the folder the tool runs in ({WORK}), with two files so an unquoted `*` has something to match
  <root>/bin/     stubs/ (world-answered commands) and tools/ (the allowed real tools), the only PATH
  <root>/world/   the compiled world (world.py)        <root>/trace/  one record per call (trace.py)
  <root>/state/   which response each answer gave last <root>/pids    the harness's dummy processes
  <root>/tmp/     the run's TMPDIR                     <root>/made    what the harness made (stubs/helpers.py)
  <root>/out, err, in    the run's stdout, stderr and stdin
A tool may change only the state folder, HOME, the working folder and TMPDIR (Side.writable), checked against their
physical paths as laid out here (stubs/helpers.physical_tops), never as they are now; the rest is the harness's own.

This module imports nothing from pydantic, so stubs/helpers.py can load it quickly for the world's effects.
"""

import os
import shlex
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORACLE_DIR = HERE.parent / "oracle"
STUB_CORE = HERE / "stubs" / "stub.sh"
DEFAULT_MTIME = 1767225600
SMALL = 64 * 1024  # files up to this size are compared by their bytes, larger ones by their size
WORK_FILES = ("x1.txt", "x2.txt")


@dataclass(frozen=True)
class Side:
    """One side's case folder and the values its placeholders stand for."""

    root: Path
    home_name: str = "home"
    repo: Path = ORACLE_DIR

    @property
    def base(self) -> Path:
        return self.root / self.home_name

    @property
    def user(self) -> Path:
        return self.root / "user"

    @property
    def work(self) -> Path:
        return self.root / "work"

    @property
    def stubs(self) -> Path:
        return self.root / "bin" / "stubs"

    @property
    def tools(self) -> Path:
        return self.root / "bin" / "tools"

    @property
    def tmp(self) -> Path:
        return self.root / "tmp"

    @property
    def writable(self) -> tuple[Path, ...]:
        """The folders a tool may change anything in: the state folder, HOME, the working folder and TMPDIR. The rest
        of the case folder (stub.conf, side.json, world/, bin/, errors, trace/, state/, pids, made...) is the
        harness's own and read-only to both tools (stubs/helpers.writable, stubs/guard.sh)."""
        return (self.base, self.user, self.work, self.tmp)

    @property
    def world(self) -> Path:
        return self.root / "world"

    @property
    def trace(self) -> Path:
        return self.root / "trace"

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def pids(self) -> Path:
        return self.root / "pids"

    @property
    def errors(self) -> Path:
        return self.root / "errors"

    @property
    def out(self) -> Path:
        return self.root / "out"

    @property
    def err(self) -> Path:
        return self.root / "err"

    @property
    def input(self) -> Path:
        return self.root / "in"

    def placeholders(self) -> dict[str, str]:
        """Placeholder -> this side's path, longest path first (so {BASE} wins over {SIDE}, which holds it)."""
        values = {
            "{BASE}": str(self.base),
            "{HOME}": str(self.user),
            "{WORK}": str(self.work),
            "{REPO}": str(self.repo),
            "{SIDE}": str(self.root),
        }
        return dict(sorted(values.items(), key=lambda item: -len(item[1])))

    def resolve(self, text: str) -> str:
        for name, value in self.placeholders().items():
            text = text.replace(name, value)
        return text


@dataclass(frozen=True)
class Node:
    """An entry of a tree, its placeholders resolved."""

    path: Path
    type: str = "file"
    content: bytes | None = None
    size: int | None = None
    mode: int | None = None
    mtime: int = DEFAULT_MTIME
    target: str | None = None


def nodes(entries: Iterable[object], side: Side) -> list[Node]:
    """Entries (scenario.Entry objects or their dicts) as Nodes of `side`."""
    found = []
    for entry in entries:
        data: Mapping[str, object] = entry if isinstance(entry, Mapping) else entry.__dict__
        content = data.get("content")
        mode = data.get("mode")
        target = data.get("target")
        size = data.get("size")
        found.append(
            Node(
                path=Path(side.resolve(str(data["path"]))),
                type=str(data.get("type") or "file"),
                content=None if content is None else side.resolve(str(content)).encode(),
                size=None if size is None else int(str(size)),
                mode=None if mode is None else int(str(mode), 8),
                mtime=int(str(data.get("mtime") or DEFAULT_MTIME)),
                target=None if target is None else side.resolve(str(target)),
            )
        )
    return found


def stub_script(side: Side, kind: str) -> str:
    """A thin stub: it names its case folder and sources the stub core (stubs/stub.sh)."""
    return f"#!/bin/bash -p\nP_SIDE={shlex.quote(str(side.root))}\nP_KIND={kind}\n. {shlex.quote(str(STUB_CORE))}\n"


def _held(path: Path, side: Side, *, follow: bool, effect: bool) -> None:
    """Where a node may be written or a path removed. A world answer's effects (`effect`: what a tool's command does)
    only where a tool may write (helpers.writable: the state folder, HOME, the working folder and TMPDIR, as written
    and physically, against their fixed physical paths), so an effect whose path runs through a link a tool made (one
    to the case folder, or a writable folder made a link) never lands among the harness's own files; the harness's own
    materialization of the scenario anywhere inside the case folder (its machine/ folder too: kit machine-cuda).
    ValueError otherwise, before anything is written."""
    from tests.parity.stubs import helpers  # (helpers loads this module itself, lazily)

    if effect:
        if not helpers.writable(path, side.root, side.writable, follow=follow):
            raise ValueError(
                f"{path} is not in a folder a tool may write ({side.root}'s state folder, HOME, working folder or "
                "TMPDIR), or is reached through a link that points out of them"
            )
    elif not helpers.inside(path, side.root, follow=follow):
        raise ValueError(f"{path} is outside the case folder {side.root} (or reached through a link that points out)")


def write_nodes(found: Iterable[Node], side: Side, *, effect: bool = False) -> None:
    """Write the nodes into `side`'s folder: parents created as needed, sparse files by truncation, real symlinks,
    modes and modification times (folders' times last, deepest first, since writing into a folder changes its own).
    `effect`: a world answer's effects, held to the folders a tool may write (`_held`); each node is checked as it is
    written, so a link an earlier node made is followed for the next."""
    folders: list[Node] = []
    for node in found:
        # a file or link replaces what is there (the entry itself); mkdir follows
        _held(node.path, side, follow=node.type == "dir", effect=effect)
        node.path.parent.mkdir(parents=True, exist_ok=True)
        if node.type == "dir":
            node.path.mkdir(exist_ok=True)
            folders.append(node)
            continue
        if node.path.is_symlink() or node.path.is_file():
            node.path.unlink()
        if node.type == "symlink":
            if node.target is None:
                raise ValueError(f"symlink {node.path} has no target")
            os.symlink(node.target, node.path)
            os.utime(node.path, (node.mtime, node.mtime), follow_symlinks=False)
            continue
        if node.type == "stub":  # any content goes after the stub's own lines, which never return
            data = stub_script(side, "tree").encode() + (node.content or b"")
            mode = 0o755 if node.mode is None else node.mode
        else:
            data = node.content if node.content is not None else b""
            mode = 0o644 if node.mode is None else node.mode
        with open(node.path, "wb") as stream:
            stream.write(data)
            if node.size is not None and node.content is None and node.type == "file":
                stream.truncate(node.size)  # sparse: no block is written
        os.chmod(node.path, mode)
        os.utime(node.path, (node.mtime, node.mtime))
        if node.type == "stub":  # one of the programs the package side may run (helpers.runnable)
            from tests.parity.stubs import helpers

            helpers.register_file(side.root, node.path)
    for node in sorted(folders, key=lambda node: -len(node.path.parts)):
        os.chmod(node.path, 0o755 if node.mode is None else node.mode)
        os.utime(node.path, (node.mtime, node.mtime))


def remove_paths(paths: Iterable[str], side: Side) -> None:
    """A world answer's effects: remove each path (the entry itself; a folder's tree, never through a link in it),
    only where a tool may write (`_held`)."""
    for text in paths:
        path = Path(side.resolve(text))
        _held(path, side, follow=False, effect=True)
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            for child in sorted(path.rglob("*"), key=lambda p: -len(p.parts)):
                if child.is_symlink() or not child.is_dir():
                    child.unlink()
                else:
                    child.rmdir()
            path.rmdir()


def materialize(scenario: object, root: Path, *, home_name: str = "home", repo: Path = ORACLE_DIR) -> Path:
    """Write `scenario`'s tree (scenario.tree(scenario), placeholders resolved for this side) under `root`, with the
    case folder's fixed layout, and return the state folder ({BASE})."""
    from tests.parity import scenario as scenarios  # pydantic: imported here, not by the stubs' helper

    side = Side(root, home_name, repo)
    for folder in (side.user, side.work, side.stubs, side.tools, side.world, side.trace, side.state):
        folder.mkdir(parents=True, exist_ok=True)
    for name in WORK_FILES:
        (side.work / name).write_text(f"{name}\n")
    assert isinstance(scenario, scenarios.Scenario)
    write_nodes(nodes(scenarios.tree(scenario), side), side)
    return side.base


@dataclass(frozen=True)
class Item:
    """One path of a snapshot. `content` is the bytes of a small file; `mtime_ns` only tells a change on one side."""

    type: str
    mode: int | None = None
    size: int | None = None
    target: str | None = None
    content: bytes | None = None
    mtime_ns: int = 0

    def shown(self) -> dict[str, object]:
        """What is compared across the sides (never the time)."""
        found: dict[str, object] = {"type": self.type}
        if self.mode is not None:
            found["mode"] = oct(self.mode)
        if self.type == "file":
            found["size"] = self.size
            if self.content is not None:
                found["content"] = self.content.decode("utf-8", "replace")
        if self.target is not None:
            found["target"] = self.target
        return found


@dataclass
class TreeDiff:
    added: dict[str, Item] = field(default_factory=dict)
    removed: dict[str, Item] = field(default_factory=dict)
    changed: dict[str, tuple[Item, Item]] = field(default_factory=dict)


def snapshot(side: Side) -> dict[str, Item]:
    """Every path under the state folder, the home folder, the work folder and the run's TMPDIR ({SIDE}/tmp, so a
    temporary file one tool leaves behind is a difference), keyed by its placeholder form."""
    found: dict[str, Item] = {}
    tops = ((side.base, "{BASE}"), (side.user, "{HOME}"), (side.work, "{WORK}"), (side.tmp, "{SIDE}/tmp"))
    for top, name in tops:
        if not top.exists() and not top.is_symlink():
            continue
        found[name] = _item(top)
        if top.is_symlink():  # a tool made the folder a link: the link is the change, what it leads to is not read
            continue
        for folder, dirs, files in os.walk(top):
            for entry in sorted(dirs + files):
                path = Path(folder) / entry
                found[name + str(path)[len(str(top)) :]] = _item(path)
    return found


def _item(path: Path) -> Item:
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode):
        return Item("symlink", target=os.readlink(path), mtime_ns=info.st_mtime_ns)
    if stat.S_ISDIR(info.st_mode):
        return Item("dir", mode=stat.S_IMODE(info.st_mode), mtime_ns=info.st_mtime_ns)
    if stat.S_ISREG(info.st_mode):
        content = path.read_bytes() if info.st_size <= SMALL else None
        return Item("file", stat.S_IMODE(info.st_mode), info.st_size, content=content, mtime_ns=info.st_mtime_ns)
    return Item("other", mode=stat.S_IMODE(info.st_mode), mtime_ns=info.st_mtime_ns)


def diff(before: Mapping[str, Item], after: Mapping[str, Item]) -> TreeDiff:
    """What one side's run changed in its tree. A folder whose only change is its time is not a change."""
    result = TreeDiff()
    for path, item in after.items():
        old = before.get(path)
        if old is None:
            result.added[path] = item
        elif old != item and (item.type != "dir" or old.shown() != item.shown()):
            result.changed[path] = (old, item)
    for path, item in before.items():
        if path not in after:
            result.removed[path] = item
    return result
