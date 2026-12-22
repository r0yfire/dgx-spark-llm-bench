"""The scratch state (review of Task 29, F6; its re-reviews, N2, N8, B1, B3): what the Spark tier works on unless told
to use the real state, and what the verification harness's negative cases and fresh install change.

An overlay mount: the real state folder is the read-only lower layer, the upper and work layers sit in a scratch area
on one file system, and the merged mount is the scratch state. Every write to the merged tree lands in the upper layer
(a write to a file of the lower layer copies it up first), so the real state's files are never written through it, and
a Docker bind mount of a merged path sees the merged tree (the mount is made in the caller's mount namespace). The
mount and unmount run as `sudo -n mount|umount` (Overlay).

What the overlay cannot do by itself, prepare() does in the merged tree before anything runs:
- only the run markers at the top level are hidden (the key, `.active`, `.active.json`, the lock, PID files), or, with
  `keep`, everything but the paths kept. Nothing else is left out;
- every spelling of the state's path is made the merged path: in every text file (a file whose first 8 KiB hold no NUL
  byte: a venv script's shebang, `bin/activate`, `pyvenv.cfg`, `.pth` files, editable finders, `direct_url.json`, a
  build's Makefiles), each absolute path read lexically (`//`, `/./`, `..`, a trailing slash) and through the links on
  its way; and in every absolute link. So the scratch's venvs and tools are its own;
- every link is then judged from its place in the merged tree, read lexically and through the links on its way, broken
  or not: one that lands in the real state, in its parent or anywhere outside the merged tree refuses the scratch
  (ScratchError, naming each), but for a container's own path (an absolute target under a folder the host does not
  have, away from /home, $HOME, the state and its parent) and a file no one here can write outside those; both are
  listed (Prepared) for the evidence;
- a regular file this user cannot read (one the tools' containers wrote as root, mode 600: ruling R29-8) is left as it
  is and listed: the overlay keeps it read-only to the scratch (a write copies it up), the rewrite cannot apply to it,
  and the fingerprint covers it by its metadata. One this user cannot read yet can write refuses the scratch (it
  should not happen), and so does a special file (a FIFO, socket or device reaches past the overlay);
- a text naming the state from the home folder (`~/spark-llm`, `$HOME/spark-llm`), which the rewrite does not change,
  is listed: it mentions the state in a form the rewrite does not change, and nothing the harness runs is one.
Nothing else falls back silently: anything that cannot be done raises, a folder of the state this user cannot read
included. A binary file naming the state (a compiled RPATH, a .pyc's source path) is not rewritten: the fingerprint
below is what catches a write through one.

fingerprint() is the check that the real state is as it was: every entry's type, size, mtime, inode, mode and link
target (the evidence folder aside), taken before the mount and after the unmount. A close by another process (the
harness's) acts only on an area this open made: ScratchHome.load checks its name, place, contents, record and token."""

import hmac
import json
import os
import pwd
import re
import secrets
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

MARKERS = (".api_key", ".active", ".active.json", ".bench.lock")  # and every top-level *.pid
EVIDENCE = ("verification",)  # the harness's own evidence, written while a scratch runs: not part of the fingerprint
TEXT_PROBE = 8192  # a file whose first TEXT_PROBE bytes hold a NUL is binary, and is not searched
PATH_CHAR = rb"[A-Za-z0-9._+-]"  # a character that would make a longer name of the state's path (`spark-llm-old`)
RECORD = "scratch.json"  # in the area: the real state's path and fingerprint, for a close by another process
AREA_PREFIX = "spark-llm-scratch."
AREA_ENTRIES = frozenset({"upper", "work", "merged", RECORD})
# An absolute path in text: it starts after a delimiter (or at the start) and runs to the next one.
DELIMITERS = rb"\x00\s'\"`<>|;,(){}\[\]=:"
PATH_TOKEN = re.compile(rb"(?<![^" + DELIMITERS + rb"])/[^" + DELIMITERS + rb"]*")
# Between two names of a path: `./` or `NAME/../`, any number of times (a spelling that comes back to the same place).
DETOUR = rb"(?:\./+|[^/\x00\s'\"`<>|;,(){}\[\]=:]+/+\.\./+)*"


class ScratchError(Exception):
    """The scratch state cannot be made safely: nothing has been run on it."""


@dataclass
class Prepared:
    hidden: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)  # absolute links into the state, retargeted
    texts: list[str] = field(default_factory=list)  # files whose references to the state were rewritten
    # Links that lead out of the scratch and were let be, by why: an absolute target under a path that does not exist
    # on the host (a container's own path: `/src`, `/npm-install`), by that missing path; a file no one here can write
    # outside /home, the state and its parent (a venv's `bin/python` -> `/usr/bin/python3`), by the file.
    container_prefixes: dict[str, int] = field(default_factory=dict)
    read_only_targets: dict[str, int] = field(default_factory=dict)
    # Ruling R29-8: regular files this user cannot read, left as they are (path, owner, mode, size); and texts that
    # mention the state in a form the rewrite does not change (`~/spark-llm`, `$HOME/spark-llm`), which the harness
    # does not run.
    unreadable: list[dict[str, str | int]] = field(default_factory=list)
    unrewritten: list[str] = field(default_factory=list)


def owner_name(uid: int) -> str:
    """A user's name, or its number when the system has no name for it."""
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def _refuse(error: OSError) -> None:
    raise ScratchError(f"cannot read {error.filename}: {error.strerror}; nothing of the state may be left unchecked")


def _walk(root: Path) -> Iterator[tuple[str, Path, os.stat_result]]:
    """Every entry under `root`, links not followed: (relative path, path, lstat). A folder it cannot read raises."""
    for folder, dirs, files in os.walk(root, onerror=_refuse):
        dirs.sort()
        for name in sorted(dirs) + sorted(files):
            path = Path(folder) / name
            yield path.relative_to(root).as_posix(), path, path.lstat()


def lexical(path: str) -> str:
    """`path` as the file system would read it, worked out on the text alone: `//`, `/./`, `..` and a trailing slash
    resolved, links not followed (a leading `//` is `/` on Linux)."""
    norm = os.path.normpath(path)
    return "/" + norm.lstrip("/") if norm.startswith("//") else norm


def _spellings(lower: Path) -> list[str]:
    """The real state's path as given and as resolved (a home reached through a link), each made lexical."""
    return list(dict.fromkeys((lexical(str(lower)), str(lower.resolve()))))


def _inside(target: str, spellings: Sequence[str]) -> str | None:
    """The part of a lexical `target` under the real state ("" for the state itself), or None when it is not there."""
    for spelled in spellings:
        if target == spelled:
            return ""
        if target.startswith(spelled + "/"):
            return target[len(spelled) + 1 :]
    return None


def _in_state(target: str, spellings: Sequence[str]) -> str | None:
    """The part of an absolute `target` under the real state, read lexically or, failing that, through the links on
    its way (`/tmp/x` for `/private/tmp/x`): every spelling of the state's path."""
    norm = lexical(target)
    inner = _inside(norm, spellings)
    return inner if inner is not None else _inside(os.path.realpath(norm), spellings)


def _in_merged(inner: str, merged: Path) -> Path:
    """The merged path for the part `inner` of the state: joined name by name, so `/models` never escapes it."""
    return merged.joinpath(*PurePosixPath(inner).parts) if inner else merged


def _embedded_pattern(spelled: str) -> re.Pattern[bytes]:
    """The state's path as text may spell it inside a word (`-I/state/include`, `-Wl,-rpath,/state/lib`): its names in
    order, each after `/` (one or more after the first), with `./` or `NAME/../` detours between them, no longer name
    after it; with the rest of the path that follows, so the whole is read lexically before it is rewritten."""
    names = [re.escape(name.encode()) for name in spelled.strip("/").split("/")]
    body = rb"/" + DETOUR + names[0] + b"".join(rb"/+" + DETOUR + name for name in names[1:])
    return re.compile(body + rb"(?!" + PATH_CHAR + rb")[^" + DELIMITERS + rb"]*")


def _referring_text(path: Path) -> bytes | None:
    """The file's bytes when it is text (no NUL in its first TEXT_PROBE bytes); None for a binary file. A file this
    user may not read raises PermissionError, for prepare() to judge (R29-8); any other failure refuses the scratch."""
    try:
        with path.open("rb") as handle:
            head = handle.read(TEXT_PROBE)
            if b"\0" in head:
                return None
            return head + handle.read()
    except PermissionError:
        raise
    except OSError as error:
        _refuse(error)
        raise  # never reached: _refuse raises


def _unreadable(rel: str, path: Path, info: os.stat_result, prepared: Prepared) -> str | None:
    """A regular file this user cannot read (ruling R29-8): listed, and left as it is, when this user cannot write it
    either; else why it refuses the scratch."""
    mode = f"{stat.S_IMODE(info.st_mode):03o}"
    if os.access(path, os.W_OK):
        return f"{rel}: this user cannot read it, yet can write it ({owner_name(info.st_uid)}, mode {mode})"
    prepared.unreadable.append({"path": rel, "owner": owner_name(info.st_uid), "mode": mode, "size": info.st_size})
    return None


SPECIAL = {stat.S_IFIFO: "a FIFO", stat.S_IFSOCK: "a socket", stat.S_IFCHR: "a character device",
           stat.S_IFBLK: "a block device"}  # fmt: skip


def _home_forms(lower: Path) -> re.Pattern[bytes] | None:
    """The state's path as text may give it from the home folder, which the rewrite does not change (`~/spark-llm`,
    `$HOME/spark-llm`, `${HOME}/spark-llm`), with no longer name after it (`~/spark-llm-old` is another folder); None
    when the state is not under $HOME."""
    home = os.environ.get("HOME")
    if not home:
        return None
    rels = {
        spelled[len(base) + 1 :]
        for spelled in _spellings(lower)
        for base in (lexical(home), os.path.realpath(home))
        if base != "/" and spelled.startswith(base + "/")
    }
    if not rels:
        return None
    names = b"|".join(re.escape(rel.encode()) for rel in sorted(rels))
    return re.compile(rb"(?:~|\$HOME|\$\{HOME\})/(?:" + names + rb")(?!" + PATH_CHAR + rb")")


class _Rewriter:
    """Every spelling of the state's path in text made the merged path: every absolute path (after a delimiter) that,
    read lexically or through the links on its way, is in the state; then the state's two spellings inside a word
    (`-I/state/include`), each with the rest of its path, read lexically too. A path that enters the state and climbs
    out of it again (`/state/../other`) is not the state's, and stays."""

    def __init__(self, spellings: Sequence[str], merged: Path) -> None:
        self.spellings = spellings
        self.merged = merged
        self.in_merged = tuple(dict.fromkeys((lexical(str(merged)), str(merged.resolve()))))
        self.embedded = [_embedded_pattern(spelled) for spelled in spellings]
        self.seen: dict[bytes, str | None] = {}

    def _token(self, match: re.Match[bytes]) -> bytes:
        raw = match.group(0)
        if raw not in self.seen:
            text = raw.decode("utf-8", "surrogateescape")
            already = _under(lexical(text), self.in_merged)  # rewritten already: never read through its links
            self.seen[raw] = None if already else _in_state(text, self.spellings)
        inner = self.seen[raw]
        if inner is None:
            return raw
        lead = len(raw) - len(raw.lstrip(b"/"))  # `file:///x` keeps its `//`
        trail = b"/" if raw.endswith(b"/") else b""
        return b"/" * (lead - 1) + str(_in_merged(inner, self.merged)).encode() + trail

    def __call__(self, data: bytes) -> bytes:
        data = PATH_TOKEN.sub(self._token, data)
        for pattern in self.embedded:
            data = pattern.sub(self._token, data)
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


@dataclass(frozen=True)
class _Places:
    """Where a link of the merged tree may land, and where it must not (each in every spelling)."""

    merged: tuple[str, ...]
    state: tuple[str, ...]
    parent: tuple[str, ...]
    homes: tuple[str, ...]  # /home, $HOME: never a container's own path

    @classmethod
    def of(cls, lower: Path, merged: Path) -> _Places:
        home = Path(os.environ.get("HOME") or "/home")
        return cls(_both(merged), _both(lower), _both(lower.parent), (*_both(Path("/home")), *_both(home)))


def _both(path: Path) -> tuple[str, ...]:
    """A folder's path as given (made lexical) and as resolved."""
    return tuple(dict.fromkeys((lexical(str(path)), str(path.resolve()))))


def _under(path: str, roots: Sequence[str]) -> bool:
    return any(path == root or path.startswith(root.rstrip("/") + "/") for root in roots)


def _missing_prefix(path: str) -> str | None:
    """The shortest folder above `path` (never `path` itself) that does not exist on the host, if any."""
    parts = PurePosixPath(path).parts
    for n in range(2, len(parts)):
        prefix = str(PurePosixPath(*parts[:n]))
        if not os.path.lexists(prefix):
            return prefix
    return None


def _landing(landed: str, absolute: bool, places: _Places, prepared: Prepared) -> str | None:
    """Where a link that lands at `landed` (read from the scratch) goes wrong, or None when it may stay: inside the
    merged tree; or, reached through an absolute target (`absolute`), outside it under a path the host does not have
    (a container's own); or at a file no one here can write. Its exemption is counted in `prepared`."""
    if _under(landed, places.merged):
        return None
    if _under(landed, places.state):
        return f"lands in the real state ({landed})"
    if _under(landed, places.parent):
        return f"lands in the state's parent folder ({landed})"
    prefix = _missing_prefix(landed) if absolute else None
    if prefix is not None and not _under(prefix, (*places.homes, *places.state, *places.parent)):
        prepared.container_prefixes[prefix] = prepared.container_prefixes.get(prefix, 0) + 1
        return None
    if (
        os.path.isfile(landed)
        and not os.access(landed, os.W_OK)
        and not _under(os.path.realpath(landed), (*places.homes, *places.state, *places.parent))
    ):
        prepared.read_only_targets[landed] = prepared.read_only_targets.get(landed, 0) + 1
        return None
    return f"lands outside the scratch ({landed})"


def _retarget_link(rel: str, path: Path, spellings: Sequence[str], merged: Path, prepared: Prepared) -> str:
    """Make an absolute link into the state (every spelling of the state's path) the merged tree's. Returns the link's
    target as it was, for the judgement's messages."""
    raw = os.readlink(path)
    if os.path.isabs(raw):
        inner = _in_state(raw, spellings)
        if inner is not None:
            path.unlink()
            path.symlink_to(_in_merged(inner, merged))
            prepared.links.append(rel)
    return raw


def _judge_link(rel: str, raw: str, path: Path, places: _Places, prepared: Prepared) -> list[str]:
    """Where the link at `path` (its target was `raw`) lands from its place in the merged tree, read lexically and
    through the links on its way, broken or not; called once every link is retargeted, so a chain through an absolute
    link into the state is followed into the merged tree, whatever order the walk found them in (re-review of fix
    round 3, R1). Returns why it may not stay ([] when it may)."""
    target = os.readlink(path)
    # Read as text from its place (a relative link has no container exemption: it climbs), then through the links on
    # its way as the kernel would (a chain ends in some link's own target; an absolute one, if it leaves the scratch).
    lexically = lexical(os.path.join(os.path.dirname(str(path)), target))
    through_links = os.path.realpath(path)
    found = []
    for landed, absolute in ((lexically, os.path.isabs(target)), (through_links, True)):
        wrong = _landing(landed, absolute, places, prepared)
        if wrong is not None:
            found.append(f"{rel} -> {raw}: {wrong}")
        if lexically == through_links:
            break
    return found


def prepare(lower: Path, merged: Path, keep: Sequence[str] = ()) -> Prepared:
    """Make the merged tree (the overlay of `lower`) safe to run on (re-review of Task 29's fix rounds: N2, B1, R1).
    Hide the run markers at the top level (or, with `keep`, everything but those paths); make every spelling of the
    state's path in text the merged path; retarget every absolute link into the state to the merged tree; then, once
    all of that is done, judge every link from its place in the merged tree, and refuse the scratch (ScratchError,
    naming each) when one lands in the real state, in its parent, or anywhere outside the merged tree, but for a
    container's own path (an absolute target under a path the host does not have, away from /home, the state and its
    parent) and a file no one here can write. A regular file this user cannot read is listed and left as it is, unless
    this user can write it; a special file refuses the scratch (ruling R29-8). Writes only through `merged`."""
    spellings = _spellings(lower)
    places = _Places.of(lower, merged)
    prepared = Prepared(hidden=_hide(merged, keep))
    rewrite = _Rewriter(spellings, merged)
    home_forms = _home_forms(lower)
    links: list[tuple[str, str, Path]] = []
    wrong: list[str] = []
    for rel, path, info in _walk(merged):
        kind = stat.S_IFMT(info.st_mode)
        if kind == stat.S_IFLNK:
            links.append((rel, _retarget_link(rel, path, spellings, merged, prepared), path))
        elif kind in SPECIAL:
            wrong.append(f"{rel}: {SPECIAL[kind]}, which reaches past the overlay")
        elif kind == stat.S_IFREG and rel.split("/", 1)[0] not in EVIDENCE:
            try:
                data = _referring_text(path)
            except PermissionError:
                odd = _unreadable(rel, path, info, prepared)
                if odd is not None:
                    wrong.append(odd)
                continue
            if data is None:
                continue
            if home_forms is not None and home_forms.search(data):
                prepared.unrewritten.append(rel)
            text = rewrite(data)
            if text != data:
                _write_in_scratch(path, text, info)
                prepared.texts.append(rel)
    wrong += [found for rel, raw, path in links for found in _judge_link(rel, raw, path, places, prepared)]
    if wrong:
        raise ScratchError(
            "the state holds what a scratch of it cannot keep apart from the real state; a scratch of it is not safe:"
            "\n  " + "\n  ".join(wrong)
        )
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
        self.area = parent / f"{AREA_PREFIX}unmade"
        self.token = secrets.token_hex(16)  # names this open: a close by another process must give it back
        self.overlay: Overlay | None = None
        self.before: Fingerprint = {}
        self.prepared = Prepared()
        self.live_changes: list[str] = []

    def open(self, keep: Sequence[str] = ()) -> Path:
        real = self.real.resolve()
        if self.parent.resolve() == real or self.parent.resolve().is_relative_to(real):
            raise ScratchError(f"the scratch area cannot be inside the state it overlays ({self.parent})")
        self.parent.mkdir(parents=True, exist_ok=True)
        self.area = Path(tempfile.mkdtemp(prefix=AREA_PREFIX, dir=self.parent))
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
        """Write the area's record (RECORD), so another process can close it (verify/vtool.py overlay-close): the area,
        its open's token, the real state, its fingerprint and what the preparation did."""
        record = {
            "area": str(self.area),
            "token": self.token,
            "real": str(self.real),
            "prepared": asdict(self.prepared),
            "before": self.before,
        }
        (self.area / RECORD).write_text(json.dumps(record))

    @classmethod
    def load(cls, area: Path, *, token: str, parent: Path, run: Callable[[list[str]], int] = run_argv) -> ScratchHome:
        """The scratch state an area's record describes, only when the area is one this run opened (re-review B3): its
        name is AREA_PREFIX's, it sits in `parent`, it holds nothing but upper/, work/, merged/ and its record, the
        record names this area and `token`, and the real state neither holds the area nor lies in it. Anything else
        raises ScratchError, and nothing is touched. Its overlay is the mount at merged/, when there is one."""
        problems = []
        if not area.name.startswith(AREA_PREFIX) or area.is_symlink() or not area.is_dir():
            problems.append(f"{area} is not a folder named {AREA_PREFIX}*")
        elif area.resolve().parent != parent.resolve():
            problems.append(f"{area} is not in the scratch parent {parent}")
        elif not set(os.listdir(area)) <= AREA_ENTRIES or not (area / RECORD).is_file():
            problems.append(f"{area} holds {sorted(os.listdir(area))}, not only {sorted(AREA_ENTRIES)}")
        if problems:
            raise ScratchError(f"not a scratch area this run opened: {problems[0]}; nothing was touched")
        record = json.loads((area / RECORD).read_text())
        real = Path(str(record.get("real", "")))
        if Path(str(record.get("area", ""))).resolve() != area.resolve():
            problems.append(f"its record names the area {record.get('area')!r}")
        if not hmac.compare_digest(str(record.get("token", "")), token):
            problems.append("its record holds another token than this run's")
        if not real.is_absolute() or _under(str(area.resolve()), (str(real.resolve()),)):
            problems.append(f"the real state {real} is not an absolute folder outside the area")
        elif _under(str(real.resolve()), (str(area.resolve()),)):
            problems.append(f"the real state {real} lies in the area")
        if problems:
            raise ScratchError(f"not a scratch area this run opened: {problems[0]}; nothing was touched")
        home = cls(real, parent, run=run)
        home.area = area
        home.token = token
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
