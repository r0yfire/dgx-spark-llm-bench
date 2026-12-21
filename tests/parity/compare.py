"""Comparing the two sides' Results: traces equal in order, tree changes equal, output and exit status equal, after
normalization (trace.Tokens) and after the listed intentional differences (differences.toml) are applied.

The report names every record one side has and the other does not ("queries one tool made and the other did not"),
then, when both have the same records in another order, the first place they part.
"""

import dataclasses
import difflib
import fnmatch
import functools
import json
import re
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from spark_llm.errors import SparkLlmError
from spark_llm.registry import Registry
from tests.parity.trace import Result, describe

HERE = Path(__file__).resolve().parent
DIFFERENCES = HERE / "differences.toml"


class ParityMismatch(AssertionError):
    """The oracle and the package differ: the case fails, or xfails while its owning task has not landed."""


# The keys differences.toml may use (its header says what each does). A key the comparator does not read would be
# ignored: a misspelt scope (`action` for `actions`) would widen its tolerance to every case, so loading refuses it.
_ITEM_KEYS = frozenset({"id", "reason", "tolerates"})
_TOLERANCE_KEYS = frozenset({"records", "record_fields", "env_names", "tree", "pins", "output"})
_TOLERATES_KEYS = _TOLERANCE_KEYS | {"side", "actions", "dry_run"}
_SIDES = ("bash", "package")


def differences() -> list[dict[str, Any]]:
    """differences.toml's entries, checked: ValueError (naming the file, the entry and the key) for a key the
    comparator does not read, a scope of the wrong type (`actions` a list of action names, `dry_run` true or false),
    or a tolerance without its side."""
    items = list(tomllib.loads(DIFFERENCES.read_text())["difference"])
    for item in items:
        _check(item)
    _check_order(items)
    return items


def _check_order(items: Sequence[Mapping[str, Any]]) -> None:
    """ValueError for a move after a bump, in a later entry or in the same one: the pins are read in the file's order,
    entry by entry and within an entry, and a move reads the package's own folder, whose name may hold a value a bump
    reads as the oracle's (a version or a commit)."""
    bumped = False
    for item in items:
        for spec in (item.get("tolerates") or {}).get("pins", []):
            if bumped and "move" in spec:
                raise ValueError(f"{DIFFERENCES.name}, {item['id']}: a move must come before the bumps")
            bumped = bumped or "bump" in spec


def _check(item: Mapping[str, Any]) -> None:
    where = f"{DIFFERENCES.name}, {item.get('id', '<no id>')}"
    unknown = sorted(set(item) - _ITEM_KEYS) + sorted(set(item.get("tolerates") or {}) - _TOLERATES_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown key {', '.join(repr(key) for key in unknown)}")
    if not isinstance(item.get("id"), str) or not isinstance(item.get("reason"), str):
        raise ValueError(f"{where}: an entry needs an id and a reason, as text")
    tolerates = item.get("tolerates") or {}
    actions, dry_run = tolerates.get("actions"), tolerates.get("dry_run")
    if actions is not None and not (isinstance(actions, list) and all(isinstance(a, str) for a in actions)):
        raise ValueError(f"{where}: actions must be a list of action names, not {actions!r}")
    if dry_run is not None and not isinstance(dry_run, bool):
        raise ValueError(f"{where}: dry_run must be true or false, not {dry_run!r}")
    if _TOLERANCE_KEYS & set(tolerates) and tolerates.get("side") not in _SIDES:
        raise ValueError(f"{where}: side must be one of {', '.join(_SIDES)}, not {tolerates.get('side')!r}")
    if "pins" in tolerates and tolerates.get("side") != "package":
        raise ValueError(f"{where}: pins map the package's pinned form back to the oracle's: side must be package")
    machine = any("bump" in spec or "move" in spec for spec in tolerates.get("pins", []))
    if machine and (actions is not None or dry_run is not None):
        raise ValueError(f"{where}: a bump or move is the machine's (bumps.py), in every case: no actions or dry_run "
                         "scope")  # fmt: skip
    for spec in tolerates.get("pins", []):
        try:
            resolve_pin(spec)
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f"{where}: pins: {spec!r}: {error}") from None
    for spec in tolerates.get("output", []):
        if not (
            isinstance(spec, dict)
            and set(spec) == {"stream", "line", "other"}
            and spec["stream"] in ("stdout", "stderr")
            and isinstance(spec["line"], str)
            and isinstance(spec["other"], str)
        ):
            raise ValueError(f"{where}: output: {spec!r}: needs a stream (stdout or stderr), its line and the other's")


# ---------------------------------------------------------------- pins (Task 24)
#
# A `pins` tolerance maps what the package does with a pin back to what the oracle does without it, on the package's
# side only, and only for the exact values the declarations pin (read from the registry, never a pattern): a pinned
# value that differs from the declared one, a stray argument or any other change is still reported. Each spec names
# one declared pin:
#   { build = "<model>:<engine>" }       its Hugging Face revision (the oracle's MODELS row has none)
#   { setting = "<NAME>" }               a repo setting's revision (DRAFTER_27B_REPO), or an image setting's digest
#   { image = "<owner>:<name>" }         an image pinned by digest (an `image_tags` entry: engine or benchmark, name)
#   { tool = "<package>", requirement = "<requirement>" }   a tools.toml version, as pip is given it
# An image spec may list `files`, the tree paths whose content holds the image's name (`.active.json`, run_task.sh).
# A pin the package moved after the oracle's v1.0.0, which keeps the old value (Task 31), maps the new value back to
# the oracle's, `oracle`, written in the spec (and found in the oracle):
#   { bump = "<SETTING>" | "<engine>:<pin>", oracle = "<old value>" }   a setting's default, or an engine's pin
#   { bump = "<engine>:<pin>", chars = <n>, oracle = "<old value>" }     its first n characters (a built image's tag)
# A folder the package keeps elsewhere than the oracle (R31-11: the package lives beside v1.0.0 on the same state, so it
# never writes a folder the Bash tool uses) maps the package's folder back to the oracle's, `oracle`, a folder the
# oracle names under its state folder (`$BASE/<oracle>`):
#   { move = "<engine>:<path>", oracle = "<folder>" }                  the engine's paths.<path>
# Moves come before the bumps in differences.toml, within an entry too: a moved folder's name may hold a bumped value.
# Where the package names the oracle's own folder, it stays apart and fails the case (Moved.guard, OWN_FOLDER).
# A build the package declares and the oracle's MODELS table has no row for (Task 32) drops its own rows, which only
# the package prints, from the package's output: its `list` row and its menu row, numbered by its place in the
# registry, each the whole line exactly (AddedBuild):
#   { added = "<model>:<engine>" }


@functools.cache
def _registry() -> Registry:
    return Registry.load()


BOLD = "\x1b[1m"  # how say starts its line (spark-llm.sh say; the package's console)


def _program(word: str) -> str:
    return word.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class RevisionPin:
    """`hf download <repo> ... --revision <revision> ...` and `Downloading <repo> at <revision>`: the oracle passes no
    revision and says none."""

    repo: str
    revision: str

    def argv(self, argv: list[str]) -> list[str]:
        for at in range(1, len(argv) - 1):
            if _program(argv[at - 1]) == "hf" and argv[at : at + 2] == ["download", self.repo]:
                for index in range(at + 2, len(argv) - 1):
                    if argv[index : index + 2] == ["--revision", self.revision]:
                        return argv[:index] + argv[index + 2 :]
        return argv

    def line(self, line: str) -> str:
        said = f"Downloading {self.repo} at {self.revision}"
        lead = next((bold for bold in ("", BOLD) if line.startswith(bold + said)), None)  # say's line, bold or not
        if lead is not None and line[len(lead + said) :][:1] in ("", " ", "\x1b"):
            return f"{lead}Downloading {self.repo}" + line[len(lead + said) :]
        if line.startswith("+ "):  # a dry run's line: the argv joined with single spaces
            return "+ " + " ".join(self.argv(line[2:].split(" ")))
        return line

    def content(self, path: str, text: str) -> str:
        return text


@dataclass(frozen=True)
class ImagePin:
    """`<repo>@sha256:<digest>` where the oracle names the tag it was read from; and cleanup's `docker rmi <reference>
    <tag>` (both, so the image goes whichever reference it was pulled by) where the oracle's is `docker rmi <tag>`.
    Inside `docker rmi` only that adjacent pair maps: a lone `<reference>` stays as it is (review of Task 24, F1), as
    it untags only the digest of an image the Bash tool pulled by its tag, where the oracle's `<tag>` removes it, and
    is what both remove when the user set the image to the pinned reference."""

    reference: str
    tag: str
    files: tuple[str, ...] = ()

    def argv(self, argv: list[str]) -> list[str]:
        if argv[:2] == ["docker", "rmi"]:
            for index in range(2, len(argv) - 1):
                if argv[index : index + 2] == [self.reference, self.tag]:
                    return argv[:index] + argv[index + 1 :]
            return argv
        return [self.tag if word == self.reference else word for word in argv]

    def line(self, line: str) -> str:
        if line.startswith("+ "):
            return "+ " + " ".join(self.argv(line[2:].split(" ")))
        return line.replace(self.reference, self.tag)

    def content(self, path: str, text: str) -> str:
        return text.replace(self.reference, self.tag) if path in self.files else text


@dataclass(frozen=True)
class ToolPin:
    """`pip install ... <requirement>==<version>` where the oracle installs `<requirement>`, the latest."""

    requirement: str
    version: str

    def argv(self, argv: list[str]) -> list[str]:
        if not (argv and _program(argv[0]) == "pip" and "install" in argv):
            return argv
        pinned = f"{self.requirement}=={self.version}"
        return [self.requirement if word == pinned else word for word in argv]

    def line(self, line: str) -> str:
        if line.startswith("+ "):
            return "+ " + " ".join(self.argv(line[2:].split(" ")))
        return line

    def content(self, path: str, text: str) -> str:
        return text


@dataclass(frozen=True)
class BumpPin:
    """`new`, wherever the package writes it (a word of an argv or part of one, an output line, any text of a record,
    a tree path, a file's content, a link's target), read as `old`: both exact, `new` read from the declarations and
    `old` the oracle's own, never a pattern. The world gives the package the oracle's machine with each `old` read as
    `new` (bumps.py): what the machine holds at the oracle's pin, the package's machine holds at its own."""

    old: str
    new: str

    def text(self, text: str) -> str:
        return text.replace(self.new, self.old)

    def argv(self, argv: list[str]) -> list[str]:
        return [self.text(word) for word in argv]

    def line(self, line: str) -> str:
        return self.text(line)

    def content(self, path: str, text: str) -> str:
        return self.text(text)


# what a moved folder's path may be followed by: `/` and what lies below it, or a character no file name here holds
_FOLDER_END = r"(?![\w.+@~-])"
# What follows the oracle's own folder where the package names it (Moved.guard): the package never writes or runs
# anything in v1.0.0's checkout, and such a path must never read as the package's moved one (review of fix round 2, M3).
OWN_FOLDER = "<v1.0.0's own folder, which the package never names>"


@dataclass(frozen=True)
class Moved:
    """`new`, a folder of the package's own under the state folder, wherever the package writes it (as `BumpPin` reads
    a value), read as `old`, the oracle's folder: both exact, and only as a whole path or the start of one (followed by
    `/` or by a character no file name here holds), so `{BASE}/blazux` is never read in `{BASE}/blazux-hf`. The world
    gives the package the oracle's machine with `old` read as `new` the same way (`forward`, bumps.py)."""

    old: str
    new: str

    def text(self, text: str) -> str:
        return re.sub(re.escape(self.new) + _FOLDER_END, lambda _: self.old, text)

    def guard(self, text: str) -> str:
        """`text` with the oracle's own folder, where the package names it, marked (OWN_FOLDER): read before `text`,
        so it stays apart from the package's folder read as the oracle's, and the comparison shows it."""
        return re.sub(re.escape(self.old) + _FOLDER_END, lambda _: self.old + OWN_FOLDER, text)

    def forward(self, text: str) -> str:
        return re.sub(re.escape(self.old) + _FOLDER_END, lambda _: self.new, text)

    def under(self, home: str) -> Moved:
        """The same move under the state folder `home` written out (the unit tests' oracle runs at a real path)."""
        return Moved(self.old.replace("{BASE}", home), self.new.replace("{BASE}", home))

    def argv(self, argv: list[str]) -> list[str]:
        return [self.text(word) for word in argv]

    def line(self, line: str) -> str:
        return self.text(line)

    def content(self, path: str, text: str) -> str:
        return self.text(text)


@dataclass(frozen=True)
class AddedBuild:
    """A build the oracle has no row for: its rows in `list` (list_models' `  %-14s %-11s %s`) and in the menu (its
    `  %2d) %-48s %s`, numbered by the build's place in the registry), whole lines, which `_unpin` drops from the
    package's output. Nothing else is read as the oracle's: a row with another number or title, or the same text
    inside another line, is still reported."""

    rows: frozenset[str]

    def argv(self, argv: list[str]) -> list[str]:
        return argv

    def line(self, line: str) -> str:
        return line

    def content(self, path: str, text: str) -> str:
        return text


type Pin = RevisionPin | ImagePin | ToolPin | BumpPin | Moved | AddedBuild


@functools.cache
def _oracle_text() -> str:
    return (HERE.parent / "oracle" / "spark-llm.sh").read_text()


def _bump(registry: Registry, spec: Mapping[str, Any]) -> BumpPin:
    """The BumpPin a `bump` spec names: ValueError unless its `oracle` value is text the oracle holds and the declared
    value is another one the oracle never holds (so the package's value maps back to one place only)."""
    name, old, chars = str(spec["bump"]), spec.get("oracle"), spec.get("chars")
    engine, _, key = name.partition(":")
    new = registry.engines[engine].pins[key] if key else registry.setting(name).default
    if chars is not None:
        if not isinstance(chars, int) or isinstance(chars, bool) or chars < 1:
            raise ValueError("chars must be a positive number")
        new = new[:chars]
    if not isinstance(old, str) or not old or old not in _oracle_text():
        raise ValueError("oracle must be the value the oracle has, as it writes it")
    if not new or new == old or new in _oracle_text():
        raise ValueError(f"not a value the package moved from the oracle's: {new!r}")
    return BumpPin(old, new)


def _move(registry: Registry, spec: Mapping[str, Any]) -> Moved:
    """The Moved a `move` spec names: ValueError unless its `oracle` folder is one the oracle names under its state
    folder (`$BASE/<folder>`, as a whole path) and the package's is another one, which the oracle never names."""
    engine, _, key = str(spec["move"]).partition(":")
    folder = registry.engines[engine].paths[key]
    old = spec.get("oracle")
    if not isinstance(old, str) or not old or not re.search(re.escape(f"$BASE/{old}") + _FOLDER_END, _oracle_text()):
        raise ValueError("oracle must be a folder the oracle names under its state folder, as it writes it")
    if folder == old or f"$BASE/{folder}" in _oracle_text():
        raise ValueError(f"not a folder the package moved from the oracle's: {folder!r}")
    return Moved(f"{{BASE}}/{old}", f"{{BASE}}/{folder}")


def _added(registry: Registry, spec: Mapping[str, Any]) -> AddedBuild:
    """The AddedBuild an `added` spec names: KeyError unless it is a build the declarations have (by its model's id,
    never an alias), ValueError when the oracle's MODELS table has a row for it."""
    model, _, engine = str(spec["added"]).partition(":")
    try:
        build = registry.resolve(model, engine)
    except SparkLlmError as error:
        raise KeyError(str(error)) from None
    if build.model != model:
        raise KeyError(f"{model} is not a model's id")
    if re.search(rf'^\s*"{re.escape(model)}\|{re.escape(engine)}\|', _oracle_text(), re.MULTILINE):
        raise ValueError(f"the oracle has a row for {model} on {engine}: not a build added since")
    number = registry.builds().index(build) + 1
    # list_models' and the menu's printf: `  %-14s %-11s %s` and `  %2d) %-48s %s`
    return AddedBuild(
        frozenset({f"  {model:<14} {engine:<11} {build.title}", f"  {number:>2}) {build.title:<48} {engine}"})
    )


def resolve_pin(spec: Mapping[str, Any]) -> Pin:
    """The pin a differences.toml spec names, with its values read from the declarations: KeyError for a name they do
    not declare, ValueError for one that is not pinned or a spec of the wrong shape."""
    registry = _registry()
    kinds = [key for key in ("build", "setting", "image", "tool", "bump", "move", "added") if key in spec]
    allowed = (
        {*kinds, "oracle", "chars"} if kinds == ["bump"]
        else {*kinds, "oracle"} if kinds == ["move"]
        else set(kinds) if kinds == ["added"]
        else {*kinds, "files", "requirement"}
    )  # fmt: skip
    if len(kinds) != 1 or set(spec) - allowed:
        raise ValueError("a pin spec names one of build, setting, image, tool, bump, move or added (with an "
                         "image's files, a tool's requirement, a bump's oracle value and chars, a move's oracle "
                         "folder)")  # fmt: skip
    if kinds == ["bump"]:
        return _bump(registry, spec)
    if kinds == ["move"]:
        return _move(registry, spec)
    if kinds == ["added"]:
        return _added(registry, spec)
    files = tuple(spec.get("files", ()))
    if files and kinds[0] not in ("image", "setting"):
        raise ValueError("only an image's pin has files")
    images = {f"{pin.key[0]}:{pin.key[1]}": pin for pin in registry.image_pins()}
    match kinds[0]:
        case "build":
            model, _, engine = str(spec["build"]).partition(":")
            try:
                build = registry.resolve(model, engine)
            except SparkLlmError as error:
                raise KeyError(str(error)) from None
            if build.model != model or build.revision is None:
                raise ValueError("not a build pinned to a revision")
            return RevisionPin(build.repo, build.revision)
        case "setting":
            setting = registry.setting(str(spec["setting"]))
            if setting.revision is not None and not files:
                return RevisionPin(setting.default, setting.revision)
            pin = next((pin for pin in images.values() if pin.reference == setting.default), None)
            if pin is None:
                raise ValueError("not a setting the declarations pin (a revision, or an image's digest)")
            return ImagePin(pin.reference, pin.tag, files)
        case "image":
            pin = images[str(spec["image"])]
            return ImagePin(pin.reference, pin.tag, files)
        case _:
            version = registry.tools[str(spec["tool"])]
            requirement = str(spec.get("requirement", spec["tool"]))
            if not version or not requirement.startswith(str(spec["tool"])):
                raise ValueError("not a tool pinned to a version, or a requirement of another package")
            return ToolPin(requirement, version)


type Tree = dict[str, dict[str, object]]


def bumps() -> tuple[BumpPin, ...]:
    """Every bump differences.toml names, the longest oracle value first (one that holds another, a full commit and
    its first characters, is read before it)."""
    found = [resolve_pin(spec) for item in differences() for spec in (item.get("tolerates") or {}).get("pins", [])
             if "bump" in spec]  # fmt: skip
    return tuple(sorted((pin for pin in found if isinstance(pin, BumpPin)), key=lambda pin: -len(pin.old)))


def moves() -> tuple[Moved, ...]:
    """Every folder differences.toml says the package keeps elsewhere than the oracle (R31-11)."""
    found = [resolve_pin(spec) for item in differences() for spec in (item.get("tolerates") or {}).get("pins", [])
             if "move" in spec]  # fmt: skip
    return tuple(pin for pin in found if isinstance(pin, Moved))


def in_oracle_folders(text: str, home: str) -> str:
    """`text` with each folder the package keeps elsewhere read as the oracle's, under the state folder `home` written
    out: how a declared path the package moved compares with the oracle's constant (tests/unit)."""
    for move in moves():
        text = move.under(home).text(text)
    return text


def oracle_form(value: object) -> object:
    """`value` (a text, or a list or mapping of them, as deep as it goes) with every bumped value read as the
    oracle's: how a declaration the package moved compares with the oracle's constant (tests/unit)."""
    return _texts(value, bumps())


def _texts(value: object, bumped: Sequence[BumpPin | Moved]) -> object:
    if isinstance(value, str):
        ordered = sorted(bumped, key=lambda pin: (not isinstance(pin, Moved), -len(pin.new)))
        for pin in ordered:
            value = pin.text(value)
        return value
    if isinstance(value, list):
        return [_texts(item, bumped) for item in value]
    if isinstance(value, dict):
        return {_texts(key, bumped): _texts(item, bumped) for key, item in value.items()}
    return value


def _guarded(value: object, moved: Sequence[Moved]) -> object:
    """`value` (as deep as it goes) with the oracle's own folder of each move, where the package names it, marked
    (Moved.guard)."""
    if isinstance(value, str):
        for move in moved:
            value = move.guard(value)
        return value
    if isinstance(value, list):
        return [_guarded(item, moved) for item in value]
    if isinstance(value, dict):
        return {_guarded(key, moved): _guarded(item, moved) for key, item in value.items()}
    return value


def _unpin(result: Result, pins: Sequence[Pin]) -> tuple[list[dict[str, object]], str, str, Tree]:
    """`result`'s records, output and tree with each pin mapped back to the oracle's form (a bump's in every text of a
    record, and in the tree's paths and links too). A tree change that is no change once mapped (a file the package
    rewrote only to pin it) is dropped. The oracle's own folder of a move, where the package names it, stays apart
    (Moved.guard), and two tree paths read as one fail the case (ParityMismatch): nothing collapses."""
    bumped = [pin for pin in pins if isinstance(pin, BumpPin | Moved)]
    moved = [pin for pin in pins if isinstance(pin, Moved)]
    if moved:
        guarded = _guarded({"records": result.records, "stdout": result.stdout, "stderr": result.stderr,
                            "tree": result.tree}, moved)  # fmt: skip
        assert isinstance(guarded, dict)
        result = dataclasses.replace(result, **guarded)
    records = []
    for record in result.records:
        record = dict(record)
        if record.get("kind") == "exec" and isinstance(record.get("argv"), list):
            argv = [str(word) for word in record["argv"]]  # type: ignore[union-attr]
            for pin in pins:
                argv = pin.argv(argv)
            record["argv"] = argv
        records.append(_texts(record, bumped))  # type: ignore[arg-type]

    dropped = frozenset(row for pin in pins if isinstance(pin, AddedBuild) for row in pin.rows)

    def text(output: str) -> str:
        lines = [line for line in output.split("\n") if line not in dropped]
        for pin in pins:
            lines = [pin.line(line) for line in lines]
        return "\n".join(lines)

    tree: Tree = {}
    read_from: dict[str, str] = {}  # each oracle path in `tree`: the package's path it was read from
    for path, change in result.tree.items():
        content = change.get("content")
        if isinstance(change.get("target"), str):
            change = dict(change, target=_texts(change["target"], bumped))
        if isinstance(content, str):
            mapped = content
            for pin in pins:
                mapped = pin.content(path, mapped)
            if mapped != content:
                change = dict(change, content=mapped)
                size = change.get("size")
                if isinstance(size, int):
                    change["size"] = size + len(mapped.encode()) - len(content.encode())
                same = {key: value for key, value in change.items() if key != "change"}
                if change.get("change") == "changed" and _texts(result.before.get(path), bumped) == same:
                    continue
        key = str(_texts(path, bumped))
        if key in tree:
            raise ParityMismatch(f"two of the package's tree paths read as one oracle path, {key}: {read_from[key]} "
                                 f"and {path} (nothing collapses)")  # fmt: skip
        tree[key], read_from[key] = change, path
    return records, text(result.stdout), text(result.stderr), tree


def _swap_line(text: str, line: str, other: str) -> str:
    """`text` with every line that is exactly `line` replaced by `other` (an `output` tolerance)."""
    return "\n".join(other if each == line else each for each in text.split("\n"))


def _key(record: Mapping[str, object]) -> str:
    return json.dumps(record, sort_keys=True)


def _matches(record: Mapping[str, object], spec: Mapping[str, object]) -> bool:
    for name, wanted in spec.items():
        if name in ("field", "pattern"):
            continue
        if name == "argv0":
            argv = record.get("argv")
            if not isinstance(argv, list) or not argv or str(argv[0]).rsplit("/", 1)[-1] != wanted:
                return False
        elif record.get(name) != wanted:
            return False
    return True


class Scope(Protocol):
    """What a difference's scope is checked against: the actions the case runs (its own action; a menu case's, those
    its choices run) and its mode (cases.Case)."""

    @property
    def actions(self) -> tuple[str, ...]: ...

    @property
    def dry_run(self) -> bool: ...


def applies(tolerates: Mapping[str, Any], case: Scope | None) -> bool:
    """Whether a difference's tolerances apply to `case`: always, unless it names `actions` (one of the actions the case
    runs must be one of them: a menu case runs those its choices pick, each a run of its own) or `dry_run` (the case's
    mode must be it). A scoped difference applies to no run without a case."""
    actions, dry_run = tolerates.get("actions"), tolerates.get("dry_run")
    if actions is None and dry_run is None:
        return True
    if case is None:
        return False
    runs = actions is None or any(action in actions for action in case.actions)
    return runs and (dry_run is None or case.dry_run == dry_run)


def tolerate(
    result: Result, items: Sequence[Mapping[str, Any]], *, case: Scope | None = None
) -> tuple[Result, list[str]]:
    """`result` less what the differences tolerate on its side (those scoped to other actions or another mode than
    `case`'s left out), and the ids of those that tolerated something."""
    records = [dict(record) for record in result.records]
    tree = dict(result.tree)
    stdout, stderr = result.stdout, result.stderr
    applied: list[str] = []
    for item in items:
        tolerates = item.get("tolerates") or {}
        if tolerates.get("side") != result.side or not applies(tolerates, case):
            continue
        before = (_key({"r": records}), _key(tree), stdout, stderr)
        if tolerates.get("pins"):
            pins = [resolve_pin(spec) for spec in tolerates["pins"]]
            current = Result(result.side, records, stdout, stderr, result.status, tree, before=result.before)
            records, stdout, stderr, tree = _unpin(current, pins)
        for spec in tolerates.get("records", []):
            records = [record for record in records if not _matches(record, spec)]
        for spec in tolerates.get("record_fields", []):
            for record in records:
                if _matches(record, spec) and record.get(spec["field"]):
                    record[spec["field"]] = ""
        for spec in tolerates.get("env_names", []):
            pattern = re.compile(spec["pattern"])
            for record in records:
                if _matches(record, spec) and isinstance(record.get("env"), list):
                    record["env"] = [name for name in record["env"] if not pattern.search(name)]
                    values = record.get("env_values")
                    if isinstance(values, dict):
                        record["env_values"] = {k: v for k, v in values.items() if not pattern.search(k)}
        for pattern in tolerates.get("tree", []):
            tree = {path: change for path, change in tree.items() if not fnmatch.fnmatchcase(path, pattern)}
        for spec in tolerates.get("output", []):  # that side's whole line, read as the other side's
            if spec["stream"] == "stdout":
                stdout = _swap_line(stdout, spec["line"], spec["other"])
            else:
                stderr = _swap_line(stderr, spec["line"], spec["other"])
        if (_key({"r": records}), _key(tree), stdout, stderr) != before:
            applied.append(item["id"])
    kept = Result(
        result.side, records, stdout, stderr, result.status, tree, result.errors, result.key, before=result.before
    )
    return kept, applied


@dataclass
class Diff:
    only_bash: list[dict[str, object]] = field(default_factory=list)
    only_package: list[dict[str, object]] = field(default_factory=list)
    order: str = ""
    stdout: list[str] = field(default_factory=list)
    stderr: list[str] = field(default_factory=list)
    status: tuple[int, int] | None = None
    tree: list[str] = field(default_factory=list)
    applied: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (
            self.only_bash or self.only_package or self.order or self.stdout or self.stderr or self.status or self.tree
        )

    def report(self) -> str:
        if self.ok:
            return "the oracle and the package agree" + (
                f" (intentional: {', '.join(self.applied)})" if self.applied else ""
            )
        lines = ["the oracle and the package differ:"]
        if self.status:
            lines.append(f"  exit status: oracle {self.status[0]}, package {self.status[1]}")
        if self.only_bash:
            lines.append("  calls only the oracle made:")
            lines += [f"    {describe(r)}" for r in self.only_bash]
            lines += [f"      {json.dumps(r, sort_keys=True)}" for r in self.only_bash]
        if self.only_package:
            lines.append("  calls only the package made:")
            lines += [f"    {describe(r)}" for r in self.only_package]
            lines += [f"      {json.dumps(r, sort_keys=True)}" for r in self.only_package]
        if self.order:
            lines.append(f"  the same calls in another order: {self.order}")
        for name, delta in (("stdout", self.stdout), ("stderr", self.stderr)):
            if delta:
                lines.append(f"  {name} (--- oracle, +++ package):")
                lines += [f"    {line}" for line in delta]
        if self.tree:
            lines.append("  tree changes (oracle | package):")
            lines += [f"    {line}" for line in self.tree]
        if self.applied:
            lines.append(f"  intentional differences applied: {', '.join(self.applied)}")
        return "\n".join(lines)


def compare(
    bash: Result, package: Result, *, items: Sequence[Mapping[str, Any]] | None = None, case: Scope | None = None
) -> Diff:
    """Compare the oracle's run of `case` with the package's (a difference scoped to some actions or to one mode
    applies only to a case of them: none without a case)."""
    items = differences() if items is None else items
    bash, applied_bash = tolerate(bash, items, case=case)
    package, applied_package = tolerate(package, items, case=case)
    found = Diff(applied=sorted(set(applied_bash + applied_package)))
    left = Counter(_key(r) for r in bash.records)
    right = Counter(_key(r) for r in package.records)
    found.only_bash = [json.loads(k) for k in (left - right).elements()]
    found.only_package = [json.loads(k) for k in (right - left).elements()]
    if not found.only_bash and not found.only_package and bash.records != package.records:
        for index, (a, b) in enumerate(zip(bash.records, package.records, strict=True)):
            if a != b:
                found.order = f"call {index + 1}: oracle {describe(a)} | package {describe(b)}"
                break
    for name in ("stdout", "stderr"):
        a, b = getattr(bash, name), getattr(package, name)
        if a != b:
            setattr(found, name, list(difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=2))[2:])
    if bash.status != package.status:
        found.status = (bash.status, package.status)
    for path in sorted(set(bash.tree) | set(package.tree)):
        a, b = bash.tree.get(path), package.tree.get(path)
        if a != b:
            found.tree.append(f"{path}: {_short(a)} | {_short(b)}")
    return found


def _short(change: Mapping[str, object] | None) -> str:
    if change is None:
        return "(unchanged)"
    text = json.dumps(change, sort_keys=True)
    return text if len(text) <= 300 else text[:300] + "..."


def differences_markdown() -> str:
    """INTENTIONAL_DIFFERENCES.md, generated from differences.toml."""
    lines = [
        "# Intentional differences",
        "",
        "Where the package does not do what the Bash oracle does, on purpose. Generated from `differences.toml`, the",
        "file the parity comparator reads (`compare.py`); `test_harness.py` checks that this page matches it. Each",
        "entry says what the comparator tolerates for it, and on which side.",
        "",
    ]
    for item in differences():
        tolerates = item.get("tolerates") or {}
        lines.append(f"## {item['id']}")
        lines.append("")
        lines.append(" ".join(str(item["reason"]).split()))
        lines.append("")
        parts = []
        for name in ("records", "record_fields", "env_names", "tree", "pins", "output"):
            for spec in tolerates.get(name, []):
                parts.append(f"{name} {json.dumps(spec, sort_keys=True)}")
        if parts:
            lines.append(
                f"Tolerated, on the {tolerates['side']} side{_scope_text(tolerates)}: "
                + "; ".join(f"`{part}`" for part in parts)
                + "."
            )
        else:
            lines.append("Tolerated: nothing (the cases avoid it).")
        lines.append("")
    return "\n".join(lines)


def _scope_text(tolerates: Mapping[str, Any]) -> str:
    """`, only in real `install` and `start` cases`: a difference's scope as INTENTIONAL_DIFFERENCES.md says it."""
    actions, dry_run = tolerates.get("actions"), tolerates.get("dry_run")
    if actions is None and dry_run is None:
        return ""
    words = [] if dry_run is None else ["dry-run" if dry_run else "real"]
    if actions is not None:
        quoted = [f"`{action}`" for action in actions]
        words.append(" and ".join([", ".join(quoted[:-1]), quoted[-1]] if len(quoted) > 1 else quoted))
    return f", only in {' '.join(words)} cases"
