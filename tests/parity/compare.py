"""Comparing the two sides' Results: traces equal in order, tree changes equal, output and exit status equal, after
normalization (trace.Tokens) and after the listed intentional differences (differences.toml) are applied.

The report names every record one side has and the other does not ("queries one tool made and the other did not"),
then, when both have the same records in another order, the first place they part.
"""

import difflib
import fnmatch
import json
import re
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from tests.parity.trace import Result, describe

HERE = Path(__file__).resolve().parent
DIFFERENCES = HERE / "differences.toml"


class ParityMismatch(AssertionError):
    """The oracle and the package differ: the case fails, or xfails while its owning task has not landed."""


# The keys differences.toml may use (its header says what each does). A key the comparator does not read would be
# ignored: a misspelt scope (`action` for `actions`) would widen its tolerance to every case, so loading refuses it.
_ITEM_KEYS = frozenset({"id", "reason", "tolerates"})
_TOLERANCE_KEYS = frozenset({"records", "record_fields", "env_names", "tree"})
_TOLERATES_KEYS = _TOLERANCE_KEYS | {"side", "actions", "dry_run"}
_SIDES = ("bash", "package")


def differences() -> list[dict[str, Any]]:
    """differences.toml's entries, checked: ValueError (naming the file, the entry and the key) for a key the
    comparator does not read, a scope of the wrong type (`actions` a list of action names, `dry_run` true or false),
    or a tolerance without its side."""
    items = list(tomllib.loads(DIFFERENCES.read_text())["difference"])
    for item in items:
        _check(item)
    return items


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
    """What a difference's scope is checked against: the case's action and mode (cases.Case)."""

    @property
    def action(self) -> str: ...

    @property
    def dry_run(self) -> bool: ...


def applies(tolerates: Mapping[str, Any], case: Scope | None) -> bool:
    """Whether a difference's tolerances apply to `case`: always, unless it names `actions` (the case's action must be
    one of them) or `dry_run` (the case's mode must be it). A scoped difference applies to no run without a case."""
    actions, dry_run = tolerates.get("actions"), tolerates.get("dry_run")
    if actions is None and dry_run is None:
        return True
    if case is None:
        return False
    return (actions is None or case.action in actions) and (dry_run is None or case.dry_run == dry_run)


def tolerate(
    result: Result, items: Sequence[Mapping[str, Any]], *, case: Scope | None = None
) -> tuple[Result, list[str]]:
    """`result` less what the differences tolerate on its side (those scoped to other actions or another mode than
    `case`'s left out), and the ids of those that tolerated something."""
    records = [dict(record) for record in result.records]
    tree = dict(result.tree)
    applied: list[str] = []
    for item in items:
        tolerates = item.get("tolerates") or {}
        if tolerates.get("side") != result.side or not applies(tolerates, case):
            continue
        before = (_key({"r": records}), _key(tree))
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
        if (_key({"r": records}), _key(tree)) != before:
            applied.append(item["id"])
    kept = Result(result.side, records, result.stdout, result.stderr, result.status, tree, result.errors, result.key)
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
        for name in ("records", "record_fields", "env_names", "tree"):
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
