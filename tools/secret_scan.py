#!/usr/bin/env python3
"""Fail when a file that could be committed holds a key, a token or a listed secret value.

usage: secret_scan.py [--literals-file FILE] [PATH ...]

With no paths it scans what git could commit from this repository: tracked files, untracked files that are not
ignored, and the staged copy of each staged file when it differs from the working tree. With paths it scans those
files. Every file is searched whatever its bytes (see `views`); a symbolic link is searched as its target path,
which is what git stores. It prints the file, the line number and the kind of secret, never the matched value.
A literals file inside a git repository must be ignored there: one git could commit would carry every value it lists.
Exit status: 0 clean, 1 on any finding, 2 on a usage or git error (a literals file git could commit included).
"""

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Hugging Face token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("spark-llm API key", re.compile(r"sk-local-[0-9a-f]{32}")),
    ("GitHub token", re.compile(r"gh[pousr]_[A-Za-z0-9]{36}")),
    ("GitHub fine-grained token", re.compile(r"github_pat_[A-Za-z0-9_]{22,}")),
    # The dashes are written -{5} so that this line does not match itself.
    ("private key", re.compile(r"-{5}BEGIN .*PRIVATE KEY-{5}")),
)


class ScanError(Exception):
    """A usage or git problem; exit status 2."""


@dataclass(frozen=True)
class Literal:
    line: int  # its line in the --literals-file, so a finding can name it without printing it
    value: str


@dataclass(frozen=True)
class Source:
    label: str
    data: bytes
    staged: bool = False


def load_literals(path: Path) -> list[Literal]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ScanError(f"cannot read the literals file {path}: {exc.strerror}") from None
    literals = []
    for number, line in enumerate(text.split("\n"), start=1):
        value = line.strip()
        if value:
            literals.append(Literal(number, value))
    return literals


@dataclass(frozen=True)
class View:
    """One reading of a file's bytes as text."""

    suffix: str  # added to the kind of secret in a finding
    text: str
    one_char_per_byte: bool  # then a literal is looked for as its UTF-8 bytes


NUL_REMOVED = " (NUL removed)"


def views(data: bytes) -> tuple[View, ...]:
    """Every file is read four ways, so no byte goes unsearched: one character per byte (ASCII and UTF-8 text,
    NUL-separated fields such as a /proc/<pid>/cmdline, any binary), UTF-16 at both byte alignments (little and big
    endian), and one character per byte with every NUL byte removed (UTF-32 and any other encoding that pads ASCII
    with NUL bytes). The patterns are ASCII, so a UTF-16 reading of a file without NUL bytes cannot match them. A
    newline byte is kept in every reading, so a line number means the same line in each."""
    return (
        View("", data.decode("latin-1"), one_char_per_byte=True),
        View(" (UTF-16)", data.decode("utf-16-le", errors="replace"), one_char_per_byte=False),
        View(" (UTF-16)", data[1:].decode("utf-16-le", errors="replace"), one_char_per_byte=False),
        View(NUL_REMOVED, data.replace(b"\0", b"").decode("latin-1"), one_char_per_byte=True),
    )


def findings(data: bytes, literals: Sequence[Literal]) -> list[tuple[int, str]]:
    """(line number, kind of secret) for each secret in data, each once: the NUL-removed reading reports only what
    no other reading found on that line (removing the NUL bytes of NUL-separated fields or of UTF-16 text leaves the
    same secret, already reported)."""
    found: dict[tuple[int, str], None] = {}
    seen: set[tuple[int, str]] = set()  # (line, kind without the reading's suffix)
    for view in views(data):
        needles = [
            (literal, literal.value.encode("utf-8").decode("latin-1") if view.one_char_per_byte else literal.value)
            for literal in literals
        ]
        for number, line in enumerate(view.text.split("\n"), start=1):
            kinds = [name for name, pattern in PATTERNS if pattern.search(line)]
            kinds += [f"literal from --literals-file line {lit.line}" for lit, needle in needles if needle in line]
            for kind in kinds:
                if view.suffix == NUL_REMOVED and (number, kind) in seen:
                    continue
                seen.add((number, kind))
                found[number, kind + view.suffix] = None
    return list(found)


def git(*args: str, cwd: Path | None = None) -> bytes:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=False)
    if result.returncode != 0:
        message = result.stderr.decode(errors="replace").strip()
        raise ScanError(f"git {' '.join(args)} failed: {message}")
    return result.stdout


def refuse_committable(literals_file: Path) -> None:
    """A ScanError when the literals file sits inside a git repository and is not ignored there: git could commit it,
    and with it every value it lists (and the gate's copy to the Spark would carry it). Outside any repository, or
    without git, it is never committed."""
    path = literals_file.resolve()
    try:
        top_text = subprocess.run(
            ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"], capture_output=True, check=False
        )
    except OSError:
        return
    if top_text.returncode != 0:
        return
    top = Path(top_text.stdout.decode().strip()).resolve()
    relative = path.relative_to(top) if path.is_relative_to(top) else None
    if relative is None:
        return
    ignored = subprocess.run(["git", "-C", str(top), "check-ignore", "-q", "--", str(relative)], check=False)
    if ignored.returncode == 1:
        raise ScanError(
            f"the literals file {relative} is inside the repository and not ignored: move it out of {top} or "
            "ignore it, so it is never committed"
        )
    if ignored.returncode != 0:
        raise ScanError(f"git check-ignore failed for the literals file {relative}")


def null_separated(output: bytes) -> list[str]:
    return [os.fsdecode(name) for name in output.split(b"\0") if name]


def read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ScanError(f"cannot read {path}: {exc.strerror}") from None


def repository_sources(skip: Path | None) -> list[Source]:
    """The files git could commit from the repository around the current directory."""
    try:
        top = Path(git("rev-parse", "--show-toplevel").decode().strip())
    except ScanError:
        raise ScanError("not inside a git repository; pass the paths to scan") from None
    names = set(null_separated(git("ls-files", "-z", "--cached", "--others", "--exclude-standard", cwd=top)))
    staged = set(null_separated(git("diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR", cwd=top)))
    sources: list[Source] = []
    for name in sorted(names | staged):
        path = top / name
        if skip is not None and path.resolve() == skip:
            continue
        data = None
        if path.is_symlink():
            data = os.fsencode(os.readlink(path))
        elif path.is_file():
            data = read(path)
        elif path.exists():
            print(f"secret scan: not a file, not scanned: {name}", file=sys.stderr)
        if data is not None:
            sources.append(Source(name, data))
        if name in staged:
            blob = subprocess.run(["git", "cat-file", "blob", f":{name}"], cwd=top, capture_output=True, check=False)
            if blob.returncode == 0 and blob.stdout != data:
                sources.append(Source(name, blob.stdout, staged=True))
    return sources


def path_sources(paths: Sequence[str], skip: Path | None) -> list[Source]:
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise ScanError(f"not a file: {', '.join(missing)}")
    return [Source(path, read(Path(path))) for path in paths if Path(path).resolve() != skip]


def plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def scan(sources: Sequence[Source], literals: Sequence[Literal]) -> tuple[list[str], int]:
    """The finding lines for sources, and how many files were scanned."""
    lines: list[str] = []
    for source in sources:
        suffix = " (staged)" if source.staged else ""
        lines.extend(f"{source.label}:{number}: {name}{suffix}" for number, name in findings(source.data, literals))
    return lines, len({source.label for source in sources})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail when a file holds a key, a token or a listed secret value.")
    parser.add_argument("--literals-file", type=Path, help="a file of values to look for, one per line")
    parser.add_argument("paths", nargs="*", help="files to scan (default: what git could commit)")
    args = parser.parse_args(argv)
    try:
        if args.literals_file:
            refuse_committable(args.literals_file)
        literals = load_literals(args.literals_file) if args.literals_file else []
        skip = args.literals_file.resolve() if args.literals_file else None
        sources = path_sources(args.paths, skip) if args.paths else repository_sources(skip)
    except ScanError as exc:
        print(f"secret scan: {exc}", file=sys.stderr)
        return 2
    lines, files = scan(sources, literals)
    scanned = plural(files, "file") + " scanned"
    for line in lines:
        print(line)
    if lines:
        print(f"secret scan: {plural(len(lines), 'finding')} ({scanned})")
        return 1
    print(f"secret scan: clean ({scanned})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
