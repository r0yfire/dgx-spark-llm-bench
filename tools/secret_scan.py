#!/usr/bin/env python3
"""Fail when a file that could be committed holds a key, a token or a listed secret value.

usage: secret_scan.py [--literals-file FILE] [PATH ...]

With no paths it scans what git could commit from this repository: tracked files, untracked files that are not
ignored, and the staged copy of each staged file when it differs from the working tree. With paths it scans those
files. It prints the file, the line number and the kind of secret, never the matched value. Binary files (a NUL
byte) are skipped and named on stderr. Exit status: 0 clean, 1 on any finding, 2 on a usage or git error.
"""

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Sequence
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

BINARY_SNIFF_BYTES = 8192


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


def findings(text: str, literals: Sequence[Literal]) -> Iterator[tuple[int, str]]:
    """Yield (line number, kind of secret) for each secret in text."""
    for number, line in enumerate(text.split("\n"), start=1):
        for name, pattern in PATTERNS:
            if pattern.search(line):
                yield number, name
        for literal in literals:
            if literal.value in line:
                yield number, f"literal from --literals-file line {literal.line}"


def git(*args: str, cwd: Path | None = None) -> bytes:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=False)
    if result.returncode != 0:
        message = result.stderr.decode(errors="replace").strip()
        raise ScanError(f"git {' '.join(args)} failed: {message}")
    return result.stdout


def null_separated(output: bytes) -> list[str]:
    return [os.fsdecode(name) for name in output.split(b"\0") if name]


def is_regular_file(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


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
        data = read(path) if is_regular_file(path) else None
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
    """The finding lines for sources, and how many files were scanned (binary files are skipped)."""
    lines: list[str] = []
    scanned: set[str] = set()
    for source in sources:
        if b"\0" in source.data[:BINARY_SNIFF_BYTES]:
            print(f"secret scan: skipped binary file: {source.label}", file=sys.stderr)
            continue
        scanned.add(source.label)
        suffix = " (staged)" if source.staged else ""
        text = source.data.decode("utf-8", errors="replace")
        lines.extend(f"{source.label}:{number}: {name}{suffix}" for number, name in findings(text, literals))
    return lines, len(scanned)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail when a file holds a key, a token or a listed secret value.")
    parser.add_argument("--literals-file", type=Path, help="a file of values to look for, one per line")
    parser.add_argument("paths", nargs="*", help="files to scan (default: what git could commit)")
    args = parser.parse_args(argv)
    try:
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
