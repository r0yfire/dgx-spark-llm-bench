"""What the download tests share: the oracle's stand-ins for stat, the machines, and the builds' pinned files."""

import re
import sys
from pathlib import Path

from spark_llm.schema import Build
from tests.unit.machine import HOME, Machine, machine, registry
from tests.unit.oracle_shell import BASE as ORACLE_BASE
from tests.unit.oracle_shell import HOME as ORACLE_HOME
from tests.unit.oracle_shell import oracle_calls

HF = str(HOME / "venv" / "bin" / "hf")
SAY = re.compile(r"\x1b\[1m(.*)\x1b\[0m")
PYTHON3 = Path("/usr/bin/python3")
# GNU `stat -L -c '%s %Y'` and `stat -c %s` for the oracle's functions, on any machine (the Mac's stat is BSD's).
STAT = r"""stat(){ "$PY" -c 'import os, sys; s = os.stat(sys.argv[-1]); print(s.st_size, s.st_mtime_ns // 10**9)' "$@" \
  | { if [ "$2" = %s ] || [ "$3" = %s ]; then cut -d" " -f1; else cat; fi; }; }"""
STAT_ENV = {"PY": sys.executable}
# bash 3.2 (the Mac's) reads an empty array as unbound under `set -u` ("${pats[@]}" for a build without include
# patterns); bash 4.4 and later, the Spark's included, do not. Turned off only around the oracle's `download`.
EMPTY_ARRAYS = "set +u; "
SHA = "a" * 64
# A modification time whose float rounds up to the next second (review of Task 11, F1): `stat -c %Y` prints
# 1700000000 for it, int(st_mtime) gives 1700000001.
ROUNDS_UP_NS = 1_700_000_000_999_999_900


def shown(m: Machine) -> list[tuple[str, str]]:
    return [(line.kind, line.text) for line in m.console.lines]


def oracle_shown(output: str) -> list[tuple[str, str]]:
    """The oracle's output as console lines: a bold line is a `say`, any other an `info`."""
    lines: list[tuple[str, str]] = []
    for line in output.split("\n") if output else []:
        match = SAY.fullmatch(line)
        lines.append(("say", match[1]) if match else ("info", line))
    return lines


def oracle_run(body: str, env: dict[str, str] | None = None, prelude: str = "") -> tuple[int, str]:
    [(status, output)] = oracle_calls([body], env=env, prelude=prelude)
    return status, output


def oracle_machine(*, dry_run: bool = True, env: dict[str, str] | None = None) -> Machine:
    """A machine whose state folder is the one the oracle's functions use here (oracle_shell.BASE)."""
    m = machine(
        {"HOME": ORACLE_HOME, "SPARK_LLM_HOME": ORACLE_BASE, "PATH": "/usr/bin", **(env or {})}, dry_run=dry_run
    )
    m.files.add_file(PYTHON3, mode=0o755)
    return m


def build(model: str, engine: str) -> Build:
    return registry().resolve(model, engine)


def strata_files(model: str) -> list[tuple[str, int, str]]:
    """A DeepSeek set's pinned files, (SHA-256, size, name), from its declaration."""
    files = build(model, "strata").options["files"]
    assert isinstance(files, list)
    return [(sha, int(size), name) for sha, size, name in (line.split(" ", 2) for line in files)]
