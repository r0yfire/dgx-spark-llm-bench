"""The wrappers' cases: spark-llm.sh and aider-polyglot.sh at the repository's root, which read the old flags as the
oracle's parsers do and run the package's command for them (`uv run --frozen --project <repo> spark-llm ...`), ending
by SIGINT when uv ends with 130 (ruling R27-5: uv turns spark-llm's death by SIGINT into that status). Shared by two
tiers: the unit tier runs them with the first bash on PATH (the Mac's /bin/bash 3.2 in the gate), the integration tier
with /bin/bash on the Spark, the oracle's bash 5.2 (tests/integration/test_wrappers_bash.py).

A wrapper runs with PATH holding only a stub `uv` (which records the command line it gets, its folder and one
variable, then ends as the case asks, and runs nothing) and the tools a wrapper or the stub needs (bash, dirname, sed,
sleep), in a temporary folder, with HOME and SPARK_LLM_HOME there too: no case runs the package's commands, or the
oracle's. The oracle's side is its own parser: spark-llm.sh's argument loop and --engine check (run after its
definitions, as tests/unit/oracle_shell.py runs them, then its state printed instead of the dispatch), and
aider-polyglot.sh as a whole for an argument it answers with its usage (it reads nothing and runs nothing before its
`case`)."""

import contextlib
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from tests.unit.oracle_shell import ARGS_MARKER, ORACLE, RECORD, oracle_lines, run_oracle

REPO = Path(__file__).resolve().parents[2]
SPARK = REPO / "spark-llm.sh"
AIDER = REPO / "aider-polyglot.sh"
UV_LINE = 'uv run --frozen --project "$SCRIPT_DIR" spark-llm'
UV_PREFIX = ["run", "--frozen", "--project", str(REPO), "spark-llm"]
NO_UV = "spark-llm needs uv: https://docs.astral.sh/uv/getting-started/installation/\n"
TOOLS = ("bash", "dirname", "sed", "sleep")  # what a wrapper and the stub run; `#!/usr/bin/env bash` finds bash
AIDER_ACTIONS = ("--setup", "--run", "--toolchains", "--stats")
CLEANUP_S = 1  # how long the stub takes to clean up after a Ctrl-C

STUB_UV = f"""#!/bin/bash
# The stub uv: records its arguments (each ended by a NUL), its folder and PORT, then ends as WRAPPER_UV_STATUS says:
# a number, that status; `sigint`, by SIGINT, sent to itself; `wait:<status>`, it says it is ready (WRAPPER_UV_READY)
# and waits for a Ctrl-C, after which it takes {CLEANUP_S} s to clean up, says it did (WRAPPER_UV_CLEANED) and exits
# <status>; `wait:die`, it waits with SIGINT's default action, so the Ctrl-C ends it.
printf '%s\\0' "$@" > "$WRAPPER_UV_ARGV"
pwd > "$WRAPPER_UV_CWD"
printf '%s' "${{PORT-unset}}" > "$WRAPPER_UV_PORT"
case "${{WRAPPER_UV_STATUS:-0}}" in
  sigint) trap - INT; kill -INT $$; exit 99 ;;
  wait:die) : > "$WRAPPER_UV_READY"; while :; do sleep 0.1; done ;;
  wait:*)
    trap 'sleep {CLEANUP_S}; : > "$WRAPPER_UV_CLEANED"; exit "${{WRAPPER_UV_STATUS#wait:}}"' INT
    : > "$WRAPPER_UV_READY"; while :; do sleep 0.1; done ;;
  *) exit "${{WRAPPER_UV_STATUS:-0}}" ;;
esac
"""
RECORDS = ("argv", "cwd", "port", "ready", "cleaned")


@dataclass(frozen=True)
class Ran:
    """A wrapper's run: its status (as subprocess gives it: -2 for a death by SIGINT) and output, and what the stub uv
    got (None when uv was not run)."""

    status: int
    stdout: str
    stderr: str
    uv: list[str] | None
    cwd: str | None = None
    port: str | None = None


def _default_sigint() -> None:
    """In the wrapper's process, before it runs: SIGINT's default action, whatever this process does with it (a
    signal ignored when bash starts cannot be trapped or reset there, and its children would ignore it too)."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def prepare(
    wrapper: Path, argv: Sequence[str], work: Path, *, bash: str | None, uv: bool, env: Mapping[str, str] | None
) -> tuple[list[str], dict[str, str], dict[str, Path]]:
    """The command line, environment and stub records of a run of `wrapper` in `work` (see run_wrapper). Refuses a
    root script that is not the wrapper (before this task it was the Bash tool, which would run for real)."""
    assert UV_LINE in wrapper.read_text(), f"{wrapper} is not the wrapper (no `{UV_LINE}`): not run"
    work.mkdir(parents=True, exist_ok=True)
    tools = work / "tools"
    if not tools.exists():
        tools.mkdir()
        for name in TOOLS:
            found = shutil.which(name)
            assert found is not None, f"no {name} on PATH"
            (tools / name).symlink_to(found)
    path = [str(tools)]
    if uv:
        stubs = work / "stubs"
        stubs.mkdir(exist_ok=True)
        (stubs / "uv").write_text(STUB_UV)
        (stubs / "uv").chmod(0o755)
        path.insert(0, str(stubs))
    else:
        assert shutil.which("uv", path=os.pathsep.join(path)) is None
    records = {name: work / f"uv-{name}" for name in RECORDS}
    for record in records.values():
        record.unlink(missing_ok=True)
    home = work / "home"
    full_env = {
        "PATH": os.pathsep.join(path),
        "HOME": str(home),
        "SPARK_LLM_HOME": str(home / "spark-llm"),
        "LC_ALL": "C",
        **{f"WRAPPER_UV_{name.upper()}": str(record) for name, record in records.items()},
        **(env or {}),
    }
    command = [str(wrapper), *argv] if bash is None else [bash, str(wrapper), *argv]
    return command, full_env, records


def run_wrapper(
    wrapper: Path,
    argv: Sequence[str],
    work: Path,
    *,
    bash: str | None,
    uv: bool = True,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> Ran:
    """Run `wrapper` with `argv` in `work`: by `bash`, or as a program (its `#!/usr/bin/env bash`) when None. With
    `uv`, PATH holds the stub uv first, else no uv at all."""
    command, full_env, records = prepare(wrapper, argv, work, bash=bash, uv=uv, env=env)
    done = subprocess.run(command, env=full_env, cwd=cwd or work, stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=60, preexec_fn=_default_sigint)  # fmt: skip
    called = records["argv"].exists()
    return Ran(
        done.returncode,
        done.stdout,
        done.stderr,
        records["argv"].read_text().split("\0")[:-1] if called else None,
        records["cwd"].read_text().rstrip("\n") if called else None,
        records["port"].read_text() if called else None,
    )


@dataclass(frozen=True)
class Interrupted:
    """A wrapper's run interrupted by Ctrl-C: its status, and whether the stub had finished its cleanup when the
    wrapper ended."""

    status: int
    cleaned: bool


def interrupt_wrapper(wrapper: Path, argv: Sequence[str], work: Path, *, bash: str, stub: str) -> Interrupted:
    """Run `wrapper` in a process group of its own, with the stub uv in the mode `stub` (`wait:<status>` or
    `wait:die`), and once the stub waits, send SIGINT to that whole group, as the terminal's Ctrl-C reaches every
    process of its foreground group. Every process left of that group (only this run's) is killed afterwards."""
    command, full_env, records = prepare(wrapper, argv, work, bash=bash, uv=True, env={"WRAPPER_UV_STATUS": stub})
    process = subprocess.Popen(command, env=full_env, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, process_group=0, preexec_fn=_default_sigint)  # fmt: skip
    try:
        deadline = time.monotonic() + 30
        while not records["ready"].exists():
            assert process.poll() is None, f"the wrapper ended before uv was ready: {process.returncode}"
            assert time.monotonic() < deadline, "the stub uv never got ready"
            time.sleep(0.02)
        os.killpg(process.pid, signal.SIGINT)
        status = process.wait(timeout=30)
        return Interrupted(status, records["cleaned"].exists())
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)  # the group made for this run: the stub, if it outlived the wrapper
        process.wait()


# ---------------------------------------------------------------- the oracles' headers and parsers


def header(script: Path) -> list[str]:
    """The script's header: its lines from the second to the one before `set -euo pipefail`."""
    lines = script.read_text().splitlines()
    return lines[1 : lines.index("set -euo pipefail")]


def flags_block() -> list[str]:
    """spark-llm.sh's documented flags: its header from `# Interactive menu by default.` on."""
    lines = header(ORACLE / "spark-llm.sh")
    return lines[next(i for i, line in enumerate(lines) if line.startswith("# Interactive menu by default.")) :]


SPEEDTEST_POINTER = ", see speedtest.py"  # the oracle's pointer at the file beside it, which the root no longer has
SPEED_HELP_POINTER = ", see `spark-llm speed --help`"


def help_block() -> list[str]:
    """The flags block as the wrapper's help prints it: the oracle's, its speedtest.py pointer turned to the speed
    command's help (differences.toml, wrapper-help)."""
    block = flags_block()
    assert sum(SPEEDTEST_POINTER in line for line in block) == 1
    return [line.replace(SPEEDTEST_POINTER, SPEED_HELP_POINTER) for line in block]


def header_flags() -> set[str]:
    """Every flag the two oracles' headers document (spark-llm.sh's flags block; aider-polyglot.sh's usage lines)."""
    aider = [line for line in header(ORACLE / "aider-polyglot.sh") if line.startswith("#   aider-polyglot.sh --")]
    return set(re.findall(r"(?<![\w-])--?[a-z][a-z-]*", "\n".join([*flags_block(), *aider])))


def oracle_parser() -> str:
    """spark-llm.sh's argument parser: from its `args` marker to its --engine check, before the dispatch."""
    lines = oracle_lines()
    start = lines.index(ARGS_MARKER)
    end = next(i for i in range(start, len(lines)) if lines[i].startswith('case "$ACTION" in --install|--start)'))
    return "\n".join(lines[start : end + 1])


@dataclass(frozen=True)
class Parsed:
    """The oracle's parser on an argv: its status and output, and its state when it got through (None when it died
    or printed its help)."""

    status: int
    stdout: str
    stderr: str
    state: dict[str, str] | None


STATE = ("ACTION", "ARG1", "ENGINE", "YES", "DRY")


def oracle_parse(argv: Sequence[str], *, bash: str) -> Parsed:
    """Run spark-llm.sh's parser on `argv` (as its positional parameters), after its definitions."""
    printed = " ".join(f'"${name}"' for name in STATE)
    body = f"set -- {' '.join(shlex.quote(word) for word in argv)}\n{oracle_parser()}\nprintf '%s{RECORD}' {printed}"
    done = run_oracle(body, bash=bash)
    if done.returncode == 0 and done.stdout.endswith(RECORD) and done.stdout.count(RECORD) == len(STATE):
        return Parsed(0, "", done.stderr, dict(zip(STATE, done.stdout.split(RECORD)[:-1], strict=True)))
    return Parsed(done.returncode, done.stdout, done.stderr, None)


def oracle_dies() -> list[str]:
    """The messages the oracle's parser dies with, as written (`die "..."`)."""
    return re.findall(r'die "([^"]*)"', oracle_parser())


def oracle_aider_usage(argv: Sequence[str], work: Path, *, bash: str) -> subprocess.CompletedProcess[str]:
    """aider-polyglot.sh itself on an argv it answers with its usage (exit 1): its first word is none of its actions."""
    assert (argv[0] if argv else "") not in AIDER_ACTIONS, "only a usage case runs the oracle"
    tools = work / "oracle-tools"  # the tools a wrapper's run gets, and nothing else
    tools.mkdir(parents=True, exist_ok=True)
    for name in TOOLS:
        if not (tools / name).exists():
            (tools / name).symlink_to(shutil.which(name) or name)
    env = {"PATH": str(tools), "HOME": str(work / "home"), "SPARK_LLM_HOME": str(work / "home" / "spark-llm"),
           "LC_ALL": "C"}  # fmt: skip
    return subprocess.run([bash, str(ORACLE / "aider-polyglot.sh"), *argv], env=env, cwd=work,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)  # fmt: skip


# ---------------------------------------------------------------- the tables

HELP = None  # a row whose run prints the wrapper's help and runs nothing

# spark-llm.sh: the old command line, and the package's command line the wrapper runs for it (after `spark-llm`).
# Every flag of the oracle's header, in order and reordered, with -y, an optional value given or not (taken only when
# the next word does not start with --), and the parser's own quirks: the last action wins and keeps the last value
# taken, a word starting with one `-` is a value (after `--` for argparse), an empty --engine is none.
SPARK_ROWS: list[tuple[list[str], list[str] | None]] = [
    ([], []),
    (["--list"], ["list"]),
    (["--install", "qwen27b-abl"], ["install", "qwen27b-abl"]),
    (["--install", "flashnext-abl", "--engine", "velogb10"], ["install", "flashnext-abl", "--engine", "velogb10"]),
    (["--engine", "velogb10", "--install", "flashnext-abl"], ["install", "flashnext-abl", "--engine", "velogb10"]),
    (["--start", "qwen27b-abl"], ["start", "qwen27b-abl"]),
    (["--start", "qwen27b-abl", "--engine", "vllm"], ["start", "qwen27b-abl", "--engine", "vllm"]),
    (["-y", "--engine", "vllm", "--dry-run", "--start", "qwen27b-abl"],
     ["--yes", "--dry-run", "start", "qwen27b-abl", "--engine", "vllm"]),
    (["--start", "--engine", "vllm"], ["start", "", "--engine", "vllm"]),
    (["--start", "-m", "--engine", "-e"], ["start", "--engine=-e", "--", "-m"]),
    (["--install", "flashnext", "--engine", ""], ["install", "flashnext"]),
    (["--stop"], ["stop"]),
    (["--yes", "--stop"], ["--yes", "stop"]),
    (["--status"], ["status"]),
    (["--speed"], ["speed"]),
    (["--speed", "4k"], ["speed", "4k"]),
    (["--speed", "--dry-run"], ["--dry-run", "speed"]),
    (["--speed", "short,agentic", "-y"], ["--yes", "speed", "short,agentic"]),
    (["--parity"], ["parity"]),
    (["--cybench-setup"], ["cybench", "setup"]),
    (["--dry-run", "--cybench-setup", "--yes"], ["--yes", "--dry-run", "cybench", "setup"]),
    (["--cybench-run"], ["cybench", "run", "10"]),
    (["--cybench-run", "3"], ["cybench", "run", "3"]),
    (["--cybench-run", "--dry-run"], ["--dry-run", "cybench", "run", "10"]),
    (["--cybench-run", "-1"], ["cybench", "run", "--", "-1"]),
    (["--cybench-summary", "/srv/results/m-e-20261204-000000"],
     ["cybench", "summary", "/srv/results/m-e-20261204-000000"]),
    (["--cybench-summary", "results/a b"], ["cybench", "summary", "results/a b"]),
    (["--cybench-summary"], ["cybench", "summary", ""]),
    (["--cleanup"], ["cleanup"]),
    (["--cleanup", "weights"], ["cleanup", "weights"]),
    (["--yes", "--cleanup", "all"], ["--yes", "cleanup", "all"]),
    (["--cleanup", "-y"], ["cleanup", "--", "-y"]),
    (["--yes"], ["--yes"]),
    (["-y", "--dry-run"], ["--yes", "--dry-run"]),
    (["--dry-run", "-y", "--dry-run"], ["--yes", "--dry-run"]),
    (["--install", "a", "--start", "b"], ["start", "b"]),
    (["--start", "a", "--speed"], ["speed", "a"]),
    (["--install", "a", "--engine", "vllm", "--stop", "--start"], ["start", "a", "--engine", "vllm"]),
    (["--engine", "", "--list"], ["list"]),
    (["--start", "-h"], ["start", "--", "-h"]),
    (["-h"], HELP),
    (["--help"], HELP),
    (["--start", "qwen27b", "-h"], HELP),
    (["-h", "--bogus"], HELP),
]  # fmt: skip

# aider-polyglot.sh: its four actions, by their first word only (a word after the one value is never read).
AIDER_ROWS: list[tuple[list[str], list[str]]] = [
    (["--setup"], ["aider", "setup"]),
    (["--setup", "extra", "words"], ["aider", "setup"]),
    (["--run"], ["aider", "run"]),
    (["--run", "20"], ["aider", "run", "20"]),
    (["--run", ""], ["aider", "run"]),
    (["--run", "-5", "x"], ["aider", "run", "--", "-5"]),
    (["--run", "--stats"], ["aider", "run", "--", "--stats"]),
    (["--toolchains"], ["aider", "toolchains"]),
    (["--stats"], ["aider", "stats"]),
    (["--stats", "/srv/results/aider-m-e-20261204-000000"],
     ["aider", "stats", "/srv/results/aider-m-e-20261204-000000"]),
    (["--stats", "results/a b"], ["aider", "stats", "results/a b"]),
]  # fmt: skip

# spark-llm.sh's parser on what it refuses (each of its three messages), next to what it takes or answers with its
# help: the wrapper must refuse exactly the same argv, with the same message and status.
SPARK_ARGVS: list[list[str]] = [
    ["--bogus"], ["foo"], ["-x"], ["-yh"], ["-Y"], ["--YES"], [""], ["a b"], ["--dry-run=1"], ["--engine=vllm"],
    ["--yes", "--bogus"], ["--speed", "--bogus"], ["--cleanup", "all", "extra"], ["--start", "m", "x"],
    ["--bogus", "-h"], ["--engine", "--start", "m"], ["--no-wait"], ["list"],
    ["--engine"], ["--start", "m", "--engine"], ["-y", "--engine"],
    ["--engine", "vllm"], ["--list", "--engine", "vllm"], ["--engine", "vllm", "--status"],
    ["--start", "m", "--engine", "vllm", "--stop"], ["--cybench-run", "--engine", "x"], ["--engine", "-h"],
    ["--engine", "vllm", "--yes"],
    ["--start"], ["--install", "--engine", "e"], ["--engine", ""], ["--start", "-h"], ["--cleanup", ""],
    ["-h"], ["--help"], ["-h", "--bogus"], ["--start", "m", "--help"],
]  # fmt: skip

# aider-polyglot.sh's argv that its parser answers with its usage and status 1.
AIDER_USAGE: list[list[str]] = [[], ["--bogus"], ["-h"], ["--help"], [""], ["--yes", "--run"], ["--dry-run"], ["setup"],
                                ["--SETUP"], ["--run=5"], ["run", "5"]]  # fmt: skip


# ---------------------------------------------------------------- the checks (each tier runs them with its bash)


def check_spark_row(argv: list[str], expected: list[str] | None, work: Path, bash: str | None) -> None:
    """spark-llm.sh on `argv` runs `uv run --frozen --project <repo> spark-llm <expected>` and prints nothing itself;
    or, for a help row, prints its help (the oracle's documented flags among it), status 0, and runs nothing."""
    ran = run_wrapper(SPARK, argv, work, bash=bash)
    if expected is HELP:
        assert (ran.status, ran.stderr, ran.uv) == (0, "", None)
        lines = ran.stdout.splitlines()
        block = help_block()
        assert any(lines[i : i + len(block)] == block for i in range(len(lines))), ran.stdout
        assert ran.stdout == "".join(f"{line}\n" for line in header(SPARK))
        return
    assert (ran.status, ran.stdout, ran.stderr) == (0, "", "")
    assert ran.uv == [*UV_PREFIX, *expected]


def check_aider_row(argv: list[str], expected: list[str], work: Path, bash: str | None) -> None:
    ran = run_wrapper(AIDER, argv, work, bash=bash)
    assert (ran.status, ran.stdout, ran.stderr) == (0, "", "")
    assert ran.uv == [*UV_PREFIX, *expected]


def check_spark_argv(argv: list[str], work: Path, bash: str) -> Parsed:
    """The wrapper refuses `argv` exactly when the oracle's parser does, with its message on stderr and its status;
    prints its help when the oracle prints its own (status 0, nothing run); else runs uv."""
    oracle = oracle_parse(argv, bash=bash)
    ran = run_wrapper(SPARK, argv, work, bash=bash)
    if oracle.state is not None:  # taken: the wrapper runs the package
        assert (ran.status, ran.stdout, ran.stderr) == (0, "", "")
        assert ran.uv is not None and ran.uv[: len(UV_PREFIX)] == UV_PREFIX
    elif oracle.status == 0:  # -h: its own help
        assert oracle.stdout == "".join(f"{line}\n" for line in header(ORACLE / "spark-llm.sh"))
        assert (ran.status, ran.stderr, ran.uv) == (0, "", None)
        assert ran.stdout == "".join(f"{line}\n" for line in header(SPARK))
    else:  # refused
        assert (oracle.status, oracle.stdout) == (1, "") and oracle.stderr.startswith("error: ")
        assert (ran.status, ran.stdout, ran.stderr, ran.uv) == (oracle.status, oracle.stdout, oracle.stderr, None)
    return oracle


def check_aider_usage(argv: list[str], work: Path, bash: str) -> None:
    """aider-polyglot.sh answers `argv` with the oracle's usage, byte for byte, and status 1, running nothing."""
    oracle = oracle_aider_usage(argv, work, bash=bash)
    ran = run_wrapper(AIDER, argv, work, bash=bash)
    assert (oracle.returncode, oracle.stderr) == (1, "") and oracle.stdout.startswith("aider-polyglot.sh - ")
    assert (ran.status, ran.stdout, ran.stderr, ran.uv) == (1, oracle.stdout, "", None)


def check_without_uv(work: Path, bash: str | None) -> None:
    """Without uv on PATH, each wrapper says how to install it and exits 1 where it would run uv; what it answers
    itself (the oracles' errors, help and usage) needs no uv."""
    for wrapper, argv in ((SPARK, []), (SPARK, ["--start", "qwen27b-abl"]), (AIDER, ["--run", "5"])):
        ran = run_wrapper(wrapper, argv, work, bash=bash, uv=False)
        assert (ran.status, ran.stdout, ran.stderr, ran.uv) == (1, "", NO_UV, None)
    refused = run_wrapper(SPARK, ["--bogus"], work, bash=bash, uv=False)
    assert (refused.status, refused.stderr) == (1, "error: unknown option --bogus\n")
    assert run_wrapper(SPARK, ["-h"], work, bash=bash, uv=False).status == 0
    usage = run_wrapper(AIDER, [], work, bash=bash, uv=False)
    assert (usage.status, usage.stderr) == (1, "") and usage.stdout.startswith("aider-polyglot.sh - ")


# ---------------------------------------------------------------- Ctrl-C (ruling R27-5)

WRAPPED = [(SPARK, ["--status"]), (AIDER, ["--stats"])]
# How the stub uv ends, and the status the wrapper's caller sees: uv ends with 130 when spark-llm dies of SIGINT (it
# never cedes its process to its child), and the wrapper then ends by SIGINT, as the Bash tool did; any other status
# goes through as it is.
UV_ENDS = [("sigint", -signal.SIGINT), ("130", -signal.SIGINT), ("3", 3), ("0", 0), ("1", 1)]
# A Ctrl-C while uv runs (SIGINT to the whole process group): the wrapper waits until uv has cleaned up and ended, then
# ends by SIGINT for 130 and with any other status as it is; a uv that dies of the SIGINT takes the wrapper with it.
CTRL_C = [("wait:130", -signal.SIGINT), ("wait:3", 3), ("wait:0", 0), ("wait:die", -signal.SIGINT)]


def check_uv_end(wrapper: Path, argv: list[str], stub: str, expected: int, work: Path, bash: str | None) -> None:
    ran = run_wrapper(wrapper, argv, work, bash=bash, env={"WRAPPER_UV_STATUS": stub})
    assert (ran.status, ran.stdout, ran.stderr) == (expected, "", ""), ran
    assert ran.uv is not None and ran.uv[: len(UV_PREFIX)] == UV_PREFIX


def check_ctrl_c(wrapper: Path, argv: list[str], stub: str, expected: int, work: Path, bash: str) -> None:
    found = interrupt_wrapper(wrapper, argv, work, bash=bash, stub=stub)
    assert found.status == expected, found
    if stub != "wait:die":  # the stub's cleanup was over when the wrapper ended: it never ended early
        assert found.cleaned, found
