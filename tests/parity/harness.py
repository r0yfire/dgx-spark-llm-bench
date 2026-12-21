"""Preparing a side's case folder and running the Bash oracle in it (bash_runner.sh). package_runner.py runs the
package in the same kind of folder; compare.py compares the two Results.

Safety: each side gets its own temporary case folder; the oracle's PATH holds only the stubs and the allowed tools
(the writing ones behind a guard that refuses any path but the state folder, HOME, the working folder and TMPDIR,
as written and physically against their physical paths fixed when the guard is written, so the harness's own files
are read-only whatever links a tool makes); HOME, SPARK_LLM_HOME and TMPDIR are inside the case folder; what the
harness made is recorded (<side>/made), and the package side runs nothing else; the dummy processes are the
harness's own and are killed by PID, start time and command line.
"""

import contextlib
import functools
import json
import os
import secrets
import shlex
import subprocess
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from tests.parity import bumps, materialize, trace, world
from tests.parity import scenario as scenarios
from tests.parity.stubs import helpers
from tests.parity.trace import HarnessError, Result

if TYPE_CHECKING:
    from tests.parity.cases import Case

__all__ = ["HarnessError", "Prepared", "case_env", "prepare", "run_bash"]

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "bash_runner.sh"
GUARD = HERE / "stubs" / "guard.sh"
BASH = "/bin/bash"
TIMEOUT = 120

# The allowed real tools: deterministic text and file-system programs the oracle runs on the case's own tree.
# The writing ones run behind stubs/guard.sh. Everything else the oracle calls is a stub (world.stub_names).
TOOLS = (
    "basename",
    "cat",
    "comm",
    "cut",
    "dirname",
    "du",
    "grep",
    "head",
    "id",
    "ls",
    "paste",
    "readlink",
    "stat",
    "tail",
    "tr",
    "wc",
    "true",
    "false",
)
# Behind stubs/guard.sh: the tools that write (to paths inside the case folder only), and those that could write or
# run a program through an option (find, sort, sed, awk: only their reading forms). uniq and realpath are not allowed
# (neither tool uses them; uniq writes its second operand).
GUARDED = ("chmod", "cp", "ln", "mkdir", "mktemp", "mv", "rm", "tee", "touch", "find", "sort", "sed", "awk")
REAL_BIN = ("python3", "sha256sum", "env", "timeout", "readlink")


@dataclass(frozen=True)
class Prepared:
    side: materialize.Side
    before: Mapping[str, materialize.Item]
    env: dict[str, str]


def case_env(case: Case, side: materialize.Side) -> dict[str, str]:
    """The environment both tools run with: nothing of the test process's own."""
    env = {
        "PATH": f"{side.stubs}:{side.tools}",
        "HOME": str(side.user),
        "SPARK_LLM_HOME": str(side.base),
        "LANG": case.locale,
        "TMPDIR": str(side.tmp),
        "USER": "parity",
        "LOGNAME": "parity",
        "SHELL": "/bin/bash",
    }
    return env | {name: side.resolve(value) for name, value in case.env.items()}


def _stub_conf(side: materialize.Side, side_name: str, case: Case) -> str:
    tokens = trace.Tokens.of(side)
    names = " ".join(shlex.quote(name) for _, name in tokens.plain)
    values = " ".join(shlex.quote(value) for value, _ in tokens.plain)
    bind = side.resolve(case.env.get("BIND", "0.0.0.0")) or "0.0.0.0"
    real = " ".join(f"[{name}]={shlex.quote(world.system_tool(name))}" for name in REAL_BIN)
    lines = [
        f"P_SIDE_NAME={side_name}",
        f"P_BASE={shlex.quote(str(side.base))}",
        f"P_OUT={shlex.quote(str(side.out))}",
        f"P_ERRF={shlex.quote(str(side.err))}",
        f"P_IN={shlex.quote(str(side.input))}",
        f"P_TRACE={shlex.quote(str(side.trace))}",
        f"P_WORLD={shlex.quote(str(side.world))}",
        f"P_STATE={shlex.quote(str(side.state))}",
        f"P_ERRORS={shlex.quote(str(side.errors))}",
        f"P_PY={shlex.quote(sys.executable)}",
        f"P_HELPERS={shlex.quote(str(helpers.HELPERS))}",
        f"declare -A P_REAL_BIN=({real})",
        f"P_TOK_NAMES=({names})",
        f"P_TOK_VALUES=({values})",
        f"P_KEEP_NAMES={shlex.quote(' '.join(sorted(helpers.ENV_VALUE_NAMES)))}",
        f"P_KEEP_PREFIXES=({' '.join(helpers.ENV_VALUE_PREFIXES)})",
        f"P_SHELL_ADDED={shlex.quote(' '.join(sorted(helpers.SHELL_ADDED)))}",
        f"P_LOCAL_HOSTS={shlex.quote(' '.join(['127.0.0.1', 'localhost', bind, scenarios.HOSTIP]))}",
    ]
    return "\n".join(lines) + "\n"


def write_tools(side: materialize.Side) -> None:
    """bin/tools: a link to the system's tool for each NAME of TOOLS, and the GUARDED tools behind stubs/guard.sh
    (told the case folder, the real tool and the folders a tool may write in, with the physical paths of both resolved
    here, once: helpers.physical_tops, never from the live tree, where a tool may have replaced a writable folder by a
    link). Each is recorded as made by the harness (stubs/helpers.py), so the package side runs these and no other
    link or file put there (helpers.runnable)."""
    side.tools.mkdir(parents=True, exist_ok=True)
    for name in TOOLS:
        target = world.system_tool(name)
        (side.tools / name).symlink_to(target)
        helpers.register_link(side.root, side.tools / name, target)
    tops = " ".join(shlex.quote(str(top)) for top in side.writable)
    real = " ".join(shlex.quote(str(top)) for top in helpers.physical_tops(side.root, side.writable))
    folders = (
        f"P_SIDE={shlex.quote(str(side.root))}\nP_SIDE_REAL={shlex.quote(os.path.realpath(side.root))}\n"
        f"P_TOPS=({tops})\nP_TOPS_REAL=({real})\n"
    )
    for name in GUARDED:
        path = side.tools / name
        path.write_text(
            f"#!/bin/bash -p\n{folders}P_TOOL={shlex.quote(world.system_tool(name))}\n"
            f"P_READLINK={shlex.quote(world.system_tool('readlink'))}\n. {shlex.quote(str(GUARD))}\n"
        )
        path.chmod(0o755)
        helpers.register_file(side.root, path)


def _bin(side: materialize.Side, scenario: scenarios.Scenario) -> None:
    for name in world.stub_names(scenario):
        path = side.stubs / name
        path.write_text(materialize.stub_script(side, "path"))
        path.chmod(0o755)
        helpers.register_file(side.root, path)
    write_tools(side)


def side_scenario(case: Case, side_name: str) -> scenarios.Scenario:
    """The machine `side_name` gets for `case`: the case's scenario, and on the package's side the same machine at the
    pins the package moved from the oracle's (bumps.machine). A test that reads what a side was given reads this."""
    scenario = case.scenario_spec()
    return bumps.machine(scenario) if side_name == "package" else scenario


def side_world(case: Case, side_name: str) -> world.World:
    """The world `side_name` gets for `case`: the case's, and on the package's side at its pins (bumps.answers)."""
    found = world.build_world(case)
    return bumps.answers(found) if side_name == "package" else found


def prepare(case: Case, root: Path, side_name: str, repo: Path) -> Prepared:
    """Materialize the side's machine (side_scenario) under `root`, compile its world (side_world), start its
    servers' dummies."""
    scenario = side_scenario(case, side_name)
    side = materialize.Side(root, case.home_name, repo)
    materialize.materialize(scenario, root, home_name=case.home_name, repo=repo)
    side.tmp.mkdir()
    for path in (side.out, side.err):
        path.write_bytes(b"")
    side.input.write_text(case.input)
    if scenario.api_key:
        key_file = side.base / ".api_key"
        key_file.write_text("sk-local-" + secrets.token_hex(16) + "\n")  # fresh per side, never in the repository
        key_file.chmod(0o600)
    (root / "side.json").write_text(json.dumps({name: value for name, value in side.placeholders().items()}))
    (root / "stub.conf").write_text(_stub_conf(side, side_name, case))
    _bin(side, scenario)
    world.compile_world(case, side, side_world(case, side_name))
    for server in scenario.servers:
        argv = [side.resolve(arg) for arg in server.argv]
        helpers.spawn_dummy(root, Path(side.resolve(server.pid_file)), server.token, argv)
    return Prepared(side, materialize.snapshot(side), case_env(case, side))


@contextlib.contextmanager
def dummies_killed(root: Path) -> Iterator[list[tuple[int, str]]]:
    """Kill the side's dummy processes when the block ends, whatever happened in it."""
    killed: list[tuple[int, str]] = []
    try:
        yield killed
    finally:
        killed += helpers.kill_dummies(root)


ORACLE = materialize.ORACLE_DIR / "spark-llm.sh"
ARGS_MARKER = "\n# ---------------------------------------------------------------- args\n"
NVCC_LINE = "nvcc=/usr/local/cuda/bin/nvcc;"


@functools.cache
def oracle_definitions() -> str:
    """The oracle up to its argument parser, with ps_install's one read of the machine (`nvcc=/usr/local/cuda/...`)
    pointed at the case's machine folder. Exactly one marker and one such line, or the oracle changed under us."""
    text = ORACLE.read_text()
    if text.count(ARGS_MARKER) != 1 or text.count(NVCC_LINE) != 1:
        raise HarnessError(f"{ORACLE}: expected one argument parser marker and one {NVCC_LINE!r}")
    return text[: text.index(ARGS_MARKER)].replace(NVCC_LINE, "nvcc=$PARITY_MACHINE/usr/local/cuda/bin/nvcc;") + "\n"


@functools.cache
def oracle_arguments() -> str:
    """The oracle's argument parser, from its marker to its end: what a new run of the script runs after the
    definitions (bash_runner.sh parity_cli)."""
    text = ORACLE.read_text()
    return text[text.index(ARGS_MARKER) :]


def self_wrapper(root: Path) -> str:
    """The oracle's SELF in a case (bash_runner.sh): the menu's `self` runs `"$BASH" "$SELF" [--yes] [--dry-run]
    ARGS...`, a new run of the whole script outside the runner's overrides (the launch recorder, the clock, the
    unlisted-command handler); this runs it through the runner instead, on the same case folder."""
    return (
        "# The oracle's SELF in a parity case (harness.self_wrapper): a new run of the script, through bash_runner.sh\n"
        f'exec {BASH} {shlex.quote(str(RUNNER))} {shlex.quote(str(root))} parity_cli "$@"\n'
    )


def _runner_conf(case: Case, root: Path) -> str:
    """spark-llm.sh runs as its functions (its definitions, then one function; a new run of it, from the menu, as its
    argument parser through SELF); aider-polyglot.sh as the whole script, with its own argument parser (it has no menu
    and nothing to override but what every run gets)."""
    definitions = root / "oracle-definitions.sh"
    arguments = root / "oracle-arguments.sh"
    wrapper = root / "oracle-self.sh"
    if case.oracle == "aider":
        oracle, mode = world.AIDER, "script"
    else:
        oracle, mode = ORACLE, "functions"
        definitions.write_text(oracle_definitions())
        arguments.write_text(oracle_arguments())
        wrapper.write_text(self_wrapper(root))
    return (
        f"PARITY_MODE={mode}\n"
        f"PARITY_ORACLE={shlex.quote(str(oracle))}\n"
        f"PARITY_ORACLE_DIR={shlex.quote(str(oracle.parent))}\n"
        f"PARITY_DEFS={shlex.quote(str(definitions))}\n"
        f"PARITY_ARGS={shlex.quote(str(arguments))}\n"
        f"PARITY_SELF={shlex.quote(str(wrapper))}\n"
        f"PARITY_DRY={1 if case.dry_run else 0}\n"
        f"PARITY_YES={1 if case.yes else 0}\n"
        f"PARITY_PY={shlex.quote(sys.executable)}\n"
        f"PARITY_HELPERS={shlex.quote(str(helpers.HELPERS))}\n"
        f"PARITY_ENV_BIN={shlex.quote(world.system_tool('env'))}\n"
        f"PARITY_XTRACE={shlex.quote(str(root / 'xtrace')) if case.xtrace else ''}\n"
    )


def run_bash(case: Case, work: Path) -> Result:
    """Run the case's action in the oracle (bash_runner.sh), on its own case folder `work`/bash."""
    root = work / "bash"
    root.mkdir(parents=True)
    with dummies_killed(root) as killed:
        prepared = prepare(case, root, "bash", materialize.ORACLE_DIR)
        (root / "runner.conf").write_text(_runner_conf(case, root))
        with (
            open(prepared.side.input, "rb") as stdin,
            open(prepared.side.out, "ab") as out,
            open(prepared.side.err, "ab") as err,
        ):
            try:
                done = subprocess.run(
                    [BASH, str(RUNNER), str(root), *(prepared.side.resolve(arg) for arg in case.bash_call())],
                    env=prepared.env,
                    cwd=prepared.side.work,
                    stdin=stdin,
                    stdout=out,
                    stderr=err,
                    timeout=TIMEOUT,
                )
            except subprocess.TimeoutExpired:
                raise HarnessError(f"the oracle ran longer than {TIMEOUT} s: {case.id}") from None
        result = trace.collect("bash", prepared.side, prepared.before, done.returncode)
    result.dummies = killed
    return result
