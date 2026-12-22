"""Read facts out of the oracle (tests/oracle/spark-llm.sh) by running its own Bash code.

Everything above the script's argument parsing is assignments and function definitions, so a test can run that part
followed by its own commands: the constants get their values exactly as the script gives them, and a function such as
`disk_gb` or `ps_kind` answers for any model. Nothing here retypes a value from the oracle.

The oracle-comparison tests ask only about what the oracle knows (its MODELS rows, the engines its start_model wires,
the variables its constants block reads), so a new engine folder or model file does not make them fail: a test that
compares builds with the oracle takes those with a row there (is_oracle_build), and one that compares a whole table
(the menu, the legacy container names) the registry cut down to them (oracle_registry). A build added since v1.0.0
is tested on its own terms, where its engine's tests say what it runs.

The oracle runs here at the package's pins: each value the package moved and the oracle (v1.0.0) keeps (Task 31,
differences.toml's `bump` pins: an engine's version, its tarball's SHA-256, a commit, a repository) is read as the
package's, exactly, the way these tests give the oracle the images pinned by digest (Task 24). The package and the
oracle then act on the same machine. The parity tier runs the oracle as it is and reads the package's values back
(tests/parity/compare.py, bumps.py); tests/unit/test_parity_bumps.py checks each pair is the oracle's and the
package's own.
"""

import dataclasses
import functools
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from spark_llm.registry import Registry
from spark_llm.schema import Build
from tests.parity import bumps
from tests.unit.test_allowlists import ORACLE_SCRIPT, oracle_function

ORACLE = ORACLE_SCRIPT.parent
BASH = shutil.which("bash") or "/bin/bash"
# The oracle's HOME in these runs: a folder that does not exist, so nothing it reads is there and nothing is written.
HOME = "/nonexistent/spark-llm-oracle-home"
BASE = f"{HOME}/spark-llm"
ARGS_MARKER = "# ---------------------------------------------------------------- args"
RECORD = "\x1e"


@functools.cache
def _at_package_pins() -> tuple[str, ...]:
    return tuple(bumps.at_package_pins(ORACLE_SCRIPT.read_text()).splitlines())


def oracle_lines() -> list[str]:
    """The oracle's lines, at the package's pins (above)."""
    return list(_at_package_pins())


def definitions() -> str:
    """The oracle up to its argument parsing: `set -euo pipefail`, the constants and every function, none run."""
    lines = oracle_lines()
    return "\n".join(lines[: lines.index(ARGS_MARKER)])


def settings_block() -> str:
    """The constants block: the lines between `set -euo pipefail` and the first function (`say(){`)."""
    lines = oracle_lines()
    start = lines.index("set -euo pipefail") + 1
    end = next(i for i, line in enumerate(lines) if line.startswith("say(){"))
    return "\n".join(lines[start:end])


def run_bash(
    script: str, env: Mapping[str, str] | None = None, *, bash: str = BASH
) -> subprocess.CompletedProcess[str]:
    """Run `script` from a file (so BASH_SOURCE is set, as when the oracle runs) with a minimal environment, by `bash`
    (the first bash on PATH unless given: the integration tier names the Spark's /bin/bash)."""
    full_env = {"HOME": HOME, "PATH": os.environ["PATH"], "LC_ALL": "C", **(env or {})}
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "oracle-run.sh"
        path.write_text(script)
        return subprocess.run([bash, str(path)], env=full_env, capture_output=True, text=True, cwd=work, timeout=60)


def run_oracle(
    body: str, env: Mapping[str, str] | None = None, *, bash: str = BASH
) -> subprocess.CompletedProcess[str]:
    """Run `body` after the oracle's definitions."""
    return run_bash(f"{definitions()}\n{body}\n", env, bash=bash)


def oracle_calls(
    calls: Sequence[str], env: Mapping[str, str] | None = None, prelude: str = "", *, bash: str = BASH
) -> list[tuple[int, str]]:
    """Run each Bash command after the oracle's definitions (and `prelude`), all in one process: for each, its exit
    status and its output (stdout and stderr together, trailing newlines dropped, as `$(...)` gives it).

    A function with a `case` in it goes in `prelude`: bash 3.2 (the Mac's) cannot parse a `case` inside `$(...)`."""
    body = "\n".join(
        f'if out=$( {{ {call}\n}} 2>&1 ); then rc=0; else rc=$?; fi; printf "%s %s\\036" "$rc" "$out"' for call in calls
    )
    result = run_oracle(f"{prelude}\n{body}", env, bash=bash)
    assert result.returncode == 0, result.stderr
    records = result.stdout.split(RECORD)
    assert records[-1] == ""
    answers = []
    for record in records[:-1]:
        status, _, output = record.partition(" ")
        answers.append((int(status), output))
    assert len(answers) == len(calls)
    return answers


def oracle_calls_apart(
    calls: Sequence[str], env: Mapping[str, str] | None = None, prelude: str = "", *, bash: str = BASH
) -> list[tuple[int, str, str]]:
    """As oracle_calls, by `bash`, with each call's stdout and stderr apart: its exit status, its stdout and its
    stderr (each with its trailing newlines dropped, as `$(...)` gives them). bash's own messages about a call (bash
    4.4 and later warn on stderr when a command substitution drops a NUL byte; 3.2 drops it silently) are then never
    read as what the call printed (review of Task 20, N1)."""
    body = "\n".join(
        f'if out=$( {{ {call}\n}} 2>"$ERRS/{index}" ); then rc=0; else rc=$?; fi; '
        f'printf "%s %s\\036%s\\036" "$rc" "$out" "$(cat "$ERRS/{index}")"'
        for index, call in enumerate(calls)
    )
    result = run_oracle(f'ERRS=$PWD/call-stderr; mkdir "$ERRS"\n{prelude}\n{body}', env, bash=bash)
    assert result.returncode == 0, result.stderr
    records = result.stdout.split(RECORD)
    assert records[-1] == "" and len(records) == 2 * len(calls) + 1
    answers = []
    for record, stderr in zip(records[:-1:2], records[1:-1:2], strict=True):
        status, _, output = record.partition(" ")
        answers.append((int(status), output, stderr))
    return answers


def call(function: str, *args: str) -> str:
    """A Bash call of `function` with each argument quoted."""
    return " ".join([function, *(shlex.quote(arg) for arg in args)])


def oracle_variables(names: Sequence[str], env: Mapping[str, str] | None = None) -> dict[str, str]:
    """The values the oracle gives `names` (plain variables, not arrays)."""
    answers = oracle_calls([f'printf "%s" "${{{name}}}"' for name in names], env)
    assert all(status == 0 for status, _ in answers)
    return {name: output for name, (_, output) in zip(names, answers, strict=True)}


def oracle_array(name: str) -> list[str]:
    result = run_oracle(f'printf "%s\\n" "${{{name}[@]}}"')
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def assigned_by_settings_block() -> set[str]:
    """Every variable the constants block assigns: the shell variables after it that were not there before."""
    listing = "compgen -v | LC_ALL=C sort"
    script = (
        f"before=$({listing})\nset -euo pipefail\n{settings_block()}\nafter=$({listing})\n"
        'comm -13 <(printf "%s\\n" "$before") <(printf "%s\\n" "$after")\n'
    )
    result = run_bash(script)
    assert result.returncode == 0, result.stderr
    # bash's own: `before`, and PIPESTATUS, which bash sets once the block has run a pipeline
    return set(result.stdout.split()) - {"before", "PIPESTATUS", "BASH_REMATCH"}


@functools.cache
def oracle_rows() -> tuple[tuple[str, ...], ...]:
    """The oracle's MODELS rows, each split into its seven fields (key, engine, title, repo[@rev], include, folder,
    served)."""
    return tuple(tuple(row.split("|")) for row in oracle_array("MODELS"))


def oracle_models() -> list[str]:
    """The oracle's model keys, in MODELS order."""
    return list(dict.fromkeys(row[0] for row in oracle_rows()))


@functools.cache
def oracle_engines() -> tuple[str, ...]:
    """The engines the oracle wires: the arms of start_model's `case "$e"`."""
    return tuple(re.findall(r'^\s+([\w-]+)\) \w+ "\$m"', oracle_function("start_model"), re.MULTILINE))


@functools.cache
def oracle_settings() -> dict[str, str]:
    """The variables the oracle's constants block reads from the environment, each with its form: ":-" for
    ${NAME:-default}, "-" for ${NAME-default}."""
    return dict(re.findall(r'\b([A-Z][A-Z0-9_]*)="\$\{\1(:?-)', settings_block()))


def oracle_builds(registry: Registry) -> list[Build]:
    """The registry's builds of the oracle's MODELS rows, in the oracle's order (a missing one fails the test)."""
    return [registry.resolve(row[0], row[1]) for row in oracle_rows()]


def is_oracle_build(build: Build) -> bool:
    """Whether the oracle's MODELS table has a row for the build. A build added after v1.0.0 (Task 32's Qwen4 builds)
    has none, so the oracle cannot answer for it: the tests that compare a build with the oracle take the oracle's."""
    return (build.model, build.engine) in {(row[0], row[1]) for row in oracle_rows()}


def oracle_registry(registry: Registry) -> Registry:
    """`registry` with only the builds the oracle has a row for, and only the models with one: what the package shows
    where a test compares a whole table with the oracle's (the menu, the legacy container names)."""
    models = {}
    for name, model in registry.models.items():
        builds = [build for build in model.builds if is_oracle_build(build)]
        if builds:
            models[name] = model.model_copy(update={"builds": builds})
    return dataclasses.replace(registry, models=models)
