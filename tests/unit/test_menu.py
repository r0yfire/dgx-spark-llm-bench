"""The interactive menu (spark-llm.sh menu, 1856-1885), what `spark-llm` with no command opens: what it shows, what each
choice runs, and that a failed action returns to it.

Each test runs the oracle's own `menu` function on the same input as the package's, with the two things it does
outside itself replaced by stand-ins on both sides: `self`, which runs an action as a new run of the script (recorded
here, its status from the test's table), and `missing_for`, which says what a start of a build needs (from the
test's set). The two must print the same text and run the same commands, the oracle's flags mapped to the package's
commands as the design's command line maps them. cli.py's own part (the actions run as runs of the command line, with
the global options passed on) is tested in test_cli_menu.py."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from spark_llm import menu
from spark_llm.errors import SparkLlmError
from spark_llm.registry import Registry
from spark_llm.schema import Build
from tests.fakes import FakeConsole
from tests.unit.machine import HOME, machine, registry
from tests.unit.oracle_shell import oracle_builds, oracle_registry, run_oracle

# The oracle's flags for an action, as its menu passes them to `self`, and the package's command for it (design,
# Command line).
COMMANDS = {
    "--install": ["install"],
    "--start": ["start"],
    "--stop": ["stop"],
    "--status": ["status"],
    "--speed": ["speed"],
    "--cybench-setup": ["cybench", "setup"],
    "--cybench-run": ["cybench", "run"],
    "--cleanup": ["cleanup"],
}


def as_package(flags: str) -> list[str]:
    first, *rest = flags.split(" ")
    return [*COMMANDS[first], *rest]


def as_oracle(argv: Sequence[str]) -> str:
    for flag, command in COMMANDS.items():
        if list(argv[: len(command)]) == command:
            return " ".join([flag, *argv[len(command) :]])
    raise AssertionError(f"the menu ran a command the oracle's menu has no flag for: {argv}")


@dataclass(frozen=True)
class MenuRun:
    status: int
    stdout: str
    stderr: str
    runs: list[list[str]]  # the command line of each action it ran, as the package's commands


# The oracle's menu with `self` and `missing_for` replaced (see the module's docstring); MENU_FAILING holds one
# `<flags>=<status>` a line.
ORACLE_STAND_INS = r"""
self(){
  printf '%s\n' "$*" >> "$MENU_RUNS"
  local line; while IFS= read -r line; do [ "${line%=*}" = "$*" ] && return "${line##*=}"; done <<<"$MENU_FAILING"
  return 0
}
missing_for(){
  case " $MENU_DIES " in *" $1:$2 "*) die "no settings for $1";; esac
  case " $MENU_MISSING " in *" $1:$2 "*) echo "something a start needs";; esac
}
printf '%s' "$MENU_INPUT" > "$MENU_DIR/input"
: > "$MENU_RUNS"
rc=0; ( menu < "$MENU_DIR/input" ) || rc=$?
printf '\036%s\036' "$rc"; cat "$MENU_RUNS"
"""


def oracle_menu(
    text: str,
    work: Path,
    *,
    missing: frozenset[str] = frozenset(),
    failing: Mapping[str, int] | None = None,
    active: str | None = None,
    dies: frozenset[str] = frozenset(),
) -> MenuRun:
    """The oracle's menu on the input `text`: `missing` names the builds (`model:engine`) a start of which needs
    something, `failing` the status of each action (by its flags, 0 when not there), `active` the text of `.active`,
    `dies` the builds whose missing_for dies."""
    base = work / "state"
    base.mkdir()
    if active is not None:
        (base / ".active").write_text(active)
    env = {
        "SPARK_LLM_HOME": str(base),
        "MENU_DIR": str(work),
        "MENU_RUNS": str(work / "runs"),
        "MENU_INPUT": text,
        "MENU_MISSING": " ".join(sorted(missing)),
        "MENU_DIES": " ".join(sorted(dies)),
        "MENU_FAILING": "\n".join(f"{flags}={status}" for flags, status in (failing or {}).items()),
    }
    result = run_oracle(ORACLE_STAND_INS, env)
    assert result.returncode == 0, result.stderr
    stdout, status, runs = result.stdout.split("\x1e")
    return MenuRun(int(status), stdout, result.stderr, [as_package(line) for line in runs.splitlines()])


@dataclass
class StandIn:
    """An engine as the menu asks it (menu.Engine): its name, and whether a start of a build needs something."""

    name: str
    builds: frozenset[str]  # `model:engine` of each build of it that misses something
    dies: frozenset[str] = frozenset()  # ... and of each whose check refuses, as a die in missing_for

    def missing(self, build: Build) -> list[str]:
        if f"{build.model}:{build.engine}" in self.dies:
            raise SparkLlmError(f"no settings for {build.model}")
        return ["something a start needs"] if f"{build.model}:{build.engine}" in self.builds else []


def script(console: FakeConsole, text: str) -> None:
    """The menu's answers: each line of `text` typed at its prompt, then the end of the input (a last line without its
    newline is never acted on: `read` fails there, as `Console.ask` does)."""
    lines = text.split("\n")
    for line in lines[:-1]:
        console.script_ask("> ", line)
    console.script_ask("> ", None)


def stdout_of(console: FakeConsole) -> str:
    return "".join(f"{line.text}\n" for line in console.lines if line.kind == "info")


def stderr_of(console: FakeConsole) -> str:
    return "".join(f"{line.text}\n" for line in console.lines if line.kind == "warn")


def package_menu(
    text: str,
    *,
    missing: frozenset[str] = frozenset(),
    failing: Mapping[str, int] | None = None,
    active: str | None = None,
    dies: frozenset[str] = frozenset(),
    declared: Registry | None = None,
) -> MenuRun:
    """The package's menu on the same terms as oracle_menu: `run` records each action's command line and returns its
    status from `failing`. Its builds are those the oracle has a row for (oracle_registry), unless `declared` gives the
    registry to show: a build added since v1.0.0 has no row there."""
    found = machine()
    object.__setattr__(found.ctx, "registry", declared or oracle_registry(registry()))
    if active is not None:
        found.files.add_file(HOME / ".active", active)
    script(found.console, text)
    runs: list[list[str]] = []

    def run(argv: Sequence[str]) -> int:
        runs.append(list(argv))
        return (failing or {}).get(as_oracle(argv), 0)

    engines = [StandIn(name, missing, dies) for name in registry().engines]
    status = menu.menu(found.ctx, engines, run)
    return MenuRun(status, stdout_of(found.console), stderr_of(found.console), runs)


def both(text: str, work: Path, **terms: object) -> MenuRun:
    """The package's menu run on `text`, checked to print and run exactly what the oracle's does."""
    package = package_menu(text, **terms)  # type: ignore[arg-type]
    assert package == oracle_menu(text, work, **terms)  # type: ignore[arg-type]
    return package


def failure(flags: str, status: int) -> str:
    return f"  ({flags} failed with exit status {status}; see the messages above)"


# ---------------------------------------------------------------- what it shows


def test_menu_lists_builds_in_order(tmp_path: Path) -> None:
    found = both("", tmp_path)

    lines = found.stdout.splitlines()
    builds = oracle_builds(registry())
    assert lines[:2] == ["", " DGX Spark model manager      [active: none]"]
    assert lines[2 : 2 + len(builds)] == [
        f"  {number:2d}) {build.title:<48} {build.engine}" for number, build in enumerate(builds, 1)
    ]
    assert lines[2 + len(builds) :] == [
        "   s) Stop running model       t) Status          p) Speed test (tok/s)",
        "   c) Set up Cybench           r) Run Cybench on the running model (10-task subset)",
        "   x) Clean up                 q) Quit",
    ]
    assert (found.status, found.runs) == (0, [])


def test_menu_numbers_the_builds_added_since_after_the_oracles() -> None:
    # Task 32's builds come last in the model files (60-qwen4.toml), so every build the oracle has keeps its number
    declared = registry().builds()
    oracle = oracle_builds(registry())
    added = declared[len(oracle) :]
    assert declared[: len(oracle)] == oracle and added

    shown = package_menu(f"{len(declared)}\n{len(declared) + 1}\n", declared=registry())

    lines = shown.stdout.splitlines()
    assert lines[2 + len(oracle) : 2 + len(declared)] == [
        f"  {number:2d}) {build.title:<48} {build.engine}" for number, build in enumerate(added, len(oracle) + 1)
    ]
    assert shown.runs == [["start", added[-1].model, "--engine", added[-1].engine]]  # then one past the last: ?
    assert shown.stdout.count("?\n") == 1


def test_menu_shows_the_active_model(tmp_path: Path) -> None:
    found = both("t\n", tmp_path, active="cybertiel llamacpp 0.0.0.0\n")

    assert found.stdout.splitlines()[1] == " DGX Spark model manager      [active: cybertiel llamacpp 0.0.0.0]"


# ---------------------------------------------------------------- what each choice runs


def test_menu_letters_run_their_commands(tmp_path: Path) -> None:
    found = both("s\nt\np\nc\nr\nx\nQ\nt\n", tmp_path)

    assert found.runs == [["stop"], ["status"], ["speed"], ["cybench", "setup"], ["cybench", "run", "10"], ["cleanup"]]
    assert found.status == 0  # Q quits, as q does: the last t is never read


def test_menu_installs_only_what_is_missing(tmp_path: Path) -> None:
    found = both("1\n2\nq\n", tmp_path, missing=frozenset({"qwen27b-abl:tensorfold"}))

    assert found.runs == [
        ["install", "qwen27b-abl", "--engine", "tensorfold"],
        ["start", "qwen27b-abl", "--engine", "tensorfold"],
        ["start", "qwen27b-abl", "--engine", "vllm"],
    ]


def test_menu_answers_anything_else_with_a_question_mark(tmp_path: Path) -> None:
    # 0 and 20 are no build's number, `1a`, `-1`, `+1`, `1 2` and other digits (Arabic-Indic three, superscript two)
    # no number; ` 3 ` is 3, read trims it. A number of 4,301 digits is beyond bash's integers, so test refuses it, and
    # beyond what Python's int() reads from a string (review of Task 26, F1)
    found = both("0\n20\nabc\n\n1a\n-1\n+1\n1 2\nS\n٣\n²\n" + "1" * 4301 + "\n 3 \nq\n", tmp_path)

    assert found.stdout.count("?\n") == 12
    assert found.runs == [["start", "qwen27b", "--engine", "tensorfold"]]


@pytest.mark.parametrize("text", ["", "s", "q\n"], ids=["nothing", "a-line-without-its-newline", "q"])
def test_menu_ends_with_status_0_at_q_or_the_end_of_its_input(text: str, tmp_path: Path) -> None:
    found = both(text, tmp_path)

    assert (found.status, found.runs) == (0, [])


def test_menu_reads_a_number_as_the_decimal_number_typed(tmp_path: Path) -> None:
    # differences.toml, menu-number-leading-zero: the oracle's test reads 010 as 10 and its arithmetic as octal 8, so
    # it starts the 8th build; the package starts the 10th, the one typed
    builds = oracle_builds(registry())

    assert package_menu("010\n").runs == [["start", builds[9].model, "--engine", builds[9].engine]]
    assert oracle_menu("010\n", tmp_path).runs == [["start", builds[7].model, "--engine", builds[7].engine]]
    assert package_menu("08\n").runs == [["start", builds[7].model, "--engine", builds[7].engine]]  # octal 08: none
    # leading zeros, however many, change neither reading of a number
    (tmp_path / "zeros").mkdir()
    zeros = both("0" * 4400 + "3\n", tmp_path / "zeros")
    assert zeros.runs == [["start", builds[2].model, "--engine", builds[2].engine]]


# ---------------------------------------------------------------- failures


def test_menu_failure_returns_to_menu(tmp_path: Path) -> None:
    # an install that fails skips the start and returns to the menu; a start or a status that fails returns to it
    failing = {
        "--install cybertiel --engine llamacpp": 3,
        "--start cybertiel-q8 --engine polystrata": 1,
        "--status": 2,
    }
    found = both("6\n7\nt\ns\nq\n", tmp_path, missing=frozenset({"cybertiel:llamacpp"}), failing=failing)

    assert found.runs == [
        ["install", "cybertiel", "--engine", "llamacpp"],
        ["start", "cybertiel-q8", "--engine", "polystrata"],
        ["status"],
        ["stop"],
    ]
    lines = found.stdout.splitlines()
    assert [line for line in lines if line.startswith("  (")] == [
        failure("--install cybertiel --engine llamacpp", 3),
        failure("--start cybertiel-q8 --engine polystrata", 1),
        failure("--status", 2),
    ]
    assert lines.count(" DGX Spark model manager      [active: none]") == 5  # shown again after each action
    assert found.status == 0


def test_menu_starts_a_build_whose_check_of_what_is_missing_refuses(tmp_path: Path) -> None:
    # `$(missing_for M E)`: a die there prints its message and says nothing missing, so nothing is installed and the
    # start goes on (and refuses on its own)
    found = both("6\nq\n", tmp_path, missing=frozenset({"cybertiel:llamacpp"}), dies=frozenset({"cybertiel:llamacpp"}))

    assert found.runs == [["start", "cybertiel", "--engine", "llamacpp"]]
    assert found.stderr == "error: no settings for cybertiel\n"
