"""The harness's part in the menu's cases (Task 26): the oracle's menu runs each action as a new run of the script
(`self`: `"$BASH" "$SELF" [--yes] [--dry-run] ARGS...`), which must get the same overrides as the case's own run
(bash_runner.sh: the launch recorder, the clock, the unlisted-command handler), so SELF is a wrapper that runs the
oracle's argument parser through the runner; a menu case's input and the actions its choices run (which scope the
intentional differences); cleanup's own level prompt; and the owners of both.

The runner tests run the real bash_runner.sh, so they need what the parity tier needs: tools/gate.sh runs them on the
Spark.
"""

from pathlib import Path

import pytest

from tests.parity import cases, compare, harness, trace

# ---------------------------------------------------------------- the oracle's `self`, through the runner


def test_the_oracles_self_runs_through_the_runner(tmp_path: Path) -> None:
    # a veloGB10 start in the new run: its server and key proxy are launched by the runner's recorder (dummies), as in
    # a case's own run, never by the oracle's native_launch (setsid, a real process); its readiness waits on the
    # runner's clock
    case = cases.Case(scenario="installed", action="eval", args=("self --start flashnext-abl --engine velogb10",))

    found = harness.run_bash(case, tmp_path).check()

    launches = [record for record in found.records if record["kind"] == "launch"]
    assert [record["pid_file"] for record in launches] == ["{BASE}/.velogb10.pid", "{BASE}/.velogb10-proxy.pid"]
    assert found.status == 0, found.describe()
    assert found.stdout.splitlines()[-1].startswith("\x1b[1mReady: "), found.describe()


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_the_oracles_self_takes_its_modes_from_its_own_arguments(dry_run: bool, tmp_path: Path) -> None:
    # The new run is the script with the arguments `self` gives it: --yes and --dry-run only as the menu passes them
    # on (its YES and DRY), never the case's own mode
    flags = "YES=0; DRY=1" if not dry_run else "YES=1; DRY=0"
    case = cases.Case(scenario="bash-server-running", action="eval", args=(f"{flags}; self --stop",), dry_run=dry_run)

    found = harness.run_bash(case, tmp_path).check()

    stopped = "{BASE}/.active" in found.tree  # a real stop removes .active; a dry run keeps it
    assert stopped == dry_run, found.describe()
    assert any(line.startswith("+ ") for line in found.stdout.splitlines()) == (not dry_run), found.describe()


# ---------------------------------------------------------------- menu cases


def test_a_menu_case_types_its_steps_and_names_them() -> None:
    case = cases.menu_case("installed", ("x", "3", "n"), ("6",), ("t",), ("q",), yes=False)

    assert (case.action, case.args, case.input) == ("menu", ("x", "3", "n", "6", "t", "q"), "x\n3\nn\n6\nt\nq\n")
    assert case.actions == ("cleanup", "install", "start", "status")
    assert case.bash_call() == ["menu"]
    assert case.package_argv() == []
    assert case.id == "installed-default-menu-x-3-n-6-t-q-real-noyes-en_US.UTF-8"
    yes = cases.menu_case("installed", ("s",), dry_run=True)
    assert (yes.package_argv(), yes.actions) == (["--dry-run", "--yes"], ("stop",))
    assert cases.menu_case("installed", ("0",), ("20",), ("abc",)).actions == ()  # no action: `?`
    assert cases.Case(scenario="installed", action="start", args=("cybertiel", "llamacpp")).actions == ("start",)


def test_every_menu_case_is_owned_by_the_menu() -> None:
    menu = [case for case in cases.all_cases() if case.action == "menu"]
    assert menu and {case.owner for case in menu} == {26}
    # every letter typed, and every action run, in a real run and a dry one, with --yes and without
    assert {"s", "t", "p", "c", "r", "x", "q", "Q"} <= {line for case in menu for line in case.args}
    assert {action for case in menu for action in case.actions} == {
        "install", "start", "stop", "status", "speed", "cybench-setup", "cybench-run", "cleanup",
    }  # fmt: skip
    assert {case.dry_run for case in menu} == {False, True}
    assert any(not case.yes for case in menu)


@pytest.mark.parametrize(
    ("answer", "yes", "dry_run", "owner"),
    [
        ("1\n", True, False, 13),  # stop: Task 13 and the engines whose state the scenario holds (none)
        ("2\n", True, False, 22),  # containers, weights and all: Task 22
        ("4\n", True, True, 22),
        ("5\n", True, False, 13),  # no level: nothing happens
        ("", True, False, 13),  # the input ends at the prompt
        ("3", True, False, 13),  # a level without its newline: read fails there
        ("3\nn\n", False, False, 13),  # weights, not confirmed: `aborted`
        ("3\ny\n", False, False, 22),
    ],
)
def test_a_cleanup_without_a_level_is_owned_by_the_level_its_input_picks(
    answer: str, yes: bool, dry_run: bool, owner: int
) -> None:
    case = cases.Case(scenario="installed", action="cleanup", input=answer, yes=yes, dry_run=dry_run)

    assert case.owner == owner
    assert case.bash_call() == ["cleanup"]
    assert case.package_argv() == (["--dry-run"] if dry_run else []) + (["--yes"] if yes else []) + ["cleanup"]
    assert case.what() == "cleanup without a level"


def test_cleanups_without_a_level_are_cases() -> None:
    prompted = [case for case in cases.all_cases() if case.action == "cleanup" and not case.args]
    assert {case.input.split("\n", 1)[0] for case in prompted} >= {"1", "2", "3", "4", "5", ""}
    assert any(not case.yes for case in prompted) and any(case.dry_run for case in prompted)
    assert len({case.id for case in prompted}) == len(prompted)


# ---------------------------------------------------------------- the differences a menu case's actions scope


def lock_file(side: str) -> trace.Result:
    return trace.Result(
        side, [], "", "", 0, tree={"{BASE}/.bench.lock": {"change": "added", "type": "file", "size": 0}}
    )


@pytest.mark.parametrize(
    ("case", "tolerated"),
    [
        (cases.menu_case("installed", ("6",)), True),  # a start: the package takes the lock
        (cases.menu_case("installed", ("p",)), True),  # the speed test takes it too
        (cases.menu_case("installed", ("6",), dry_run=True), False),  # a dry run takes none
        (cases.menu_case("installed", ("t",), ("s",)), False),  # status and stop never take it
        (cases.menu_case("installed", ("0",), ("q",)), False),  # nothing run
    ],
    ids=lambda value: value.id if isinstance(value, cases.Case) else str(value),
)
def test_a_menu_case_gets_the_differences_of_the_actions_it_runs(case: cases.Case, tolerated: bool) -> None:
    empty = trace.Result("bash", [], "", "", 0)

    found = compare.compare(empty, lock_file("package"), case=case)

    assert found.ok == tolerated, found.report()
    assert found.applied == (["bench-lock"] if tolerated else [])
