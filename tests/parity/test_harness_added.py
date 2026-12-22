"""The comparator's `added` pin (Task 32): a build the package declares and the oracle's MODELS table has no row for
(Qwen4's), whose rows in `list` and in the menu only the package prints. Those exact rows are dropped from the
package's output; anything else about such a build, or a row of the oracle's own builds, is still reported."""

import pytest

from spark_llm.registry import Registry
from tests.parity import cases, compare, trace, world

REGISTRY = Registry.load()
ORACLE = {(row.split("|")[0], row.split("|")[1]) for row in world.oracle_facts({})["models"].split("\n")}
BUILDS = REGISTRY.builds()
ADDED = [build for build in BUILDS if (build.model, build.engine) not in ORACLE]
LIST = cases.Case(scenario="installed", action="list")
MENU = cases.menu_case("installed", ("t",))
ENTRY = "builds-added-since-v1"


def list_row(model: str, engine: str, title: str) -> str:
    return f"  {model:<14} {engine:<11} {title}"  # list_models' printf, `  %-14s %-11s %s`


def menu_row(number: int, title: str, engine: str) -> str:
    return f"  {number:>2}) {title:<48} {engine}"  # the menu's printf, `  %2d) %-48s %s`


def sides(oracle: str, package: str) -> tuple[trace.Result, trace.Result]:
    return trace.Result("bash", [], oracle, "", 0), trace.Result("package", [], package, "", 0)


def test_the_entry_names_exactly_the_builds_the_oracle_lacks() -> None:
    entries = {item["id"]: item["tolerates"] for item in compare.differences()}
    assert ADDED and len(BUILDS) == len(ORACLE) + len(ADDED)
    assert [spec["added"] for spec in entries[ENTRY]["pins"]] == [f"{b.model}:{b.engine}" for b in ADDED]
    assert set(entries[ENTRY]) == {"side", "pins"}  # unscoped: a menu case's actions are its choices' (Case.actions)


def test_the_added_rows_of_list_are_dropped_from_the_package_side() -> None:
    oracle = [list_row(b.model, b.engine, b.title) for b in BUILDS if b not in ADDED]
    package = [list_row(b.model, b.engine, b.title) for b in BUILDS]

    found = compare.compare(*sides("\n".join(oracle) + "\n", "\n".join(package) + "\n"), case=LIST)

    assert found.ok, found.report()
    assert found.applied == [ENTRY]


def test_the_added_rows_of_the_menu_are_dropped_wherever_it_is_shown() -> None:
    shown = [menu_row(n, b.title, b.engine) for n, b in enumerate(BUILDS, 1)]
    oracle = "\n".join(["", *shown[: len(ORACLE)], "   q) Quit", "", *shown[: len(ORACLE)], "   q) Quit", ""])
    package = "\n".join(["", *shown, "   q) Quit", "", *shown, "   q) Quit", ""])

    for case in (MENU, cases.menu_case("installed", ("abc",))):  # one whose choices run nothing too
        found = compare.compare(*sides(oracle, package), case=case)
        assert found.ok, found.report()


@pytest.mark.parametrize(
    "change",
    ["renumbered", "retitled", "on-the-oracles-side", "an-oracle-build", "elsewhere-in-a-line"],
)
def test_anything_but_the_exact_added_rows_is_still_reported(change: str) -> None:
    added = ADDED[0]
    number = BUILDS.index(added) + 1
    row = {
        "renumbered": menu_row(number + 1, added.title, added.engine),
        "retitled": menu_row(number, added.title + " v2", added.engine),
        "on-the-oracles-side": "",
        "an-oracle-build": menu_row(1, BUILDS[0].title, BUILDS[0].engine),
        "elsewhere-in-a-line": "started " + menu_row(number, added.title, added.engine),
    }[change]
    oracle, package = (
        ("", row) if change != "on-the-oracles-side" else (menu_row(number, added.title, added.engine), "")
    )

    assert not compare.compare(*sides(oracle, package), case=MENU).ok


@pytest.mark.parametrize(
    "spec",
    [{"added": "cybertiel:llamacpp"}, {"added": "nope:llamacpp"}, {"added": "qwen4-q4:llamacpp"},
     {"added": f"{ADDED[0].model}:{ADDED[0].engine}", "oracle": "x"}],
    ids=["an-oracle-build", "unknown", "an-alias", "a-stray-key"],
)  # fmt: skip
def test_an_added_spec_names_a_declared_build_the_oracle_lacks(spec: dict[str, str]) -> None:
    with pytest.raises((KeyError, ValueError)):
        compare.resolve_pin(spec)
