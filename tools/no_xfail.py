"""The gate's guard that no test of a Spark tier is expected to fail or skipped (design, Test-first item 8: no test in
the parity or integration tiers may be marked expected-to-fail or skipped; the gate checks it), and that the tier ran.

    python3 tools/no_xfail.py TIER REPORT STATUS [--narrowed | --ran-only]

REPORT is the JUnit XML report pytest wrote for the tier (`--junitxml`), STATUS pytest's exit status. Every test case
the report holds as skipped fails the guard, each named: an expected failure (pytest writes an xfail as a skip of type
`pytest.xfail`), a test that skipped, and a module that skipped at import (a collection skip). So does a test marked
xfail that passed (XPASS): pytest's report holds it as a plain passed test, so tests/conftest.py records it on the test
case as a property named `xpass`. So does a tier whose every module skipped at import, which pytest ends with status 5
(no test collected).

A report that holds no test case at all fails the guard too, whatever pytest's status: nothing ran (collection only, a
PYTEST_ADDOPTS or plugin that emptied the run). The one exception is `--narrowed`, which tools/gate.sh passes when its
extra pytest args select tests (`-k EXPR`, `-m EXPR`; not the ones that only report or stop early): a narrowed run
that pytest ended with status 5 selected no test of this tier, which the gate allows as long as one tier ran a test.

With `--ran-only` (the gate's Mac unit run, whose tests may skip) only one thing is checked: that the report holds a
test case that ran, not skipped, whatever pytest's status; so no route that empties the run (an env file, a plugin, a
config file) can pass. A report that is missing or cannot be read fails the guard as well. Exit status 0 when the tier
is clean, else 1, with one line per finding on stderr.

The report is the one the gate's own pytest run just wrote into its scratch folder, read with the standard library's
parser (expat: no external entity is fetched, and entity expansion is bounded), so no XML dependency is added.
"""

import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

USAGE = "usage: tools/no_xfail.py TIER REPORT STATUS [--narrowed | --ran-only]"
XPASS_PROPERTY = "xpass"  # the property tests/conftest.py gives a test case marked xfail that passed


def findings(report: Path) -> tuple[int, int, list[str]]:
    """The number of test cases in the JUnit report, how many of them ran (are not skipped), and a line for each
    skipped one or one marked xfail that passed: its kind (xfail, skip or xpass), its id (`<classname>.<name>`, or the
    module's name for a collection skip) and pytest's message (the mark's reason for an xpass)."""
    root = ElementTree.parse(report).getroot()
    found, cases, ran = [], 0, 0
    for case in root.iter("testcase"):
        cases += 1
        ran += not case.findall("skipped")
        classname, name = case.get("classname", ""), case.get("name", "")
        test = f"{classname}.{name}" if classname else name
        for skipped in case.findall("skipped"):
            kind = "xfail" if skipped.get("type") == "pytest.xfail" else "skip"
            message = " ".join(f"{skipped.get('message', '')} {skipped.text or ''}".split())
            found.append(f"{kind}: {test}: {message}")
        for prop in case.iter("property"):
            if prop.get("name") == XPASS_PROPERTY:
                found.append(f"xpass: {test}: {' '.join(prop.get('value', '').split())}")
    return cases, ran, found


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4) or (len(argv) == 4 and argv[3] not in ("--narrowed", "--ran-only")):
        print(USAGE, file=sys.stderr)
        return 2
    tier, report, status, flag = argv[0], Path(argv[1]), argv[2], argv[3] if len(argv) == 4 else ""
    try:
        cases, ran, found = findings(report)
    except (OSError, ElementTree.ParseError) as error:
        print(f"no_xfail: {tier}: cannot read the report {report}: {error}", file=sys.stderr)
        return 1
    if flag == "--ran-only":
        if ran == 0:
            print(f"no_xfail: {tier}: the report holds no test that ran (pytest status {status})", file=sys.stderr)
            return 1
        print(f"no_xfail: {tier}: {ran} of {cases} tests ran")
        return 0
    if cases == 0 and not (flag == "--narrowed" and status == "5"):
        print(f"no_xfail: {tier}: the report holds no test case: no test ran (pytest status {status})", file=sys.stderr)
        return 1
    if not found:
        print(f"no_xfail: {tier}: {cases} tests, none expected to fail or skipped")
        return 0
    for line in found:
        print(f"no_xfail: {tier}: {line}", file=sys.stderr)
    if status == "5":
        print(f"no_xfail: {tier}: every module of {tier} skipped (pytest status 5)", file=sys.stderr)
    print(f"no_xfail: {tier}: {len(found)} of {cases} tests expected to fail or skipped", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
