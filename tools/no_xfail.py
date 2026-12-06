"""The gate's guard that no test of a Spark tier is expected to fail or skipped (design, Test-first item 8: no test in
the parity or integration tiers may be marked expected-to-fail or skipped; the gate checks it).

    python3 tools/no_xfail.py TIER REPORT STATUS

REPORT is the JUnit XML report pytest wrote for the tier (`--junitxml`), STATUS pytest's exit status. Every test case
the report holds as skipped fails the guard, each named: an expected failure (pytest writes an xfail as a skip of type
`pytest.xfail`), a test that skipped, and a module that skipped at import (a collection skip). So does a tier whose
every module skipped at import, which pytest ends with status 5 (no test collected), the status tools/gate.sh lets
through for a run its extra arguments narrowed to nothing: a narrowed run's report holds no skip. A report that is
missing or cannot be read fails it too. Exit status 0 when the tier is clean, else 1, with one line per finding on
stderr.

The report is the one the gate's own pytest run just wrote into its scratch folder, read with the standard library's
parser (expat: no external entity is fetched, and entity expansion is bounded), so no XML dependency is added.
"""

import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path


def findings(report: Path) -> tuple[int, list[str]]:
    """The number of test cases in the JUnit report, and a line for each skipped one: its kind (xfail or skip), its id
    (`<classname>.<name>`, or the module's name for a collection skip) and pytest's message."""
    root = ElementTree.parse(report).getroot()
    found, cases = [], 0
    for case in root.iter("testcase"):
        cases += 1
        for skipped in case.findall("skipped"):
            kind = "xfail" if skipped.get("type") == "pytest.xfail" else "skip"
            classname, name = case.get("classname", ""), case.get("name", "")
            test = f"{classname}.{name}" if classname else name
            message = " ".join(f"{skipped.get('message', '')} {skipped.text or ''}".split())
            found.append(f"{kind}: {test}: {message}")
    return cases, found


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: tools/no_xfail.py TIER REPORT STATUS", file=sys.stderr)
        return 2
    tier, report, status = argv[0], Path(argv[1]), argv[2]
    try:
        cases, found = findings(report)
    except (OSError, ElementTree.ParseError) as error:
        print(f"no_xfail: {tier}: cannot read the report {report}: {error}", file=sys.stderr)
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
