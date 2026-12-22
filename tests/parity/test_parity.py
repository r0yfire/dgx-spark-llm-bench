"""The parity cases: the Bash oracle and the package run each case (cases.py) on their own copy of its scenario, and
their traces, tree changes, output and exit status must match (compare.py), apart from the intentional differences.

A case whose owning task has not landed is a strict expected failure that may fail only with ParityMismatch: a
harness error (an unlisted command, a query the world cannot answer, a stray write) fails the run even there.
"""

import tempfile
from pathlib import Path

import pytest

from tests.parity import cases, compare, harness, package_runner


def _param(case: cases.Case) -> object:
    mark = case.mark()
    return pytest.param(case, id=case.id, marks=[] if mark is None else [mark])


def run_case(case: cases.Case) -> None:
    """Run the case on both sides and compare: HarnessError on a harness problem, ParityMismatch on a difference."""
    with tempfile.TemporaryDirectory(prefix="spark-llm-parity-") as work:
        bash = harness.run_bash(case, Path(work)).check()
        package = package_runner.run(case, Path(work)).check()
    found = compare.compare(bash, package, case=case)
    if not found.ok:
        raise compare.ParityMismatch(f"{case.id}\n{found.report()}")


@pytest.mark.parametrize("case", [_param(case) for case in cases.all_cases()])
def test_parity(case: cases.Case) -> None:
    run_case(case)
