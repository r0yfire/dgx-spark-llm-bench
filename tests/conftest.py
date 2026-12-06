"""Shared pytest setup.

The tier of a test is its folder: every test under tests/integration/, tests/parity/ or tests/spark/ gets that
folder's marker, and one of those markers anywhere else is an error, so selecting by folder and by marker always
agree. Tests marked `spark` run only when SPARK_LLM_SPARK_TESTS=1. Every test gets the process collation back as it
found it (`keep_collation`). A test marked xfail that passes (XPASS) is recorded on its JUnit test case as the property
`xpass` (`record_xpass`), which pytest's report would otherwise hold as a plain pass: tools/no_xfail.py, which reads the
Spark tiers' reports, fails the gate on it (review of Task 23, F2).
"""

import locale
import os
from collections.abc import Generator, Iterator
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

TESTS = Path(__file__).resolve().parent
TIERS = ("integration", "parity", "spark")
SPARK_TESTS_ENV = "SPARK_LLM_SPARK_TESTS"
XPASS_PROPERTY = "xpass"  # tools/no_xfail.py's name for it


def tier_of(path: Path) -> str | None:
    parts = path.resolve().relative_to(TESTS).parts if path.resolve().is_relative_to(TESTS) else ()
    return parts[0] if len(parts) > 1 and parts[0] in TIERS else None


@pytest.hookimpl(tryfirst=True)  # before `-m` deselects anything
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    misplaced = []
    for item in items:
        tier = tier_of(item.path)
        if tier is not None:
            item.add_marker(tier)
        misplaced += [
            f"{item.nodeid} is marked {marker} outside tests/{marker}/"
            for marker in TIERS
            if marker != tier and item.get_closest_marker(marker) is not None
        ]
    if misplaced:
        raise pytest.UsageError("a tier comes from the test's folder:\n  " + "\n  ".join(misplaced))
    if os.environ.get(SPARK_TESTS_ENV) != "1":
        skip = pytest.mark.skip(reason=f"needs the real Spark; set {SPARK_TESTS_ENV}=1 to run")
        for item in items:
            if item.get_closest_marker("spark") is not None:
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def keep_collation() -> Iterator[None]:
    """cli.main sets the process's collation from the environment (LC_COLLATE), and glob_sort_key sorts by it: put
    the one the test found back afterwards, so no test changes the order of another's globs."""
    before = locale.setlocale(locale.LC_COLLATE)
    yield
    locale.setlocale(locale.LC_COLLATE, before)


@pytest.hookimpl(wrapper=True, tryfirst=True)  # outermost: the report as the skipping plugin left it
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Generator[None, pytest.TestReport]:
    """record_xpass: a test marked xfail (not strict) whose call passed gets the property `xpass`, the mark's reason, on
    its JUnit test case (the teardown report, written after this one, carries the item's properties)."""
    report: pytest.TestReport = yield
    if report.when == "call" and report.passed and hasattr(report, "wasxfail"):
        item.user_properties.append((XPASS_PROPERTY, report.wasxfail or "marked xfail"))
    return report
