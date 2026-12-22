"""tools/no_xfail.py: the gate's guard that no test of the Spark tiers (tests/parity, tests/integration) is expected to
fail or skipped (design, Test-first item 8: "no test in the parity or integration tiers may be marked expected-to-fail
or skipped; the gate checks it"), a tier whose every module skipped at import (pytest's status 5) included. Fed the
JUnit reports pytest itself writes for a clean run, an xfail, a skip, a tier skipped whole, a test marked xfail that
passed (XPASS, which tests/conftest.py records in the report) and a run that ran no test."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "no_xfail.py"
GATE = ROOT / "tools" / "gate.sh"

CLEAN = "def test_a():\n    pass\n\ndef test_b():\n    assert 1 + 1 == 2\n"
XFAIL = (
    "import pytest\n\n@pytest.mark.xfail(strict=True, reason='Task 99 has not landed')\n"
    "def test_later():\n    assert False\n\ndef test_now():\n    pass\n"
)
SKIP = "import pytest\n\ndef test_skipped():\n    pytest.skip('no flock here')\n\ndef test_now():\n    pass\n"
SKIPPED_MODULE = "import pytest\n\npytest.skip('needs Linux', allow_module_level=True)\n\ndef test_x():\n    pass\n"
XPASS = (
    "import pytest\n\n@pytest.mark.xfail(reason='later')\ndef test_marked():\n    pass\n\ndef test_now():\n    pass\n"
)
CONFTEST = ROOT / "tests" / "conftest.py"


def junit(pytester: pytest.Pytester, source: str, *args: str) -> tuple[Path, int]:
    """The JUnit report and status of a pytest run of `source`, as the gate runs a tier (--junitxml)."""
    pytester.makepyfile(test_tier=source)
    report = pytester.path / "junit.xml"
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", f"--junitxml={report}", *args)
    return report, int(result.ret)


def guard(tier: str, report: Path, status: int, *flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), tier, str(report), str(status), *flags],
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_clean_run_passes(pytester: pytest.Pytester) -> None:
    report, status = junit(pytester, CLEAN)

    done = guard("tests/parity", report, status)

    assert (status, done.returncode) == (0, 0), done.stderr
    assert done.stdout == "no_xfail: tests/parity: 2 tests, none expected to fail or skipped\n"


@pytest.mark.parametrize(("source", "kind", "name"), [(XFAIL, "xfail", "test_later"), (SKIP, "skip", "test_skipped")])
def test_an_xfail_or_a_skip_fails_the_gate_naming_it(
    source: str, kind: str, name: str, pytester: pytest.Pytester
) -> None:
    report, status = junit(pytester, source)

    done = guard("tests/integration", report, status)

    assert (status, done.returncode) == (0, 1)
    assert re.search(rf"^no_xfail: tests/integration: {kind}: test_tier\.{name}: ", done.stderr, re.M), done.stderr
    assert "1 of 2 tests expected to fail or skipped" in done.stderr


def test_a_tier_whose_every_module_skipped_at_import_fails_the_gate(pytester: pytest.Pytester) -> None:
    # pytest's status 5 (no test collected), which the gate lets through for a run narrowed by -k: here it is not a
    # narrowed run but a tier skipped whole (re-review of the Task 1 fix, Minor)
    report, status = junit(pytester, SKIPPED_MODULE)

    done = guard("tests/integration", report, status)

    assert (status, done.returncode) == (5, 1)
    assert "every module of tests/integration skipped (pytest status 5)" in done.stderr
    assert "skip: test_tier: " in done.stderr


def test_a_narrowed_run_that_selects_nothing_is_not_a_skip(pytester: pytest.Pytester) -> None:
    # The gate's extra args (`-- -k <expr>`) may select no test of a tier: it says so (--narrowed), and pytest's status
    # 5 then means the args selected nothing there, not that nothing could run
    report, status = junit(pytester, CLEAN, "-k", "no_such_test")

    done = guard("tests/parity", report, status, "--narrowed")

    assert (status, done.returncode) == (5, 0), done.stderr


@pytest.mark.parametrize(
    ("args", "flags"),
    [(["--co"], []), (["--co"], ["--narrowed"]), (["-k", "no_such_test"], [])],
    ids=["collect only", "collect only, narrowed", "nothing selected, not narrowed"],
)
def test_a_run_that_ran_no_test_fails_the_gate(args: list[str], flags: list[str], pytester: pytest.Pytester) -> None:
    # A report with no test case is a tier where nothing ran, whatever pytest's status: collection only (status 0), a
    # PYTEST_ADDOPTS or plugin that emptied the run, a run the gate did not narrow (checkpoint 5, F1). Only a narrowed
    # run that pytest ended with status 5 (nothing selected) is let through, above.
    report, status = junit(pytester, CLEAN, *args)

    done = guard("tests/integration", report, status, *flags)

    assert done.returncode == 1, done.stdout
    assert done.stderr == (
        f"no_xfail: tests/integration: the report holds no test case: no test ran (pytest status {status})\n"
    )


def test_a_test_marked_xfail_that_passed_fails_the_gate(pytester: pytest.Pytester) -> None:
    # A non-strict xfail mark whose test passes (XPASS) is a passed test case in pytest's JUnit report, with no trace of
    # the mark: tests/conftest.py records it on the test case (a property named xpass), so the guard sees the mark
    # (review of Task 23, F2)
    pytester.makeconftest(CONFTEST.read_text())
    report, status = junit(pytester, XPASS)

    done = guard("tests/parity", report, status)

    assert (status, done.returncode) == (0, 1), done.stdout
    assert re.search(r"^no_xfail: tests/parity: xpass: test_tier\.test_marked: later$", done.stderr, re.M), done.stderr
    assert "1 of 2 tests expected to fail or skipped" in done.stderr


def test_a_missing_or_broken_report_fails_the_gate(tmp_path: Path) -> None:
    missing = guard("tests/parity", tmp_path / "none.xml", 0)
    (tmp_path / "broken.xml").write_text("<testsuites><testsuite>")
    broken = guard("tests/parity", tmp_path / "broken.xml", 0)

    for done in (missing, broken):
        assert done.returncode == 1 and done.stderr.startswith("no_xfail: tests/parity: cannot read the report "), (
            done.stderr
        )


def test_the_gate_runs_it_on_both_spark_tiers() -> None:
    # Each Spark tier writes its JUnit report into a folder the gate removes, and the guard reads it after the tier
    text = GATE.read_text()
    assert text.count('--junitxml="$GATE_WORK/junit-integration.xml"') == 1
    assert text.count('--junitxml="$SANDBOX_WORK/junit-parity.xml"') == 1
    assert len(re.findall(r'tools/no_xfail\.py" "\$tier" "\$report" "\$status" \\\n\s+\$\{narrowed\[@\]', text)) == 1
    # --narrowed only when the gate's extra args select tests (-k, -m: tests/unit/test_gate_remote.py)
    assert 'if selects_tests "$@"; then narrowed=(--narrowed); fi' in text


# ---------------------------------------------------------------- --ran-only: the Mac unit run (ruling CP5-2)


def test_ran_only_fails_a_run_that_ran_no_test(pytester: pytest.Pytester) -> None:
    # The gate's Mac unit run may skip tests, but it must have run one: collection only (an env file's or a stray
    # config file's --co) gives a report with no test case, status 0
    report, status = junit(pytester, CLEAN, "--co")

    done = guard("tests", report, status, "--ran-only")

    assert (status, done.returncode) == (0, 1), done.stdout
    assert done.stderr == "no_xfail: tests: the report holds no test that ran (pytest status 0)\n"


def test_ran_only_fails_a_run_whose_every_test_skipped(pytester: pytest.Pytester) -> None:
    report, status = junit(pytester, SKIPPED_MODULE)

    done = guard("tests", report, status, "--ran-only")

    assert done.returncode == 1 and "holds no test that ran" in done.stderr


def test_ran_only_lets_a_skip_through_when_a_test_ran(pytester: pytest.Pytester) -> None:
    report, status = junit(pytester, SKIP)

    done = guard("tests", report, status, "--ran-only")

    assert (status, done.returncode) == (0, 0), done.stderr
    assert done.stdout == "no_xfail: tests: 1 of 2 tests ran\n"
