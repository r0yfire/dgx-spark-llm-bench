"""The test tiers come from the folders: tests/integration, tests/parity and tests/spark mark their tests, a tier
marker anywhere else is an error, and so is a marker that is not registered.

Each test builds a small project from this repository's own pyproject.toml and tests/conftest.py.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

PASSING = "def test_it():\n    pass\n"

TIERS = {
    "unit/test_u.py": PASSING,
    "drift/test_d.py": PASSING,
    "integration/test_i.py": PASSING,
    "parity/proxy_test.py": PASSING,
    "spark/test_s.py": PASSING,
}


def project(pytester: pytest.Pytester, files: dict[str, str]) -> None:
    pytester.makepyprojecttoml((ROOT / "pyproject.toml").read_text())
    for name, body in {"conftest.py": (ROOT / "tests" / "conftest.py").read_text(), **files}.items():
        path = pytester.path / "tests" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)


def collected(pytester: pytest.Pytester, *args: str) -> list[str]:
    result = pytester.runpytest("--collect-only", "-q", *args)
    return sorted(line for line in result.outlines if "::" in line)


def test_tier_folders_mark_their_tests(pytester: pytest.Pytester) -> None:
    project(pytester, TIERS)
    assert collected(pytester, "-m", "integration") == ["tests/integration/test_i.py::test_it"]
    assert collected(pytester, "-m", "parity") == ["tests/parity/proxy_test.py::test_it"]
    assert collected(pytester, "-m", "spark") == ["tests/spark/test_s.py::test_it"]
    assert collected(pytester) == [  # the default leaves out only the spark tier
        "tests/drift/test_d.py::test_it",
        "tests/integration/test_i.py::test_it",
        "tests/parity/proxy_test.py::test_it",
        "tests/unit/test_u.py::test_it",
    ]


def test_spark_marker_skips_without_env(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPARK_LLM_SPARK_TESTS", raising=False)
    project(pytester, {"spark/test_s.py": PASSING})
    pytester.runpytest("-m", "spark").assert_outcomes(skipped=1)


def test_spark_marker_runs_with_env(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARK_LLM_SPARK_TESTS", "1")
    project(pytester, {"spark/test_s.py": PASSING})
    pytester.runpytest("-m", "spark").assert_outcomes(passed=1)


@pytest.mark.parametrize("marker", ["integration", "parity", "spark"])
def test_tier_marker_outside_its_folder_is_an_error(pytester: pytest.Pytester, marker: str) -> None:
    project(pytester, {"unit/test_u.py": f"import pytest\n\n@pytest.mark.{marker}\n{PASSING}"})
    result = pytester.runpytest("-m", marker)
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines([f"*tests/unit/test_u.py::test_it is marked {marker} outside tests/{marker}/*"])


def test_misspelled_marker_is_an_error(pytester: pytest.Pytester) -> None:
    project(pytester, {"integration/test_i.py": f"import pytest\n\n@pytest.mark.integraton\n{PASSING}"})
    result = pytester.runpytest()
    assert result.ret == pytest.ExitCode.INTERRUPTED
    result.stdout.fnmatch_lines(["*'integraton' not found in `markers` configuration option*"])
