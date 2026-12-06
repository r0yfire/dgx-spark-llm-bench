"""Aider's model-settings matrix (tests/unit/aider_settings_cases.py) run against /bin/bash: on the Spark, where the
gate runs this tier, the oracle's bash 5.2 with GNU userland, and with the oracle's own `set -u` left on, where the
unit tier only ever runs the Mac's 3.2 with it off (checkpoint 5, F8). Every model, thinking setting and effort, and
the run-setting checks: the package's YAML is the oracle's byte for byte, or both refuse alike. Each case works in its
own temporary folder and reads nothing else."""

from pathlib import Path

import pytest

from tests.unit import aider_settings_cases as cases

BASH = "/bin/bash"


@pytest.mark.parametrize(("model", "thinking", "effort"), cases.CASES)
def test_model_settings_are_what_this_bashs_oracle_writes(
    model: str, thinking: str, effort: str, tmp_path: Path
) -> None:
    cases.check_model_settings(model, thinking, effort, tmp_path, bash=BASH, set_u=True)


@pytest.mark.parametrize("env", cases.RUN_SETTINGS)
def test_the_run_settings_are_checked_as_this_bashs_oracle_checks_them(env: dict[str, str], tmp_path: Path) -> None:
    cases.check_run_settings_case(env, tmp_path, bash=BASH, set_u=True)
