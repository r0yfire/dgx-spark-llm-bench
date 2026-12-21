"""Aider's model settings (aider-polyglot.sh model_settings, 93-133): each model's recommended sampling and its chat
template's thinking switches, now in the model files (Model.aider; Task 5 pattern table, its open row), checked
against the oracle's own function for every model, thinking setting and effort (tests/unit/aider_settings_cases.py,
which the integration tier runs again on the Spark's bash 5.2 with the oracle's set -u on). Here the first bash on
PATH=/usr/bin:/bin, the Mac's 3.2, with set -u off: 3.2 calls an empty array unbound."""

import re
from pathlib import Path

import pytest

from spark_llm.benchmarks.aider import settings
from spark_llm.benchmarks.aider.settings import Refused, check_run_settings
from spark_llm.schema import Model
from tests.unit import aider_settings_cases as cases
from tests.unit.machine import registry

BASH = "bash"  # found on PATH=/usr/bin:/bin: /bin/bash


@pytest.mark.parametrize(("model", "thinking", "effort"), cases.CASES)
def test_model_settings_are_the_oracles(model: str, thinking: str, effort: str, tmp_path: Path) -> None:
    cases.check_model_settings(model, thinking, effort, tmp_path, bash=BASH, set_u=False)


@pytest.mark.parametrize("env", cases.RUN_SETTINGS)
def test_the_run_settings_are_checked_as_the_oracle_checks_them(env: dict[str, str], tmp_path: Path) -> None:
    cases.check_run_settings_case(env, tmp_path, bash=BASH, set_u=False)


def test_effort_requires_thinking_on() -> None:
    # model_settings 97: an effort is the effort of thinking, so it needs thinking on, whatever the model
    for thinking in ("off",):
        with pytest.raises(Refused, match=r"^AIDER_EFFORT sets the effort of thinking: it needs AIDER_THINKING=on$"):
            check_run_settings(thinking=thinking, effort="medium", max_tokens="32768")
    check_run_settings(thinking="on", effort="medium", max_tokens="32768")
    check_run_settings(thinking="off", effort="", max_tokens="32768")


def test_every_model_but_deepseeks_has_aider_settings_and_no_model_name_is_in_the_code() -> None:
    # The oracle's patterns (qwen27b*|flashnext*, inkling*, cybertiel*, and the `*) die` the DeepSeek models meet) are
    # now each model's own field; the settings module names none. DeepSeek-V4.1-Flash-1214 (added since, Task 32) has
    # none either, as 1017's sets
    have = sorted(model for model, found in registry().models.items() if found.aider is not None)
    assert have == sorted(set(registry().models) - {"deepseek41", "deepseek41-abl", "deepseek41-1214"})
    names = {name for model in registry().models.values() for name in (model.id, *model.aliases)}
    source = Path(settings.__file__).read_text()
    assert not [name for name in names if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", source, re.IGNORECASE)]


def disagreement(model: Model) -> str | None:
    """Where the model's Cybench sampling (cybench_temperature, cybench_extra) and its Aider sampling (the `aider`
    table's temperature, top_p and extra_body) differ, when both are set; None when they agree or one is not set."""
    if model.aider is None or model.cybench_temperature is None:
        return None
    aider = model.aider
    ours = (aider.temperature, {**({"top_p": aider.top_p} if aider.top_p is not None else {}), **aider.extra_body})
    theirs = (model.cybench_temperature, model.cybench_extra)
    return None if ours == theirs else f"{model.id}: Aider {ours} but Cybench {theirs}"


def test_each_models_cybench_and_aider_sampling_agree() -> None:
    # Each model file writes its recommended sampling twice, for Cybench and for Aider, in two shapes; the oracle gives
    # both benchmarks the same sampling ("the same as spark-llm.sh's Cybench runs", aider-polyglot.sh 98), so a typo in
    # one table must not change one benchmark's sampling alone (checkpoint 5, F3)
    models = registry().models.values()

    assert [found for model in models if (found := disagreement(model)) is not None] == []
    assert sorted(m.id for m in models if m.aider is not None) == sorted(
        m.id for m in models if m.aider is not None and m.cybench_temperature is not None
    )  # every model Aider runs is one Cybench runs, so each is checked
    flashnext = registry().models["flashnext"]
    assert flashnext.aider is not None
    typo = flashnext.model_copy(update={"aider": flashnext.aider.model_copy(update={"extra_body": {"top_k": 2}})})
    assert disagreement(typo) == (
        "flashnext: Aider (0.6, {'top_p': 0.95, 'top_k': 2}) but Cybench (0.6, {'top_k': 20, 'top_p': 0.95})"
    )
