"""Aider's model settings (aider-polyglot.sh model_settings, 93-133): each model's recommended sampling and its chat
template's thinking switches, now in the model files (Model.aider; Task 5 pattern table, its open row), checked
against the oracle's own function for every model, thinking setting and effort."""

import itertools
import re
import subprocess
from pathlib import Path

import pytest

from spark_llm.benchmarks.aider import settings
from spark_llm.benchmarks.aider.settings import Refused, check_run_settings, model_settings
from tests.unit.machine import registry
from tests.unit.oracle_shell import ORACLE

AIDER_ORACLE = ORACLE / "aider-polyglot.sh"
PARSER = '\ncase "${1:-}" in\n'
SCRIPT = "/checkout/aider-polyglot.sh"  # what the package names where the oracle prints $0
EFFORTS = ("", "low", "medium", "xhigh", "none", "minimal", "high", "max", "0", "0.5", "0.99", "0.999", "1", "Medium")


def oracle_model_settings(tmp_path: Path, model: str, served: str, env: dict[str, str]) -> tuple[int, str, str]:
    """The oracle's model_settings, run by bash on its own definitions (aider-polyglot.sh up to its argument parser,
    `set -u` off for the Mac's bash 3.2, which calls an empty array unbound): status, the file it wrote, its stderr
    with its own path ($0) as the package's SCRIPT."""
    text = AIDER_ORACLE.read_text()
    script = tmp_path / "aider-polyglot.sh"
    script.write_text(text[: text.rindex(PARSER)] + '\nset +u\nmodel_settings "$M" "$S" "$OUT"\n')
    out = tmp_path / "settings.yml"
    done = subprocess.run(
        ["bash", str(script)],
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "M": model, "S": served, "OUT": str(out), **env},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    written = out.read_text() if out.exists() else ""
    return done.returncode, written, done.stderr.replace(str(script), SCRIPT)


CASES = [
    (model, thinking, effort)
    for model, thinking, effort in itertools.product(
        ("flashnext-abl", "qwen27b", "cybertiel-q8", "inkling2mini-heretic", "deepseek41"), ("on", "off"), EFFORTS
    )
]


@pytest.mark.parametrize(("model", "thinking", "effort"), CASES)
def test_model_settings_are_the_oracles(model: str, thinking: str, effort: str, tmp_path: Path) -> None:
    env = {"AIDER_THINKING": thinking, "AIDER_EFFORT": effort}
    status, written, stderr = oracle_model_settings(tmp_path, model, "Served-Name", env)
    found = registry().models[model]

    try:
        check_run_settings(thinking=thinking, effort=effort, max_tokens="32768")
        ours = model_settings(
            found.aider, model, "Served-Name", thinking=thinking, effort=effort, max_tokens="32768",
            edit_format="diff", where=f"model_settings in {SCRIPT}",
        )  # fmt: skip
    except Refused as refused:
        assert status == 1 and stderr == f"\x1b[1;31merror:\x1b[0m {refused}\n"
        return
    assert (status, stderr) == (0, "")
    assert ours == written


@pytest.mark.parametrize(
    "env",
    [
        {"AIDER_THINKING": "maybe"},
        {"AIDER_MAX_TOKENS": "0"},
        {"AIDER_MAX_TOKENS": "16k"},
        {"AIDER_MAX_TOKENS": "16384", "AIDER_EDIT_FORMAT": "whole"},
        {"AIDER_THINKING": "off", "AIDER_MAX_TOKENS": "x"},  # the order of the checks: thinking, tokens, effort
        {"AIDER_THINKING": "maybe", "AIDER_MAX_TOKENS": "x"},
    ],
)
def test_the_run_settings_are_checked_as_the_oracle_checks_them(env: dict[str, str], tmp_path: Path) -> None:
    status, written, stderr = oracle_model_settings(tmp_path, "flashnext-abl", "S", env)
    thinking, max_tokens = env.get("AIDER_THINKING", "on"), env.get("AIDER_MAX_TOKENS", "32768")

    try:
        check_run_settings(thinking=thinking, effort="", max_tokens=max_tokens)
        ours = model_settings(
            registry().models["flashnext-abl"].aider, "flashnext-abl", "S", thinking=thinking, effort="",
            max_tokens=max_tokens, edit_format=env.get("AIDER_EDIT_FORMAT", "diff"),
            where=f"model_settings in {SCRIPT}",
        )  # fmt: skip
    except Refused as refused:
        assert (status, stderr) == (1, f"\x1b[1;31merror:\x1b[0m {refused}\n")
        return
    assert (status, ours) == (0, written)


def test_effort_requires_thinking_on() -> None:
    # model_settings 97: an effort is the effort of thinking, so it needs thinking on, whatever the model
    for thinking in ("off",):
        with pytest.raises(Refused, match=r"^AIDER_EFFORT sets the effort of thinking: it needs AIDER_THINKING=on$"):
            check_run_settings(thinking=thinking, effort="medium", max_tokens="32768")
    check_run_settings(thinking="on", effort="medium", max_tokens="32768")
    check_run_settings(thinking="off", effort="", max_tokens="32768")


def test_every_model_but_deepseeks_has_aider_settings_and_no_model_name_is_in_the_code() -> None:
    # The oracle's patterns (qwen27b*|flashnext*, inkling*, cybertiel*, and the `*) die` the DeepSeek models meet) are
    # now each model's own field; the settings module names none
    have = sorted(model for model, found in registry().models.items() if found.aider is not None)
    assert have == sorted(set(registry().models) - {"deepseek41", "deepseek41-abl"})
    names = {name for model in registry().models.values() for name in (model.id, *model.aliases)}
    source = Path(settings.__file__).read_text()
    assert not [name for name in names if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", source, re.IGNORECASE)]
