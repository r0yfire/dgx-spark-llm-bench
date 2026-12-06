"""Aider's model-settings matrix (aider-polyglot.sh model_settings, 93-133), shared by two tiers: every model, thinking
setting and effort, and the run-setting checks, each comparing the package (benchmarks.aider.settings, the model
files' `aider` tables) with what the oracle's own function writes and says. The unit tier runs it against the first
bash on PATH=/usr/bin:/bin (the Mac's /bin/bash 3.2 in the gate) with the oracle's `set -u` turned off, since 3.2 calls
an empty array unbound; the integration tier (tests/integration/test_aider_settings_bash.py) against /bin/bash on the
Spark, the oracle's bash 5.2, with its `set -u` left on, as the oracle runs (checkpoint 5, F8)."""

import itertools
import subprocess
from pathlib import Path

from spark_llm.benchmarks.aider.settings import Refused, check_run_settings, model_settings
from tests.unit.machine import registry
from tests.unit.oracle_shell import ORACLE

AIDER_ORACLE = ORACLE / "aider-polyglot.sh"
PARSER = '\ncase "${1:-}" in\n'
SCRIPT = "/checkout/aider-polyglot.sh"  # what the package names where the oracle prints $0
ERROR = "\x1b[1;31merror:\x1b[0m "  # aider-polyglot.sh's die
MODELS = ("flashnext-abl", "qwen27b", "cybertiel-q8", "inkling2mini-heretic", "deepseek41")
EFFORTS = ("", "low", "medium", "xhigh", "none", "minimal", "high", "max", "0", "0.5", "0.99", "0.999", "1", "Medium")
CASES = list(itertools.product(MODELS, ("on", "off"), EFFORTS))
RUN_SETTINGS = [
    {"AIDER_THINKING": "maybe"},
    {"AIDER_MAX_TOKENS": "0"},
    {"AIDER_MAX_TOKENS": "16k"},
    {"AIDER_MAX_TOKENS": "16384", "AIDER_EDIT_FORMAT": "whole"},
    {"AIDER_THINKING": "off", "AIDER_MAX_TOKENS": "x"},  # the order of the checks: thinking, tokens, effort
    {"AIDER_THINKING": "maybe", "AIDER_MAX_TOKENS": "x"},
]


def oracle_model_settings(
    tmp_path: Path, model: str, served: str, env: dict[str, str], *, bash: str, set_u: bool
) -> tuple[int, str, str]:
    """The oracle's model_settings, run by `bash` on its own definitions (aider-polyglot.sh up to its argument parser,
    with its `set -euo pipefail`; `set +u` after it unless `set_u`): status, the file it wrote, its stderr with its own
    path ($0) as the package's SCRIPT."""
    text = AIDER_ORACLE.read_text()
    script = tmp_path / "aider-polyglot.sh"
    tail = "" if set_u else "\nset +u"
    script.write_text(text[: text.rindex(PARSER)] + f'{tail}\nmodel_settings "$M" "$S" "$OUT"\n')
    out = tmp_path / "settings.yml"
    done = subprocess.run(
        [bash, str(script)],
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "M": model, "S": served, "OUT": str(out), **env},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    written = out.read_text() if out.exists() else ""
    return done.returncode, written, done.stderr.replace(str(script), SCRIPT)


def check_model_settings(model: str, thinking: str, effort: str, tmp_path: Path, *, bash: str, set_u: bool) -> None:
    """One cell of the matrix: the package's YAML is the oracle's byte for byte, or both refuse with the same message
    and status 1."""
    env = {"AIDER_THINKING": thinking, "AIDER_EFFORT": effort}
    status, written, stderr = oracle_model_settings(tmp_path, model, "Served-Name", env, bash=bash, set_u=set_u)
    found = registry().models[model]

    try:
        check_run_settings(thinking=thinking, effort=effort, max_tokens="32768")
        ours = model_settings(
            found.aider, model, "Served-Name", thinking=thinking, effort=effort, max_tokens="32768",
            edit_format="diff", where=f"model_settings in {SCRIPT}",
        )  # fmt: skip
    except Refused as refused:
        assert (status, stderr) == (1, f"{ERROR}{refused}\n"), (status, stderr, str(refused))
        return
    assert (status, stderr) == (0, ""), (status, stderr)  # a shared module: no assertion rewriting, so say what
    assert ours == written, (ours, written)


def check_run_settings_case(env: dict[str, str], tmp_path: Path, *, bash: str, set_u: bool) -> None:
    """The run-setting checks (thinking, max tokens, edit format) as the oracle makes them, in its order."""
    status, written, stderr = oracle_model_settings(tmp_path, "flashnext-abl", "S", env, bash=bash, set_u=set_u)
    thinking, max_tokens = env.get("AIDER_THINKING", "on"), env.get("AIDER_MAX_TOKENS", "32768")

    try:
        check_run_settings(thinking=thinking, effort="", max_tokens=max_tokens)
        ours = model_settings(
            registry().models["flashnext-abl"].aider, "flashnext-abl", "S", thinking=thinking, effort="",
            max_tokens=max_tokens, edit_format=env.get("AIDER_EDIT_FORMAT", "diff"),
            where=f"model_settings in {SCRIPT}",
        )  # fmt: skip
    except Refused as refused:
        assert (status, stderr) == (1, f"{ERROR}{refused}\n"), (status, stderr, str(refused))
        return
    assert (status, ours) == (0, written), (status, stderr, ours, written)
