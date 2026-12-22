"""The Lifecycle's install (spark-llm.sh install_model 285-305), in the oracle's order."""

from pathlib import Path

import pytest

from spark_llm.core.lifecycle import Lifecycle
from tests.unit.machine import machine
from tests.unit.test_lifecycle.helpers import (
    BUILDS,
    SpyLock,
    oracle_steps,
    spies,
)

# ---------------------------------------------------------------- install


@pytest.mark.parametrize("variant", [{}, {"VLLM_SPEC": '{"method":"dflash","num_speculative_tokens":8}'}],
                         ids=["default", "dflash"])  # fmt: skip
@pytest.mark.parametrize(("model", "engine"), BUILDS)
def test_install_order_matches_oracle(
    model: str, engine: str, variant: dict[str, str], steps: list[str], tmp_path: Path
) -> None:
    m = machine(variant)

    Lifecycle(m.ctx, spies(m, steps), lock=SpyLock(steps)).install(model, engine)
    status, _, oracle = oracle_steps(f"install_model {model} {engine}", tmp_path, variant)

    assert status == 0
    lock = steps.index("lock")
    assert steps[lock - 1] == "preflight"  # the oracle made the state folder in preflight's make_dirs
    assert [step for step in steps if step != "lock"] == oracle
    assert m.console.texts("say")[-1] == f"Installed {model} ({engine})"


def test_install_says_each_extra_download(steps: list[str]) -> None:
    m = machine({"VLLM_SPEC": "dflash"})

    Lifecycle(m.ctx, spies(m, steps)).install("qwen27b", "vllm")

    assert m.console.texts("say") == [
        "Downloading the DFlash2 drafter (z-lab/Qwen3.8-27B-DFlash2)",
        "Installed qwen27b (vllm)",
    ]
