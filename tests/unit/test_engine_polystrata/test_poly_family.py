"""A strata-poly build's family, as PolyStrata's own install writes it (the options arch and expert_profile, Task 32,
ruling R32-5). PolyStrata's terminal/setup.py at PS_REF installs Qwen4 with install_qwen4: its run config names the
family's architecture (line 13554, `"arch": fam["arch"]`: "qwen4exp" for the qwen4-gsq family, 1549), and the pack's
expert profile starts as the one the checkout ships (13505, `prepare_expert_profile(pack, fam.get("profile"))`, the
family's "expert-profile-qwen4.txt", 1552), which copies terminal/data/<profile> to <pack>/expert-profile.txt when the
pack has none (9012-9018). Without "arch", serve/server.py applies no model card sampling and, with neither a
shared-prefix nor a conversation cache on (spark-llm's run configs turn on neither), puts the effort at the start
(17315-17319, 18050-18051, 7229); without the profile, strata-poly finds the file --expert-profile names
missing and starts with no expert prior, its built-in Qwen4 profile included (engine/src/poly/engine.cpp
12150-12165). v1.0.0 has no such build: CyberTiel's run config stays the oracle's (test_start.py)."""

import json
from pathlib import Path

import pytest

from spark_llm.core.engine import Prepared
from spark_llm.errors import SparkLlmError
from spark_llm.schema import Build
from tests.unit.machine import Machine, registry
from tests.unit.test_engine_polystrata.helpers import (
    REF,
    STRATA,
    config_path,
    engine,
    home_machine,
    installed,
    model_dir,
    pack_dir,
    put,
    terminal,
)

BUILD = registry().resolve("qwen4", "polystrata")
SHARD = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
TABLE = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
PROFILE = "expert-profile-qwen4.txt"


# The files under the checkout's terminal/data/ a polystrata build's expert_profile names, each with the PS_REF at which
# it was checked to be there (the GitHub contents API at that commit: expert-profile-qwen4.txt, 113058 bytes, git blob
# 24e391bbebcb), and install_qwen4's run config to be what the options arch and expert_profile write (the module's
# docstring). The start copies the file from the checkout, so one moved or renamed upstream would fail only there, at
# the `cp` (rereview of Task 32 fix round 1, N5): the bump checks them first, as engine.toml's PS_REF comment says.
SHIPPED_PROFILES_CHECKED_AT = {"expert-profile-qwen4.txt": "12448999b7fa0197296f225e4db0bdead3cb8fa7"}


def test_every_shipped_expert_profile_was_checked_at_this_ps_ref() -> None:
    named = {
        str(build.options["expert_profile"])
        for build in registry().builds()
        if build.engine == "polystrata" and "expert_profile" in build.options
    }

    assert named == set(SHIPPED_PROFILES_CHECKED_AT), "a new expert_profile: check it is in terminal/data/ at PS_REF"
    moved = sorted(name for name, ref in SHIPPED_PROFILES_CHECKED_AT.items() if ref != REF)
    assert moved == [], "PS_REF moved: recheck terminal/data/<expert_profile> and install_qwen4's run config (N5)"


def test_the_qwen4_build_names_its_family_as_polystratas_setup_does() -> None:
    assert (BUILD.options["arch"], BUILD.options["expert_profile"]) == ("qwen4exp", PROFILE)


def ready(tmp_path: Path, *, profile_there: bool) -> tuple[Machine, Path, Path]:
    m = home_machine(tmp_path)
    installed(m, tmp_path, BUILD, without=("weights",))
    for name in (SHARD, TABLE):
        put(m, model_dir(tmp_path, BUILD) / name, b"gguf")
    pack = pack_dir(tmp_path, BUILD)
    if profile_there:
        put(m, pack / "expert-profile.txt", "0 1 2\n")
    return m, pack, terminal(tmp_path) / "data" / PROFILE


@pytest.mark.parametrize("profile_there", [False, True], ids=["seeded", "kept"])
def test_the_run_config_names_the_arch_and_the_pack_gets_the_shipped_profile_once(
    profile_there: bool, tmp_path: Path
) -> None:
    m, pack, shipped = ready(tmp_path, profile_there=profile_there)
    copy = ["cp", str(shipped), str(pack / "expert-profile.txt")]
    if not profile_there:
        m.commands.run_returns(copy, 0)

    engine(m).prepare(BUILD, Prepared("131072"))

    text = m.files.read_text(config_path(tmp_path, BUILD))
    config = json.loads(text)
    assert list(config) == ["exe", "args", "cwd", "tokenizer", "model_name", "arch", "log"]
    assert config["arch"] == "qwen4exp"
    assert config["args"][config["args"].index("--expert-profile") + 1] == f"{pack}/expert-profile.txt"
    runs = [run.argv for run in m.commands.runs]
    assert runs == ([] if profile_there else [copy])  # the engine keeps its own copy, which it updates as it routes


def test_cybertiels_run_config_has_neither(tmp_path: Path) -> None:
    cybertiel = registry().resolve("cybertiel", "polystrata")
    m = home_machine(tmp_path)
    installed(m, tmp_path, cybertiel)

    engine(m).prepare(cybertiel, Prepared("131072"))

    assert "arch" not in json.loads(m.files.read_text(config_path(tmp_path, cybertiel)))
    assert m.commands.runs == []


@pytest.mark.parametrize("option", ["arch", "expert_profile"])
@pytest.mark.parametrize("build", STRATA, ids=[build.model for build in STRATA])
def test_the_strata_engine_takes_neither(build: Build, option: str, tmp_path: Path) -> None:
    # the Strata engine's run config is PolyStrata's own interpreter's (run_config_script), which reads neither
    m = home_machine(tmp_path)
    given = build.model_copy(update={"options": {**build.options, option: "x"}})

    for hook in (engine(m).missing, engine(m).context, engine(m).need_gb):
        with pytest.raises(SparkLlmError) as raised:
            hook(given)
        assert str(raised.value) == (
            f"the polystrata build of {build.model} runs the Strata engine (engine_program strata), whose run config "
            f"PolyStrata writes: the option {option} is strata-poly's"
        )
