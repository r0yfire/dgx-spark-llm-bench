"""Strata's per-model facts come from its builds (checkpoint 4, F5): the pack's drafter settings and expert profile
(st_pack 701-706), the run config's `--eos`, `--dspark-conf` and `--experts` (st_json 728-729) and the model the CTX
message names (start_model 1526) are build options, declared in engines/strata/engine.toml and set in the model file;
engine.py holds none of them. The oracle-comparison tests (test_install, test_start) show the model file's values give
the oracle's bytes; these show the values are the build's."""

import inspect
from pathlib import Path

import pytest

from spark_llm.engines.strata import engine as module
from spark_llm.errors import SparkLlmError
from spark_llm.schema import Build
from tests.unit.test_engine_strata.helpers import BUILDS, IDS, SPEC, engine, home_machine, pack_dir, st_py, st_src

# What the Bash tool has for DeepSeek-V4.1-Flash's ISTA-DAS sets (spark-llm.sh 704, 706, 728-729, 1526).
PER_MODEL: dict[str, object] = {
    "drafter_args": ["--dspark-noise-token", "128799", "--dspark-markov-rank", "256"],
    "expert_profile": "data/dsv41/profile-2.00.bin",
    "eos_token": "1",
    "dspark_conf": "0.65",
    "routed_experts": "6",
    "model_title": "DeepSeek-V4.1-Flash",
}
OTHER: dict[str, object] = {
    "drafter_args": ["--dspark-noise-token", "7", "--x", "a b"],
    "expert_profile": "data/other/profile-3.00.bin",
    "eos_token": "2",
    "dspark_conf": "0.5",
    "routed_experts": "8",
    "model_title": "Another-Model",
}


def with_options(build: Build, options: dict[str, object]) -> Build:
    return build.model_copy(update={"options": {**build.options, **options}})


def test_the_engine_declares_each_as_a_required_option() -> None:
    declared = {option.name: option for option in SPEC.options}

    assert {name: (declared[name].type, declared[name].required) for name in PER_MODEL} == {
        "drafter_args": ("list", True),
        "expert_profile": ("str", True),
        "eos_token": ("str", True),
        "dspark_conf": ("str", True),
        "routed_experts": ("str", True),
        "model_title": ("str", True),
    }


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_every_build_of_the_model_file_sets_the_bash_tools_values(build: Build) -> None:
    assert {name: build.options[name] for name in PER_MODEL} == PER_MODEL


@pytest.mark.parametrize(
    "literal",
    ["128799", "markov-rank", "profile-2.00", "DeepSeek-V4.1-Flash reads", '"--eos", "1"', '"--dspark-conf", "0.65"',
     '"--experts", "6"'],
)  # fmt: skip
def test_engine_code_holds_none_of_them(literal: str) -> None:
    assert literal not in inspect.getsource(module)


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_the_ctx_message_names_the_builds_model(build: Build, tmp_path: Path) -> None:
    m = home_machine(tmp_path, {"CTX": "abc"})

    with pytest.raises(SparkLlmError, match=r"^CTX=abc: Another-Model reads at most 1048576 tokens$"):
        engine(m).context(with_options(build, OTHER))


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_the_run_config_takes_the_builds_eos_drafter_floor_and_experts(build: Build, tmp_path: Path) -> None:
    m = home_machine(tmp_path)

    script = engine(m).run_config_script(with_options(build, OTHER)).script

    assert (
        '"--eos", "2", "--vision", "off", "--dspark", "auto", "--dspark-conf", "0.5",\n'
        '                 "--prefill-chunk", "16384", "--experts", "8"]'
    ) in script


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_the_pack_takes_the_builds_drafter_settings_and_expert_profile(build: Build, tmp_path: Path) -> None:
    m = home_machine(tmp_path, dry_run=True)
    planted = with_options(build, OTHER)

    engine(m)._pack(planted)

    pack, src = pack_dir(tmp_path, build), st_src(tmp_path)
    lines = m.console.texts("info")
    packer = next(line for line in lines if "pack_gguf.py" in line)
    assert packer.startswith(f"+ env -C {src} {st_py(tmp_path)} tools/dsv41/pack_gguf.py ")
    assert packer.endswith(f" --dspark-noise-token 7 --x a b --out {pack}")
    assert f"+ cp {src}/data/other/profile-3.00.bin {pack}/expert-profile.bin" in lines
