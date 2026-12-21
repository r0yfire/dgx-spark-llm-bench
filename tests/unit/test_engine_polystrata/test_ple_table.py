"""A strata-poly build whose PLE n-gram table is a GGUF of its own (the option ple_table, Task 32). ISTA-DASLab's
GSQ-RCO Qwen4 sets publish each size's first shard only and the table once, under ngram/; PolyStrata's own setup links
the table beside shard 1 under the shard 2 name (terminal/setup.py at PS_REF: QWEN4_FAMILIES, shard2_file). The engine
passes it to strata-poly with --ple-gguf instead (engine/src/poly/main.cpp at PS_REF), which then reads the split
without its last shard (engine/src/poly/runtime.hpp: Shards, allow_missing_tail). v1.0.0 has no such build, so these
tests say what the package does on their own terms."""

import json
import locale
from pathlib import Path

import pytest

from spark_llm.core.engine import Prepared
from spark_llm.errors import SparkLlmError
from spark_llm.schema import Build
from tests.unit.machine import Machine, registry
from tests.unit.test_engine_polystrata.helpers import (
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
# A table whose name sorts before the shard's in every collation (byte order included), and one that sorts after
FIRST_TABLE = "Ngram-table/Qwen4-35B-A3B-ngram-Q8_0.gguf"
LOCALES = ["C", "en_US.UTF-8"]


def with_table(build: Build, table: str) -> Build:
    return build.model_copy(update={"options": {**build.options, "ple_table": table}})


def weights(m: Machine, tmp_path: Path, build: Build, names: list[str]) -> None:
    for name in names:
        put(m, model_dir(tmp_path, build) / name, b"gguf")


def test_a_build_downloads_the_table_it_reads() -> None:
    # the Qwen4 GSQ-RCO build: IQ3_XXS, PolyStrata's recommended size (setup.py's `rec`), and the Q8_0 table its setup
    # places beside it
    assert {name: BUILD.options[name] for name in ("engine_program", "ple_table")} == {
        "engine_program": "poly",
        "ple_table": TABLE,
    }
    assert BUILD.include == [SHARD, TABLE]
    for build in registry().builds():
        if "ple_table" in build.options:
            assert build.engine == "polystrata" and build.options["engine_program"] == "poly"
            assert build.options["ple_table"] in build.include


@pytest.mark.parametrize("collation", LOCALES)
@pytest.mark.parametrize("table", [TABLE, FIRST_TABLE], ids=["ngram", "sorts-first"])
def test_the_first_gguf_is_the_models_never_its_table(table: str, collation: str, tmp_path: Path) -> None:
    locale.setlocale(locale.LC_COLLATE, collation)
    build = with_table(BUILD, table)
    m = home_machine(tmp_path)
    weights(m, tmp_path, build, [SHARD, table])

    assert engine(m).first(build) == model_dir(tmp_path, build) / SHARD
    weights_only_table = home_machine(tmp_path / "table-only")
    weights(weights_only_table, tmp_path / "table-only", build, [table])
    assert engine(weights_only_table).first(build) is None


MISSING = {
    "installed": ([SHARD, TABLE], []),
    "no table": ([SHARD], [f"GGUF PLE table {TABLE}"]),
    "no shard": ([TABLE], ["GGUF weights ({folder})"]),
    "empty table": ([SHARD], [f"GGUF PLE table {TABLE}"]),
}


@pytest.mark.parametrize("case", list(MISSING))
def test_missing_names_the_table_never_the_shard_it_stands_for(case: str, tmp_path: Path) -> None:
    # the split's last shard (00002-of-00002) is never downloaded: the table is read in its place
    names, expected = MISSING[case]
    m = home_machine(tmp_path)
    installed(m, tmp_path, BUILD, without=("weights",))
    weights(m, tmp_path, BUILD, names)
    if case == "empty table":
        put(m, model_dir(tmp_path, BUILD) / TABLE, b"")

    folder = model_dir(tmp_path, BUILD)
    assert engine(m).missing(BUILD) == [line.format(folder=folder) for line in expected]


@pytest.mark.parametrize("tokenizer", [True, False], ids=["tokenizer-there", "tokenizer-exported"])
def test_the_run_config_passes_the_table_to_strata_poly(tokenizer: bool, tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    installed(m, tmp_path, BUILD, without=("weights",) if tokenizer else ("weights", "pack"))
    weights(m, tmp_path, BUILD, [SHARD, TABLE])
    folder, pack = model_dir(tmp_path, BUILD), pack_dir(tmp_path, BUILD)
    exporter = [".venv/bin/python", "tools/strata_tokenizer.py", "--gguf", str(folder / SHARD), "--out", str(pack)]
    m.commands.run_returns(exporter, 0, cwd=terminal(tmp_path))

    prepared = engine(m).prepare(BUILD, Prepared("131072"))

    config = json.loads(m.files.read_text(config_path(tmp_path, BUILD)))
    assert prepared == Prepared("131072", config=config_path(tmp_path, BUILD))
    assert config["args"] == [
        "--model", str(folder / SHARD), "--ple-gguf", str(folder / TABLE), "--max-context", "131072",
        "--expert-profile", f"{pack}/expert-profile.txt", "--prompt-batch", "2048",
    ]  # fmt: skip
    seeded = ["cp", str(terminal(tmp_path) / "data" / "expert-profile-qwen4.txt"), f"{pack}/expert-profile.txt"]
    assert [run.argv for run in m.commands.runs] == [*([] if tokenizer else [exporter]), seeded]  # test_poly_family


def test_a_build_without_a_table_passes_none(tmp_path: Path) -> None:
    cybertiel = registry().resolve("cybertiel", "polystrata")
    m = home_machine(tmp_path)
    installed(m, tmp_path, cybertiel)

    engine(m).prepare(cybertiel, Prepared("131072"))

    assert "--ple-gguf" not in json.loads(m.files.read_text(config_path(tmp_path, cybertiel)))["args"]


@pytest.mark.parametrize("build", STRATA, ids=[build.model for build in STRATA])
def test_the_strata_engine_takes_no_table(build: Build, tmp_path: Path) -> None:
    # the Strata engine reads its table from a shard (ple_shard); a ple_table there would be ignored, so it is refused
    m = home_machine(tmp_path)
    tabled = with_table(build, TABLE)

    for hook in (engine(m).missing, engine(m).context, engine(m).need_gb):
        with pytest.raises(SparkLlmError) as raised:
            hook(tabled)
        assert str(raised.value) == (
            f"the polystrata build of {build.model} runs the Strata engine (engine_program strata), which reads its "
            "PLE table from a shard (ple_shard): the option ple_table is strata-poly's"
        )
