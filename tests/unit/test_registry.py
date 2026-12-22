"""The registry: the packaged model and engine files, loaded and checked, against the oracle's MODELS table.

The oracle comparisons cover the oracle's own models, builds and engines (tests/unit/oracle_shell.py), so a new model
file or engine folder does not fail them.
"""

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

import spark_llm
from spark_llm.errors import SparkLlmError
from spark_llm.registry import Registry, RegistryError
from tests.unit.oracle_shell import call, oracle_builds, oracle_calls, oracle_engines, oracle_models, oracle_rows

PACKAGE = Path(spark_llm.__file__).resolve().parent


@pytest.fixture(scope="module")
def registry() -> Registry:
    return Registry.load()


def test_nineteen_builds_in_oracle_order(registry: Registry) -> None:
    # The oracle's nineteen (model, engine) rows, in the registry in the same order (other builds may come between).
    keys = {(row[0], row[1]) for row in oracle_rows()}
    builds = [(build.model, build.engine) for build in registry.builds() if (build.model, build.engine) in keys]

    assert len(builds) == 19
    assert builds == [(row[0], row[1]) for row in oracle_rows()]


# The builds the oracle downloads at their repo's head (its rows without @revision): the package pins them (Task 24)
PINNED_HERE = {
    ("qwen27b-abl", "tensorfold"), ("qwen27b-abl", "vllm"), ("cybertiel", "polystrata"), ("cybertiel", "llamacpp"),
    ("cybertiel-q8", "polystrata"), ("cybertiel-q8", "llamacpp"), ("flashnext-abl", "polystrata"),
    ("flashnext-abl", "llamacpp"),
}  # fmt: skip


def test_every_build_field_matches_oracle_row(registry: Registry) -> None:
    # key|engine|title|HF repo[@revision]|--include patterns, "," between them|folder under models/|served name; a
    # revision the oracle's row lacks only on the builds the package pins beyond it
    for build, row in zip(oracle_builds(registry), oracle_rows(), strict=True):
        pinned_here = (build.model, build.engine) in PINNED_HERE
        spec = build.repo if build.revision is None or pinned_here else f"{build.repo}@{build.revision}"
        ours = [build.model, build.engine, build.title, spec, ",".join(build.include), build.folder, build.served]
        assert ours == list(row)


def test_revisions_split_at_the_at_sign(registry: Registry) -> None:
    builds = registry.builds()

    assert all("@" not in build.repo for build in builds)
    assert all(build.include == [p for p in build.include if p] for build in builds)  # no empty pattern
    # the design's eight builds the oracle leaves unpinned, each pinned here (Task 24), and no build left unpinned
    assert {(row[0], row[1]) for row in oracle_rows() if "@" not in row[3]} == PINNED_HERE
    assert all(build.revision is not None for build in builds)


def test_resolve_unknown_model(registry: Registry) -> None:
    names = ["x", "", "qwen27", "QWEN", "tiel-q4"]

    answers = oracle_calls([call("norm", name) for name in names])  # the oracle's own message (its line 221)

    for name, answer in zip(names, answers, strict=True):
        with pytest.raises(SparkLlmError) as error:
            registry.resolve(name)
        assert error.value.exit_code == 1
        assert answer == (1, f"error: {error.value}")
    assert answers[0] == (1, "error: unknown model 'x' (see --list)")


def test_resolve_wrong_engine(registry: Registry) -> None:
    with pytest.raises(SparkLlmError) as error:
        registry.resolve("flashnext-abl", "vllm")

    assert str(error.value) == (
        "flashnext-abl does not run on 'vllm' "
        "(it runs on: polystrata llamacpp tensorfold velogb10 vllm-flash vllm-myllmbox)"
    )
    assert error.value.exit_code == 1


def test_aliases(registry: Registry) -> None:
    assert registry.resolve("qwen") == registry.resolve("qwen27b-abl")
    assert registry.resolve("tiel") == registry.resolve("cybertiel") == registry.resolve("cybertiel-q4")
    assert registry.resolve("tiel-q8") == registry.resolve("cybertiel-q8")
    assert registry.resolve("tiel", "llamacpp").model == "cybertiel"
    with pytest.raises(SparkLlmError, match=r"^cybertiel does not run on 'vllm' "):
        registry.resolve("tiel", "vllm")


def test_aliases_are_the_oracles(registry: Registry) -> None:
    models = [registry.models[key] for key in oracle_models()]
    aliases = {alias: model.id for model in models for alias in model.aliases}
    names = [*aliases, *oracle_models()]

    answers = oracle_calls([call("norm", name) for name in names])

    assert answers == [(0, aliases.get(name, name)) for name in names]


def test_resolve_takes_the_first_build_without_an_engine(registry: Registry) -> None:
    for model in registry.models.values():
        assert registry.resolve(model.id) == model.builds[0]
        assert registry.resolve(model.id, "") == model.builds[0]
        for build in model.builds:
            assert registry.resolve(model.id, build.engine) == build


def test_resolve_matches_engine_for(registry: Registry) -> None:
    pairs = [(model, engine) for model in oracle_models() for engine in ["", *oracle_engines(), "nope"]]

    answers = oracle_calls([call("engine_for", model, engine) for model, engine in pairs])

    for (model, engine), (status, output) in zip(pairs, answers, strict=True):
        if status == 0:
            assert registry.resolve(model, engine).engine == output
        else:
            with pytest.raises(SparkLlmError) as error:
                registry.resolve(model, engine)
            assert f"error: {error.value}" == output


def test_list_lines_match_oracle_format(registry: Registry) -> None:
    # Byte for byte: the header, then the lines of the oracle's builds, in its order (a new build only adds lines).
    ((status, output),) = oracle_calls(["list_models"])
    keys = {(row[0], row[1]) for row in oracle_rows()}
    header, *lines = registry.list_lines()
    ours = [line for line, build in zip(lines, registry.builds(), strict=True) if (build.model, build.engine) in keys]

    assert status == 0
    assert "\n".join([header, *ours]) == output


# ---------------------------------------------------------------- load errors name the file and the field


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """A copy of the packaged declarations to break."""
    root = tmp_path / "spark_llm"
    for folder in ("models", "engines", "benchmarks"):
        if (PACKAGE / folder).is_dir():
            shutil.copytree(PACKAGE / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__", "*.py"))
    shutil.copy(PACKAGE / "tools.toml", root / "tools.toml")
    return root


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1, f"{old!r} is not in {path} exactly once"
    path.write_text(text.replace(old, new))


def load_error(root: Path) -> str:
    with pytest.raises(RegistryError) as error:
        Registry.load(root)
    assert error.value.exit_code == 1
    return str(error.value)


def test_the_copy_loads(data: Path, registry: Registry) -> None:
    assert Registry.load(data).builds() == registry.builds()


def test_bad_option_type_fails_load(data: Path) -> None:
    edit(data / "models/40-inkling.toml", "model_max_ctx = 1048576", 'model_max_ctx = "1048576"')

    assert load_error(data) == (
        "models/40-inkling.toml: models[0].builds[0].options.model_max_ctx: "
        "engine 'sglang' takes model_max_ctx as int, not str"
    )


Breakage = Callable[[Path], None]
BREAKAGES: list[tuple[str, Breakage, str]] = [
    (
        "unknown option",
        lambda d: edit(d / "models/40-inkling.toml", "model_max_ctx = 1048576", "model_max_ctx = 1048576\nctx = 1"),
        "models/40-inkling.toml: models[0].builds[0].options.ctx: engine 'sglang' has no option ctx "
        "(its options: server_args model_max_ctx)",
    ),
    (
        "missing required option",
        lambda d: edit(d / "models/40-inkling.toml", "model_max_ctx = 1048576\n", ""),
        "models/40-inkling.toml: models[0].builds[0].options.model_max_ctx: engine 'sglang' needs option model_max_ctx",
    ),
    (
        "a value outside the option's choices",
        lambda d: edit(d / "models/30-flashnext.toml", 'ple_shard = "first"', 'ple_shard = "frist"'),
        "models/30-flashnext.toml: models[1].builds[0].options.ple_shard: engine 'polystrata' takes ple_shard as one "
        "of first last, not 'frist'",
    ),
    (
        "a build on an engine with no folder",
        lambda d: edit(d / "models/40-inkling.toml", 'engine = "sglang"', 'engine = "sglang2"'),
        "models/40-inkling.toml: models[0].builds[0].engine: no engine 'sglang2' (engines: polystrata strata ...",
    ),
    (
        "a field of the wrong type",
        lambda d: edit(d / "models/30-flashnext.toml", "disk_gb = 115", 'disk_gb = "115"'),
        "models/30-flashnext.toml: models[1].builds[2].disk_gb: Input should be a valid integer",
    ),
    (
        "an unknown field",
        lambda d: edit(
            d / "models/40-inkling.toml",
            'served = "Inkling-2-Mini-heretic"',
            'served = "Inkling-2-Mini-heretic"\nserve = "x"',
        ),
        "models/40-inkling.toml: models[0].builds[0].serve: Extra inputs are not permitted",
    ),
    (
        "a build that names its model",
        lambda d: edit(
            d / "models/40-inkling.toml",
            'served = "Inkling-2-Mini-heretic"',
            'served = "Inkling-2-Mini-heretic"\nmodel = "x"',
        ),
        "models/40-inkling.toml: models[0].builds[0].model: a build takes its model from the [[models]] entry it is "
        "under",
    ),
    (
        "not TOML",
        lambda d: edit(d / "engines/sglang/engine.toml", 'name = "sglang"', 'name = "sglang'),
        "engines/sglang/engine.toml: not valid TOML: ...",
    ),
    (
        "a model in two files",
        lambda d: edit(d / "models/40-inkling.toml", 'id = "inkling2mini-heretic"', 'id = "flashnext"'),
        "models/40-inkling.toml: models[0].id: flashnext is also in models/30-flashnext.toml",
    ),
    (
        "two builds of a model on one engine",
        lambda d: edit(d / "models/30-flashnext.toml", 'engine = "velogb10"', 'engine = "tensorfold"'),
        "models/30-flashnext.toml: models[1].builds[3].engine: flashnext-abl has two builds on 'tensorfold'",
    ),
    (
        "an alias that is a model",
        lambda d: edit(d / "models/20-cybertiel.toml", '"cybertiel-q4"]', '"cybertiel-q4", "flashnext"]'),
        "models/20-cybertiel.toml: models[0].aliases: flashnext already names a model",
    ),
    (
        "an alias of two models",
        lambda d: edit(d / "models/20-cybertiel.toml", 'aliases = ["tiel-q8"]', 'aliases = ["tiel-q8", "tiel"]'),
        "models/20-cybertiel.toml: models[1].aliases: tiel is also an alias of cybertiel",
    ),
    (
        "models that are not a list of tables",
        lambda d: (d / "models/40-inkling.toml").write_text('models = "inkling"\n'),
        "models/40-inkling.toml: models: Input should be a valid list",
    ),
    (
        "a model without builds",
        lambda d: (d / "models/40-inkling.toml").write_text('[[models]]\nid = "x"\nthinking_off = {}\n'),
        "models/40-inkling.toml: models[0].builds: Field required",
    ),
    (
        "builds that are not a list of tables",
        lambda d: (d / "models/40-inkling.toml").write_text(
            '[[models]]\nid = "x"\nthinking_off = {}\nbuilds = ["b"]\n'
        ),
        "models/40-inkling.toml: models[0].builds[0]: Input should be a valid dictionary or instance of Build",
    ),
    (
        "an option naming no setting",
        lambda d: edit(d / "models/10-qwen27b.toml", 'name = "DRAFTER_27B_REPO"', 'name = "DRAFTER_REPO"'),
        "models/10-qwen27b.toml: models[0].builds[0].options.drafter_repo: DRAFTER_27B_REPO names no setting",
    ),
    (
        "a family setting declared twice",
        lambda d: (d / "models/30-flashnext.toml").write_text(
            '[[env]]\nname = "DRAFTER_27B_REPO"\ndefault = "x"\n\n' + (d / "models/30-flashnext.toml").read_text()
        ),
        "models/30-flashnext.toml: env[0].name: DRAFTER_27B_REPO is also declared in models/10-qwen27b.toml",
    ),
    (
        "an engine in a folder of another name",
        lambda d: edit(d / "engines/vllm_flash/engine.toml", 'name = "vllm-flash"', 'name = "vllm-fast"'),
        "engines/vllm_flash/engine.toml: name: engine 'vllm-fast' must be in engines/vllm_fast/",
    ),
    (
        "two engines with one order",
        lambda d: edit(d / "engines/llamacpp/engine.toml", "order = 90", "order = 10"),
        "engines/polystrata/engine.toml: order: 10 is also the order of engines/llamacpp/engine.toml",
    ),
    (
        "a setting declared twice",
        lambda d: edit(d / "engines/sglang/engine.toml", 'name = "SG_PORT"', 'name = "VG_PORT"'),
        "engines/sglang/engine.toml: env[0].name: VG_PORT is also declared in engines/velogb10/engine.toml",
    ),
    (
        "a message naming no setting",
        lambda d: edit(d / "engines/sglang/engine.toml", "PORT ({PORT})", "PORT ({PRT})"),
        "engines/sglang/engine.toml: env[0].message: {PRT} names no setting",
    ),
]


@pytest.mark.parametrize(("breakage", "expected"), [(b, e) for _, b, e in BREAKAGES], ids=[n for n, _, _ in BREAKAGES])
def test_load_names_file_and_field(data: Path, breakage: Breakage, expected: str) -> None:
    breakage(data)

    message = load_error(data)

    # "..." at the end: the message starts so (the rest is a list or tomllib's own words)
    assert message.startswith(expected.removesuffix("...")) if expected.endswith("...") else message == expected


def test_a_folder_without_its_file_is_not_an_engine(data: Path, registry: Registry) -> None:
    (data / "engines" / "notes").mkdir()

    assert list(Registry.load(data).engines) == list(registry.engines)


def test_benchmarks_load_from_their_folders(data: Path) -> None:
    (data / "benchmarks" / "notes").mkdir(parents=True)  # no benchmark.toml: not a benchmark (both are packaged)

    loaded = Registry.load(data)

    assert list(loaded.benchmarks) == ["aider", "cybench", "speed"]
    assert loaded.setting("CYBENCH_ITER").default == "15"
    assert loaded.setting("SPEED_RUNS").default == "3"
    assert loaded.setting("VG_PORT").default == "8001"
    with pytest.raises(KeyError):
        loaded.setting("NO_SUCH_SETTING")


def test_benchmark_errors_name_the_file(data: Path) -> None:
    shutil.rmtree(data / "benchmarks" / "speed")  # the packaged one: this test makes its own
    folder = data / "benchmarks" / "speed_test"
    folder.mkdir(parents=True)
    (folder / "benchmark.toml").write_text('name = "speed"\ntitle = "Speed"\n')
    assert (
        load_error(data) == "benchmarks/speed_test/benchmark.toml: name: benchmark 'speed' must be in benchmarks/speed/"
    )

    folder.rename(data / "benchmarks" / "speed")
    (data / "benchmarks" / "speed" / "benchmark.toml").write_text(
        'name = "speed"\ntitle = "Speed"\n\n[[env]]\nname = "VG_PORT"\ndefault = "1"\n'
    )
    assert load_error(data) == (
        "benchmarks/speed/benchmark.toml: env[0].name: VG_PORT is also declared in engines/velogb10/engine.toml"
    )


def test_a_differs_from_naming_no_setting_fails_load(data: Path) -> None:
    edit(data / "engines/sglang/engine.toml", 'differs_from = "PORT"', 'differs_from = "PROT"')

    assert load_error(data) == "engines/sglang/engine.toml: env[0].differs_from: PROT names no setting"


def test_a_file_that_is_not_text_fails_load(data: Path) -> None:
    (data / "models" / "40-inkling.toml").write_bytes(b"id = \xff\n")

    assert load_error(data).startswith("models/40-inkling.toml: cannot read it: ")
