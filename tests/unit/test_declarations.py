"""Every fact in the model and engine files, checked against the oracle by running its own Bash code.

The oracle keys many choices on model-name patterns (`case "$1" in flashnext*)`); the package states them as typed
options on the builds they apply to. Each test here asks the oracle's function for every build the oracle has and
compares. The tests ask only about what the oracle knows (its MODELS rows, the engines its start_model wires, the
variables its constants block reads): a new engine folder or model file is not the oracle's, and does not fail them.
"""

import re
from collections.abc import Callable

import pytest

from spark_llm.registry import Registry
from spark_llm.schema import Build, EngineSpec, EnvSetting, compact_json
from tests.parity import compare
from tests.unit.oracle_shell import (
    BASE,
    assigned_by_settings_block,
    call,
    oracle_builds,
    oracle_calls,
    oracle_engines,
    oracle_lines,
    oracle_models,
    oracle_settings,
    oracle_variables,
    run_oracle,
)
from tests.unit.test_allowlists import oracle_function

# The engine each oracle variable prefix belongs to (PS_DIR, VF_IMAGE, ...).
PREFIX = {
    "PS": "polystrata", "ST": "strata", "TF": "tensorfold", "VG": "velogb10", "VLLM": "vllm", "VF": "vllm-flash",
    "VM": "vllm-myllmbox", "SG": "sglang", "LLAMA": "llamacpp",
}  # fmt: skip
# The variables of the constants block that are not an engine's or a model's: settings.py's and the benchmarks'.
NOT_ENGINE_SETTINGS = {"PORT", "BIND", "CTX"} | {name for name in oracle_settings() if name.startswith("CYBENCH_")}


@pytest.fixture(scope="module")
def registry() -> Registry:
    return Registry.load()


def on(registry: Registry, engine: str) -> list[Build]:
    """The oracle's builds on `engine`."""
    return [build for build in oracle_builds(registry) if build.engine == engine]


def engines(registry: Registry) -> list[EngineSpec]:
    """The oracle's engines, in the registry's order."""
    return [engine for engine in registry.engines.values() if engine.name in oracle_engines()]


def ask(
    builds: list[Build], command: Callable[[Build], str], env: dict[str, str] | None = None, prelude: str = ""
) -> list[str]:
    """The oracle's output for `command` of each build; every one must succeed."""
    answers = oracle_calls([command(build) for build in builds], env, prelude)
    assert [status for status, _ in answers] == [0] * len(builds), answers
    return [output for _, output in answers]


def joined(env: object) -> str:
    """A NAME=VALUE map as the oracle's `NAME=VALUE ...` strings."""
    assert isinstance(env, dict)
    return " ".join(f"{name}={value}" for name, value in env.items())


def array(name: str) -> str:
    """Print a Bash array one item per line (empty prints nothing; set -u safe in bash 3.2)."""
    return f'printf "%s\\n" ${{{name}[@]+"${{{name}[@]}}"}}'


def test_the_oracle_knows_nineteen_builds_nine_engines_and_its_settings(registry: Registry) -> None:
    # What every test below is scoped to, all of it in the registry.
    assert len(oracle_builds(registry)) == 19
    assert sorted(oracle_engines()) == sorted(
        ["vllm", "llamacpp", "polystrata", "strata", "tensorfold", "velogb10", "vllm-flash", "vllm-myllmbox", "sglang"]
    )
    assert set(oracle_engines()) <= set(registry.engines)
    assert set(oracle_settings()) - NOT_ENGINE_SETTINGS <= set(registry.settings)


# ---------------------------------------------------------------- per-build facts


def test_disk_gb_matches_oracle(registry: Registry) -> None:
    builds = oracle_builds(registry)

    answers = ask(builds, lambda b: call("disk_gb", b.model, b.engine))

    for build, answer in zip(builds, answers, strict=True):
        if build.engine == "strata":  # st_need_gb: what is still to download, with nothing on disk all of it, + 5
            files = [*build.options["files"], *build.options["shared_files"]]
            assert answer == str(sum(int(line.split()[1]) for line in files) // 10**9 + 5)
            assert build.disk_gb == 80  # the default: the engine computes the real need
        else:
            assert answer == str(build.disk_gb), build


def test_polystrata_engine_program_matches_ps_kind(registry: Registry) -> None:
    builds = on(registry, "polystrata")

    assert ask(builds, lambda b: call("ps_kind", b.model)) == [b.options["engine_program"] for b in builds]


def test_polystrata_pack_options_match_oracle(registry: Registry) -> None:
    builds = on(registry, "polystrata")
    strata = [b for b in builds if b.options["engine_program"] == "strata"]
    shard = "/m/x-00001-of-00003.gguf"
    shards = {"first": shard, "last": "/m/x-00003-of-00003.gguf"}

    assert ask(builds, lambda b: call("ps_pack_args", b.model)) == [
        " ".join(b.options.get("pack_args", [])) for b in builds
    ]
    assert ask(builds, lambda b: call("ps_engine_env", b.model)) == [
        joined(b.options.get("engine_env", {})) for b in builds
    ]
    # The set name and the PLE shard are read for the Strata engine program only.
    assert ask(strata, lambda b: call("ps_set_name", b.model)) == [b.options["set_name"] for b in strata]
    assert ask(strata, lambda b: call("ps_ple_gguf", b.model, shard)) == [
        shards[b.options["ple_shard"]] for b in strata
    ]
    assert all("set_name" not in b.options and "ple_shard" not in b.options for b in builds if b not in strata)


def test_polystrata_drafter_matches_oracle(registry: Registry) -> None:
    # ps_strata_install fetches PS_DRAFTER_SET's tuned DFlash2 drafter into PS_DRAFTER, under PS_DATA, for every build
    # on the Strata engine program; strata-poly drafts with the GGUF's own MTP head (no drafter).
    builds = on(registry, "polystrata")
    data = registry.engines["polystrata"].paths["data"]
    oracle = oracle_variables(["PS_DRAFTER_SET", "PS_DRAFTER"])

    for build in builds:
        if build.options["engine_program"] == "strata":
            assert build.options["drafter_set"] == oracle["PS_DRAFTER_SET"]
            assert f"{BASE}/{data}/{build.options['drafter_file']}" == oracle["PS_DRAFTER"]
        else:
            assert "drafter_set" not in build.options and "drafter_file" not in build.options


def test_refusal_projection_matches_oracle(registry: Registry) -> None:
    builds = oracle_builds(registry)
    carriers = [b for b in builds if "refusal_projection_file" in b.options]
    env = {"PS_REFUSAL_PROJECTION": "on"}
    folder = registry.engines["polystrata"].paths["folder"]

    answers = oracle_calls([call("check_options", b.model, b.engine) for b in builds], env)
    projections = ask(on(registry, "polystrata"), lambda b: call("ps_projection", b.model), env)
    (projection_file,) = oracle_variables(["PS_PROJECTION_FILE"]).values()

    assert [status == 0 for status, _ in answers] == [b in carriers for b in builds]
    refused = {output for status, output in answers if status != 0}
    assert refused == {
        "error: PS_REFUSAL_PROJECTION=on is for flashnext on polystrata only "
        "(the projection was made for the stock model)"
    }
    assert all(f"{b.model} on {b.engine}" in output for b in carriers for output in refused)
    assert projections == ["on" if b in carriers else "off" for b in on(registry, "polystrata")]
    declared = {f"{BASE}/{folder}/{b.options['refusal_projection_file']}" for b in carriers}
    assert {compare.in_oracle_folders(path, BASE) for path in declared} == {projection_file}  # polystrata-checkout


def test_tensorfold_options_match_oracle(registry: Registry) -> None:
    builds = on(registry, "tensorfold")

    assert ask(builds, lambda b: call("tf_env", b.model)) == [joined(b.options.get("engine_env", {})) for b in builds]
    assert ask(builds, lambda b: call("tf_prompt_cache", b.model)) == [
        str(b.options.get("prompt_cache_gib", "")) for b in builds
    ]


def test_drafter_matches_needs_drafter(registry: Registry) -> None:
    tensorfold, vllm = on(registry, "tensorfold"), on(registry, "vllm")
    carriers = [b for b in tensorfold + vllm if "drafter" in b.options]
    needs = "if needs_drafter {} {}; then echo yes; else echo no; fi"

    on_tensorfold = ask(tensorfold, lambda b: needs.format(b.model, "tensorfold"))
    with_dflash = ask(vllm, lambda b: needs.format(b.model, "vllm"), {"VLLM_SPEC": '{"method":"dflash"}'})
    with_mtp = ask(vllm, lambda b: needs.format(b.model, "vllm"))
    (folder,) = ask(tensorfold[:1], lambda _: "drafter_27b")

    assert on_tensorfold == ["yes" if "drafter" in b.options else "no" for b in tensorfold]
    assert with_dflash == ["yes" if "drafter" in b.options else "no" for b in vllm]
    assert with_mtp == ["no"] * len(vllm)
    assert {f"{BASE}/models/{b.options['drafter']}" for b in carriers} == {folder}
    # Where it is downloaded from: install_model reads the setting each build names, with the oracle's default, and
    # the setting is the family's (declared in its model file), so another family brings its own.
    (repo_setting,) = {str(b.options["drafter_repo"]) for b in carriers}
    assert f'download "${repo_setting}" --local-dir "$(drafter_27b)"' in oracle_function("install_model")
    assert oracle_variables([repo_setting])[repo_setting] == registry.setting(repo_setting).default
    assert registry.declared_in[repo_setting].startswith("models/")


@pytest.mark.parametrize("mtp", ["on", "off"])
def test_server_args_match_set_model_args(registry: Registry, mtp: str) -> None:
    builds = oracle_builds(registry)

    answers = ask(
        builds, lambda b: f"set_model_args {b.engine} {b.model}; {array('MODEL_ARGS')}", {"LLAMA_ABL_MTP": mtp}
    )

    for build, answer in zip(builds, answers, strict=True):
        expected: list[str] = []
        if build.engine in ("vllm", "llamacpp"):  # set_model_args' arms; SGLang's flags come from sg_flags
            expected = list(build.options["server_args"])
            if "draft_model" in build.options and mtp == "on":
                expected += ["-md", f"/models/{build.options['draft_model']}", *build.options["draft_args"]]
        assert (answer.split("\n") if answer else []) == expected, build


def test_llamacpp_drafting_label_matches_llama_start(registry: Registry) -> None:
    builds = on(registry, "llamacpp")
    (line,) = re.findall(r'^\s*(case "\$m" in .*; esac)$', oracle_function("llama_start"), re.MULTILINE)
    label = f"label(){{ local m=$1 spec=MTP\n{line}\nprintf '%s' \"$spec\"; }}"

    for mtp in ("on", "off"):
        answers = ask(builds, lambda b: call("label", b.model), {"LLAMA_ABL_MTP": mtp}, prelude=label)
        assert answers == [
            "no drafter" if "draft_model" in b.options and mtp == "off" else b.options["drafting"] for b in builds
        ]


def test_llamacpp_draft_model_matches_oracle(registry: Registry) -> None:
    carriers = [b for b in on(registry, "llamacpp") if "draft_model" in b.options]
    (fn_abl_draft,) = oracle_variables(["FN_ABL_DRAFT"]).values()

    # missing_for and write_active key the draft model's file check and the llama_abl_mtp record on these models
    for function in ("missing_for", "write_active"):
        assert set(re.findall(r'\[ "\$m" = ([\w-]+) \]', oracle_function(function))) == {b.model for b in carriers}
    assert {b.options["draft_model"] for b in carriers} == {fn_abl_draft}
    assert all(fn_abl_draft in b.include for b in carriers)


def test_sglang_options_match_oracle(registry: Registry) -> None:
    builds = on(registry, "sglang")

    assert ask(builds, lambda b: call("sg_flags", b.model)) == ["\n".join(b.options["server_args"]) for b in builds]
    assert ask(builds, lambda b: call("sg_max_ctx", b.model)) == [str(b.options["model_max_ctx"]) for b in builds]


def test_strata_options_match_oracle(registry: Registry) -> None:
    builds = on(registry, "strata")
    names = oracle_variables(["ST_ENGRAM", "ST_META", "ST_DSPARK"])

    assert ask(builds, lambda b: call("st_files", b.model)) == ["\n".join(b.options["files"]) for b in builds]
    assert ask(builds, lambda _: call("st_files", "shared")) == ["\n".join(b.options["shared_files"]) for b in builds]
    assert ask(builds, lambda _: "st_shared") == [f"{BASE}/models/{b.options['shared_folder']}" for b in builds]
    for build in builds:
        assert [build.options[k] for k in ("engram", "engram_meta", "dspark")] == list(names.values())
        assert f'"arch": "{build.options["arch"]}"' in oracle_function("st_json")
        files = [line.split()[2] for line in [*build.options["files"], *build.options["shared_files"]]]
        sources = build.options["file_sources"]
        assert isinstance(sources, dict)
        answers = oracle_calls([call("st_source", build.model, name) for name in files])
        assert answers == [(0, sources.get(name, f"{build.repo}@{build.revision}")) for name in files]


# ---------------------------------------------------------------- per-model facts


def test_thinking_off_matches_oracle(registry: Registry) -> None:
    models = [registry.models[key] for key in oracle_models()]

    answers = oracle_calls([call("thinking_off", model.id) for model in models])

    assert answers == [(0, compact_json(model.thinking_off)) for model in models]


def test_cybench_sampling_matches_write_env(registry: Registry) -> None:
    text = oracle_function("write_env")
    start = text.index('  case "$1" in')
    block = text[start : text.index("  esac", start) + len("  esac")]
    sampling = f'sampling(){{ local extra temp=0.6\n{block}\nprintf \'%s %s\' "$temp" "$extra"; }}'
    models = [registry.models[key] for key in oracle_models()]

    answers = oracle_calls([call("sampling", model.id) for model in models], prelude=sampling)

    for model, answer in zip(models, answers, strict=True):
        if model.cybench_temperature is None:
            assert answer == (1, f"error: no Cybench sampling settings for '{model.id}': add them to write_env")
        else:
            assert answer == (0, f"{model.cybench_temperature} {compact_json(model.cybench_extra)}")


# ---------------------------------------------------------------- engines


def oracle_header() -> dict[str, tuple[str, str]]:
    """The engine table at the top of the oracle: each engine's title, and what it reads (the column's text with its
    continuation lines)."""
    header = oracle_lines()[: oracle_lines().index("set -euo pipefail")]
    table: dict[str, tuple[str, str]] = {}
    last = None
    for line in header:
        entry = re.fullmatch(r"#   (\S+)\s{2,}(.+?)\s{2,}(\S.*)", line)
        if entry and entry[1] in oracle_engines():
            last = entry[1]
            table[last] = (entry[2], entry[3])
        elif last and re.fullmatch(r"#\s{20,}\S.*", line):  # a continuation of the column
            title, reads = table[last]
            table[last] = (title, f"{reads} {line[1:].strip()}")
        else:
            last = None
    return table


def test_engine_titles_match_the_oracle_header(registry: Registry) -> None:
    header = oracle_header()

    assert set(header) == set(oracle_engines())
    for engine in engines(registry):
        assert engine.title == header[engine.name][0], engine.name


def test_engine_formats_match_the_oracle(registry: Registry) -> None:
    # Each format is named by the oracle: in the engine's column of the header table ("NVFP4 checkpoints", "GGUF MoE
    # models", "EXL3 checkpoints", ...), or, where that column names the model rather than its format (SGLang's says
    # "Inkling-2-Mini"), in the title of every oracle build on the engine ("... NVFP4 + MXFP8 + DSpark").
    header = oracle_header()

    for engine in engines(registry):
        assert engine.formats, engine.name
        titles = [build.title for build in on(registry, engine.name)]
        for form in engine.formats:
            assert form in header[engine.name][1] or all(form in title for title in titles), (engine.name, form)


def test_engine_kinds_match_is_docker_engine(registry: Registry) -> None:
    answers = oracle_calls([call("is_docker_engine", engine.name) for engine in engines(registry)])

    assert [status == 0 for status, _ in answers] == [engine.kind == "docker" for engine in engines(registry)]


def test_engine_auth_matches_oracle(registry: Registry) -> None:
    starts = dict(re.findall(r"^\s+([\w-]+)\) (\w+) \"\$m\"", oracle_function("start_model"), re.MULTILINE))
    (middleware,) = re.findall(r"\|?([\w|-]+)\) vllm_auth_module", oracle_function("start_model"))
    (refuse,) = re.findall(r'case "\$e" in ([\w|-]+)\) must\+=\(([^)]*)\)', oracle_function("auth_check"))

    for engine in engines(registry):
        expected = (
            "proxy" if "kp_start" in oracle_function(starts[engine.name]) else
            "middleware" if engine.name in middleware.split("|") else "native"
        )  # fmt: skip
        assert engine.auth == expected, engine.name
        assert engine.must_refuse_extra == (refuse[1].split() if engine.name in refuse[0].split("|") else [])


def test_engine_order_matches_oracle(registry: Registry) -> None:
    def prefixes(pattern: str, text: str) -> list[str]:
        found: list[str] = []
        for match in re.findall(pattern, text):
            prefix = next(m for m in match if m) if isinstance(match, tuple) else match
            engine = PREFIX.get(prefix.upper())
            if engine and engine not in found:
                found.append(engine)
        return found

    status, stop_all, cleanup = (oracle_function(f) for f in ("status", "stop_all", "cleanup"))
    images = next(line for line in cleanup.splitlines() if "docker rmi" in line)
    weights = next(line for line in cleanup.splitlines() if line.strip().startswith('run rm -rf "$BASE/models"'))
    disk = next(line for line in status.splitlines() if line.strip().startswith("local p paths=()"))
    sequences = {
        "status": prefixes(r'native_status "\$([A-Z]+)_', status),
        "stop_all": prefixes(r'native_stop "\$([A-Z]+)_|\b(vg)_stop\b|\b(sg)_stop_proxy\b', stop_all),
        "cleanup images": prefixes(r'"\$([A-Z]+)_IMAGE"', images),
        "status disk": prefixes(r'"\$([A-Z]+)_(?:DIR|DATA|HF)"', disk),
        "cleanup weights": prefixes(r'"\$([A-Z]+)_(?:DIR|DATA|HF)', weights),
    }
    order = [engine.name for engine in engines(registry)]  # a new engine may go anywhere among them

    assert sequences == {
        "status": ["polystrata", "strata", "tensorfold", "velogb10", "sglang"],
        "stop_all": ["polystrata", "strata", "tensorfold", "velogb10", "sglang"],
        "cleanup images": ["vllm", "vllm-flash", "vllm-myllmbox", "sglang", "llamacpp"],
        "status disk": ["polystrata", "strata", "tensorfold", "velogb10", "vllm-flash", "vllm-myllmbox"],
        "cleanup weights": ["polystrata", "vllm-flash", "vllm-myllmbox"],
    }
    for sequence in sequences.values():
        assert [engine for engine in order if engine in sequence] == sequence
    # Those lines leave vllm's place among the native engines open; the native engines come first.
    kinds = [registry.engines[name].kind for name in order]
    assert kinds == sorted(kinds, key=lambda kind: kind != "native")
    assert order == [
        "polystrata", "strata", "tensorfold", "velogb10", "vllm", "vllm-flash", "vllm-myllmbox", "sglang", "llamacpp",
    ]  # fmt: skip


# Each variable the constants block assigns (the lines between `set -euo pipefail` and `say(){`), and where it went.
PINS = {  # engine, table, key: the value as it is
    "PS_CUDA_WHEELS": ("polystrata", "pins", "cuda_wheels"),
    "ST_REPO": ("strata", "pins", "repo"),
    "ST_TAG": ("strata", "pins", "tag"),
    "ST_REF": ("strata", "pins", "ref"),
    "ST_ENGINE_VERSION": ("strata", "pins", "engine_version"),
    "ST_PKG_SHA256": ("strata", "pins", "package_sha256"),
    "TF_SHA256_1_3_6": ("tensorfold", "pins", "tarball_sha256"),
    "VG_VERSION": ("velogb10", "pins", "version"),
    "VG_SHA256": ("velogb10", "pins", "tarball_sha256"),
    "VF_REPO": ("vllm-flash", "pins", "recipe_repo"),
    "VF_REF": ("vllm-flash", "pins", "recipe_ref"),
    "VF_BASE": ("vllm-flash", "images", "base"),
    "VM_REPO": ("vllm-myllmbox", "pins", "recipe_repo"),
    "VM_REF": ("vllm-myllmbox", "pins", "recipe_ref"),
    "VM_NAME": ("vllm-myllmbox", "pins", "container"),
    "VM_IMAGE": ("vllm-myllmbox", "images", "server"),
    "SG_IMAGE": ("sglang", "images", "server"),
}
PATHS = {  # engine, key: under the state folder
    "PS_DIR": ("polystrata", "folder"),
    "PS_DATA": ("polystrata", "data"),
    "PS_PID": ("polystrata", "pid_file"),
    "PS_STORE": ("polystrata", "engine_store"),
    "ST_DIR": ("strata", "folder"),
    "ST_SRC": ("strata", "source"),
    "ST_PID": ("strata", "pid_file"),
    "TF_DIR": ("tensorfold", "folder"),
    "TF_PID": ("tensorfold", "pid_file"),
    "VG_DIR": ("velogb10", "folder"),
    "VG_PID": ("velogb10", "pid_file"),
    "VG_PROXY_PID": ("velogb10", "proxy_pid_file"),
    "VF_DIR": ("vllm-flash", "recipe"),
    "VF_HF": ("vllm-flash", "hf_cache"),
    "VM_DIR": ("vllm-myllmbox", "folder"),
    "SG_PROXY_PID": ("sglang", "proxy_pid_file"),
}
CONTEXTS = {  # engine, field
    "ST_CTX": ("strata", "max_ctx"),
    "VG_MAX_CTX": ("velogb10", "max_ctx"),
    "VF_MAX_CTX": ("vllm-flash", "max_ctx"),
    "VM_MAX_CTX": ("vllm-myllmbox", "max_ctx"),
}


def pins(registry: Registry, engine: str) -> dict[str, str]:
    return registry.engines[engine].pins


# Computed in Bash from other constants: the TOML keeps the inputs, the engine computes the value (as here).
COMPUTED: dict[str, Callable[[Registry], str]] = {
    "ST_PKG": lambda r: f"strata-dsv41-{pins(r, 'strata')['engine_version']}-linux-aarch64-cuda-cuda13.tar.gz",
    "VG_TARBALL": lambda r: f"velogb10-{pins(r, 'velogb10')['version']}-gb10-sm121.tar.gz",
    "VF_IMAGE": lambda r: f"{r.engines['vllm-flash'].images['built_prefix']}-{pins(r, 'vllm-flash')['recipe_ref'][:8]}",
    "VLLM_SPEC_DEFAULT": lambda r: r.setting("VLLM_SPEC").default,
}


def option_values(registry: Registry, engine: str, option: str, under: str = "") -> set[str]:
    """The values the oracle's builds on `engine` give `option`, each as `<state folder>/<under>/<value>` if `under`
    names one of the engine's paths."""
    root = f"{BASE}/{registry.engines[engine].paths[under]}/" if under else ""
    return {f"{root}{b.options[option]}" for b in on(registry, engine) if option in b.options}


# A constant of one model's (or one model family's) build: on the builds it applies to, every one with this value.
BUILD_OPTIONS: dict[str, Callable[[Registry], set[str]]] = {
    "PS_DRAFTER_SET": lambda r: option_values(r, "polystrata", "drafter_set"),
    "PS_DRAFTER": lambda r: option_values(r, "polystrata", "drafter_file", under="data"),
    "PS_PROJECTION_FILE": lambda r: option_values(r, "polystrata", "refusal_projection_file", under="folder"),
    "FN_ABL_DRAFT": lambda r: option_values(r, "llamacpp", "draft_model"),
}
ELSEWHERE = {
    # settings.py, paths.py and the command line (Tasks 2 to 4)
    "SCRIPT_DIR", "SELF", "BASE", "PORT", "BIND", "CTX", "CTX_ASKED", "KEYFILE", "ACTIVE", "ACTIVE_META", "YES", "DRY",
    # the model files (test_every_build_field_matches_oracle_row)
    "MODELS",
    # benchmarks/cybench: its image, folder and subset (tests/unit/test_cybench_benchmark.py); its five settings are
    # declared settings, checked there too
    "CYBENCH_IMAGE", "CYBENCH_DIR", "SUBSET",
}  # fmt: skip


def test_every_constant_of_the_settings_block_is_placed(registry: Registry) -> None:
    assigned = assigned_by_settings_block()
    settings = set(registry.settings) & assigned  # the oracle's settings, whoever declares them
    placed = [set(PINS), set(PATHS), set(CONTEXTS), set(COMPUTED), set(BUILD_OPTIONS), ELSEWHERE, settings]

    for name in assigned:
        assert sum(name in group for group in placed) == 1, name  # each in exactly one place
    assert set().union(*placed) <= assigned  # and no stale entry here


def test_engine_constants_match_oracle(registry: Registry) -> None:
    values = oracle_variables([*PINS, *PATHS, *CONTEXTS, *COMPUTED, *BUILD_OPTIONS])

    for name, (engine, table, key) in PINS.items():
        assert getattr(registry.engines[engine], table)[key] == values[name], name
    for name, (engine, key) in PATHS.items():  # a folder the package keeps elsewhere read as the oracle's
        assert compare.in_oracle_folders(f"{BASE}/{registry.engines[engine].paths[key]}", BASE) == values[name], name
    for name, (engine, field) in CONTEXTS.items():
        assert str(getattr(registry.engines[engine], field)) == values[name], name
    for name, compute in COMPUTED.items():
        assert compute(registry) == values[name], name
    for name, gather in BUILD_OPTIONS.items():
        assert {compare.in_oracle_folders(value, BASE) for value in gather(registry)} == {values[name]}, name
    assert registry.engines["strata"].default_ctx == registry.engines["strata"].max_ctx  # ST_CTX is both
    assert all(engine.default_ctx is None for engine in engines(registry) if engine.name != "strata")
    assert all(not engine.max_ctx for engine in engines(registry) if (engine.name, "max_ctx") not in CONTEXTS.values())


def test_release_urls_match_oracle(registry: Registry) -> None:
    releases = {engine.name: engine.pins["releases"] for engine in engines(registry) if "releases" in engine.pins}

    assert releases == {
        "strata": "https://github.com/Niko1221/Strata/releases/download",
        "tensorfold": "https://github.com/ashhart/TensorFold/releases/download",
        "velogb10": "https://github.com/sf-stav/veloGB10/releases/download",  # GitHub redirects it (R31-12)
    }
    assert f'u="{releases["strata"]}/$ST_TAG/$ST_PKG"' in oracle_function("st_engine_install")
    assert f'u="{releases["tensorfold"]}/v$TF_VERSION"' in oracle_function("tf_install")
    assert f'u="{compare.oracle_form(releases["velogb10"])}/$VG_VERSION"' in oracle_function("vg_install")


# ---------------------------------------------------------------- environment settings


def oracle_declared(registry: Registry) -> list[EnvSetting]:
    """The settings the oracle reads from the environment for its engines and models, as the registry declares them
    (a benchmark's are checked with the benchmark: tests/unit/test_cybench_benchmark.py)."""
    return [
        setting
        for name, setting in registry.settings.items()
        if name in oracle_settings() and not registry.declared_in[name].startswith("benchmarks/")
    ]


def test_every_engine_variable_is_declared(registry: Registry) -> None:
    read = oracle_settings()

    assert set(read) - NOT_ENGINE_SETTINGS == {setting.name for setting in oracle_declared(registry)}
    for setting in oracle_declared(registry):
        assert setting.keep_empty == (read[setting.name] == "-"), setting.name
        file = registry.declared_in[setting.name]
        if file.startswith("engines/"):  # an engine's variable: the engine its prefix names (TF_ -> tensorfold)
            owner = PREFIX[setting.name.split("_")[0]]
            assert file == f"engines/{owner.replace('-', '_')}/engine.toml", setting.name
        else:  # a model family's: named by an option of its builds
            builds = [b for m in registry.models.values() for b in m.builds]
            assert any(setting.name in b.options.values() for b in builds), setting.name


def test_setting_defaults_match_oracle(registry: Registry) -> None:
    names = [setting.name for setting in oracle_declared(registry)]
    tf_pin = pins(registry, "tensorfold")["tarball_sha256"]
    tags = {pin.key[1]: pin.tag for pin in registry.image_pins() if pin.key[1] in names}
    assert sorted(tags) == ["LLAMA_IMAGE", "VLLM_IMAGE"]

    unset = oracle_variables(names)
    empty = oracle_variables(names, dict.fromkeys(names, ""))

    for setting in oracle_declared(registry):
        if setting.name == "TF_SHA256":  # computed: the pinned SHA-256 when TF_VERSION is its default
            assert (setting.default, unset[setting.name], empty[setting.name]) == ("", tf_pin, tf_pin)
            # the version `TF_SHA256_1_3_6` is for, at the package's pin (oracle_shell.oracle_lines)
            assert registry.setting("TF_VERSION").default == unset["TF_VERSION"]
            continue
        if setting.name in tags:  # pinned by digest (Task 24): the image the oracle's default tag is on the Spark
            assert (unset[setting.name], empty[setting.name]) == (tags[setting.name], tags[setting.name])
            assert registry.image_tag(setting.default, {}) == tags[setting.name] != setting.default
            continue
        assert unset[setting.name] == setting.value_in({}) == setting.default
        assert empty[setting.name] == setting.value_in({setting.name: ""})


TRIES = ["", "on", "off", "ON", "auto", "fp8_e4m3", "0", "8", "8000", "8001", "8002", "x", "1.5", "-1", " 8", "8 "]
TRIES += ["0" * 64, "f" * 64, "F" * 64, "0" * 63]


# The install step that checks a setting marked `checked = "install"`, run as the oracle's own dry run (DRY=1: past
# the check it only prints what it would do) with `need` stubbed (no tool is looked for).
INSTALL_CHECKS = {"tensorfold": "DRY=1\nneed(){ :; }\ntf_install"}


def oracle_check(body: str, env: dict[str, str]) -> str:
    """stderr of the oracle's own check: empty when it passes."""
    result = run_oracle(body, env)
    assert (result.returncode == 0) == (result.stderr == ""), result.stderr
    return result.stderr


def test_setting_rules_match_oracle(registry: Registry) -> None:
    ruled = [(e, s) for e in engines(registry) for s in e.env if s.name in oracle_settings() and s.message is not None]
    builds = oracle_builds(registry)
    carrier = next(b for b in builds if "refusal_projection_file" in b.options)  # takes every default
    context = {"PORT": "8000", "TF_VERSION": "9.9.9"}  # a TensorFold version without a pinned SHA-256

    assert {setting.name for _, setting in ruled} == {
        "PS_REFUSAL_PROJECTION", "LLAMA_ABL_MTP", "VG_PREFIX_CACHE", "VF_KV_DTYPE", "TF_PROMPT_CACHE_GIB", "VG_PORT",
        "SG_PORT", "TF_SHA256",
    }  # fmt: skip
    assert all(
        s.message is None for s in oracle_declared(registry) if registry.declared_in[s.name].startswith("models/")
    )
    for engine, setting in ruled:
        if setting.checked == "install":
            own = INSTALL_CHECKS[engine.name]
        else:
            build = carrier if setting.checked == "start" else on(registry, engine.name)[0]
            own = call("check_options", build.model, build.engine)
        for value in TRIES:
            env = {setting.name: value, "TF_VERSION": context["TF_VERSION"]}
            problem = setting.problem(setting.value_in(env), context)
            assert oracle_check(own, env) == ("" if problem is None else f"error: {problem}\n"), (setting.name, value)
        # Checked only where it applies: on every start, or on this engine's own start or install.
        other = next(b for b in builds if b.engine != engine.name)
        elsewhere = oracle_check(call("check_options", other.model, other.engine), {setting.name: "bogus"})
        assert (elsewhere != "") == (setting.checked == "start"), setting.name
