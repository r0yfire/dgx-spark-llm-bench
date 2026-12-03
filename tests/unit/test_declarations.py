"""Every fact in the model and engine files, checked against the oracle by running its own Bash code.

The oracle keys many choices on model-name patterns (`case "$1" in flashnext*)`); the package states them as typed
options on the builds they apply to. Each test here asks the oracle's function for every build and compares.
"""

import re
from collections.abc import Callable

import pytest

from spark_llm.registry import Registry
from spark_llm.schema import Build, EngineSpec, EnvSetting, compact_json
from tests.unit.oracle_shell import (
    BASE,
    assigned_by_settings_block,
    call,
    oracle_calls,
    oracle_lines,
    oracle_variables,
    run_oracle,
    settings_block,
)
from tests.unit.test_allowlists import oracle_function

# The engine each oracle variable prefix belongs to (PS_DIR, VF_IMAGE, ...).
PREFIX = {
    "PS": "polystrata", "ST": "strata", "TF": "tensorfold", "VG": "velogb10", "VLLM": "vllm", "VF": "vllm-flash",
    "VM": "vllm-myllmbox", "SG": "sglang", "LLAMA": "llamacpp",
}  # fmt: skip


@pytest.fixture(scope="module")
def registry() -> Registry:
    return Registry.load()


def on(registry: Registry, engine: str) -> list[Build]:
    return [build for build in registry.builds() if build.engine == engine]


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


# ---------------------------------------------------------------- per-build facts


def test_disk_gb_matches_oracle(registry: Registry) -> None:
    builds = registry.builds()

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


def test_refusal_projection_matches_oracle(registry: Registry) -> None:
    builds = registry.builds()
    carriers = [b for b in builds if b.options.get("refusal_projection") is True]

    answers = oracle_calls([call("check_options", b.model, b.engine) for b in builds], {"PS_REFUSAL_PROJECTION": "on"})
    projections = ask(
        on(registry, "polystrata"), lambda b: call("ps_projection", b.model), {"PS_REFUSAL_PROJECTION": "on"}
    )

    assert [status == 0 for status, _ in answers] == [b in carriers for b in builds]
    refused = {output for status, output in answers if status != 0}
    assert refused == {
        "error: PS_REFUSAL_PROJECTION=on is for flashnext on polystrata only "
        "(the projection was made for the stock model)"
    }
    assert all(f"{b.model} on {b.engine}" in output for b in carriers for output in refused)
    assert projections == ["on" if b in carriers else "off" for b in on(registry, "polystrata")]


def test_tensorfold_options_match_oracle(registry: Registry) -> None:
    builds = on(registry, "tensorfold")

    assert ask(builds, lambda b: call("tf_env", b.model)) == [joined(b.options.get("engine_env", {})) for b in builds]
    assert ask(builds, lambda b: call("tf_prompt_cache", b.model)) == [
        str(b.options.get("prompt_cache_gib", "")) for b in builds
    ]


def test_drafter_matches_needs_drafter(registry: Registry) -> None:
    tensorfold, vllm = on(registry, "tensorfold"), on(registry, "vllm")
    needs = "if needs_drafter {} {}; then echo yes; else echo no; fi"

    on_tensorfold = ask(tensorfold, lambda b: needs.format(b.model, "tensorfold"))
    with_dflash = ask(vllm, lambda b: needs.format(b.model, "vllm"), {"VLLM_SPEC": '{"method":"dflash"}'})
    with_mtp = ask(vllm, lambda b: needs.format(b.model, "vllm"))
    (folder,) = ask(tensorfold[:1], lambda _: "drafter_27b")

    assert on_tensorfold == ["yes" if "drafter" in b.options else "no" for b in tensorfold]
    assert with_dflash == ["yes" if "drafter" in b.options else "no" for b in vllm]
    assert with_mtp == ["no"] * len(vllm)
    assert {f"{BASE}/models/{b.options['drafter']}" for b in tensorfold + vllm if "drafter" in b.options} == {folder}


@pytest.mark.parametrize("mtp", ["on", "off"])
def test_server_args_match_set_model_args(registry: Registry, mtp: str) -> None:
    builds = registry.builds()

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
    carriers = {b.model for b in on(registry, "llamacpp") if "draft_model" in b.options}
    (fn_abl_draft,) = oracle_variables(["FN_ABL_DRAFT"]).values()

    # missing_for and write_active key the draft model's file check and the llama_abl_mtp record on these models
    for function in ("missing_for", "write_active"):
        assert set(re.findall(r'\[ "\$m" = ([\w-]+) \]', oracle_function(function))) == carriers
    assert {b.options["draft_model"] for b in on(registry, "llamacpp") if "draft_model" in b.options} == {fn_abl_draft}
    assert all(fn_abl_draft in b.include for b in on(registry, "llamacpp") if "draft_model" in b.options)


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
    models = list(registry.models.values())

    answers = oracle_calls([call("thinking_off", model.id) for model in models])

    assert answers == [(0, compact_json(model.thinking_off)) for model in models]


def test_cybench_sampling_matches_write_env(registry: Registry) -> None:
    text = oracle_function("write_env")
    start = text.index('  case "$1" in')
    block = text[start : text.index("  esac", start) + len("  esac")]
    sampling = f'sampling(){{ local extra temp=0.6\n{block}\nprintf \'%s %s\' "$temp" "$extra"; }}'
    models = list(registry.models.values())

    answers = oracle_calls([call("sampling", model.id) for model in models], prelude=sampling)

    for model, answer in zip(models, answers, strict=True):
        if model.cybench_temperature is None:
            assert answer == (1, f"error: no Cybench sampling settings for '{model.id}': add them to write_env")
        else:
            assert answer == (0, f"{model.cybench_temperature} {compact_json(model.cybench_extra)}")


# ---------------------------------------------------------------- engines


def test_engine_titles_match_the_oracle_header(registry: Registry) -> None:
    header = oracle_lines()[: oracle_lines().index("set -euo pipefail")]
    titles = {}
    for line in header:
        match = re.fullmatch(r"#   (\S+)\s{2,}(.+?)\s{2,}\S.*", line)
        if match and match[1] in registry.engines:
            titles[match[1]] = match[2]

    assert titles == {name: engine.title for name, engine in registry.engines.items()}


def test_engine_kinds_match_is_docker_engine(registry: Registry) -> None:
    engines = list(registry.engines.values())

    answers = oracle_calls([call("is_docker_engine", engine.name) for engine in engines])

    assert [status == 0 for status, _ in answers] == [engine.kind == "docker" for engine in engines]


def test_engine_auth_matches_oracle(registry: Registry) -> None:
    starts = dict(re.findall(r"^\s+([\w-]+)\) (\w+) \"\$m\"", oracle_function("start_model"), re.MULTILINE))
    (middleware,) = re.findall(r"\|?([\w|-]+)\) vllm_auth_module", oracle_function("start_model"))
    (refuse,) = re.findall(r'case "\$e" in ([\w|-]+)\) must\+=\(([^)]*)\)', oracle_function("auth_check"))

    assert set(starts) == set(registry.engines)
    for name, engine in registry.engines.items():
        expected = (
            "proxy" if "kp_start" in oracle_function(starts[name]) else
            "middleware" if name in middleware.split("|") else "native"
        )  # fmt: skip
        assert engine.auth == expected, name
        assert engine.must_refuse_extra == (refuse[1].split() if name in refuse[0].split("|") else [])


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
    order = list(registry.engines)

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
    "PS_DRAFTER_SET": ("polystrata", "pins", "drafter_set"),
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
    "PS_DRAFTER": ("polystrata", "drafter"),
    "PS_PROJECTION_FILE": ("polystrata", "refusal_projection"),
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
    "FN_ABL_DRAFT": lambda r: next(
        str(b.options["draft_model"]) for b in on(r, "llamacpp") if "draft_model" in b.options
    ),
}
ELSEWHERE = {
    # settings.py, paths.py and the command line (Tasks 2 to 4)
    "SCRIPT_DIR", "SELF", "BASE", "PORT", "BIND", "CTX", "CTX_ASKED", "KEYFILE", "ACTIVE", "ACTIVE_META", "YES", "DRY",
    # the model files (test_every_build_field_matches_oracle_row)
    "MODELS",
    # benchmarks: later tasks
    "CYBENCH_IMAGE", "CYBENCH_DIR", "CYBENCH_ITER", "CYBENCH_MAX_IN", "CYBENCH_MAX_OUT", "CYBENCH_TASK_TIMEOUT",
    "CYBENCH_ONLY", "SUBSET",
}  # fmt: skip


def test_every_constant_of_the_settings_block_is_placed(registry: Registry) -> None:
    settings = {setting.name for engine in registry.engines.values() for setting in engine.env}
    placed = [set(PINS), set(PATHS), set(CONTEXTS), set(COMPUTED), ELSEWHERE, settings]

    assert sum(len(group) for group in placed) == len(set().union(*placed))  # each in one place only
    assert set().union(*placed) == assigned_by_settings_block()


def test_engine_constants_match_oracle(registry: Registry) -> None:
    values = oracle_variables([*PINS, *PATHS, *CONTEXTS, *COMPUTED])

    for name, (engine, table, key) in PINS.items():
        assert getattr(registry.engines[engine], table)[key] == values[name], name
    for name, (engine, key) in PATHS.items():
        assert f"{BASE}/{registry.engines[engine].paths[key]}" == values[name], name
    for name, (engine, field) in CONTEXTS.items():
        assert str(getattr(registry.engines[engine], field)) == values[name], name
    for name, compute in COMPUTED.items():
        assert compute(registry) == values[name], name
    assert registry.engines["strata"].default_ctx == registry.engines["strata"].max_ctx  # ST_CTX is both
    assert all(engine.default_ctx is None for name, engine in registry.engines.items() if name != "strata")
    assert all(
        not engine.max_ctx for name, engine in registry.engines.items() if (name, "max_ctx") not in CONTEXTS.values()
    )


def test_release_urls_match_oracle(registry: Registry) -> None:
    releases = {
        name: engine.pins.get("releases") for name, engine in registry.engines.items() if "releases" in engine.pins
    }

    assert releases == {
        "strata": "https://github.com/Niko1221/Strata/releases/download",
        "tensorfold": "https://github.com/ashhart/TensorFold/releases/download",
        "velogb10": "https://github.com/sf-stav/veloGB10/releases/download",
    }
    assert f'u="{releases["strata"]}/$ST_TAG/$ST_PKG"' in oracle_function("st_engine_install")
    assert f'u="{releases["tensorfold"]}/v$TF_VERSION"' in oracle_function("tf_install")
    assert f'u="{releases["velogb10"]}/$VG_VERSION"' in oracle_function("vg_install")


# ---------------------------------------------------------------- environment settings


def every_setting(registry: Registry) -> list[tuple[EngineSpec, EnvSetting]]:
    return [(engine, setting) for engine in registry.engines.values() for setting in engine.env]


def test_every_engine_variable_is_declared(registry: Registry) -> None:
    read = dict(re.findall(r'\b([A-Z][A-Z0-9_]*)="\$\{\1(:?-)', settings_block()))
    globals_and_benchmarks = {"PORT", "BIND", "CTX"} | {name for name in read if name.startswith("CYBENCH_")}

    assert {name for name, _ in read.items() if name not in globals_and_benchmarks} == {
        setting.name for _, setting in every_setting(registry)
    }
    for engine, setting in every_setting(registry):
        assert setting.keep_empty == (read[setting.name] == "-"), setting.name
        assert setting.name == "DRAFTER_27B_REPO" or PREFIX[setting.name.split("_")[0]] == engine.name, setting.name


def test_setting_defaults_match_oracle(registry: Registry) -> None:
    names = [setting.name for _, setting in every_setting(registry)]
    tf_pin = pins(registry, "tensorfold")["tarball_sha256"]

    unset = oracle_variables(names)
    empty = oracle_variables(names, dict.fromkeys(names, ""))

    for _, setting in every_setting(registry):
        if setting.name == "TF_SHA256":  # computed: the pinned SHA-256 when TF_VERSION is its default
            assert (setting.default, unset[setting.name], empty[setting.name]) == ("", tf_pin, tf_pin)
            assert registry.setting("TF_VERSION").default == "1.3.6"  # the version `TF_SHA256_1_3_6` is for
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
    ruled = [(engine, setting) for engine, setting in every_setting(registry) if setting.message is not None]
    carrier = next(b for b in registry.builds() if b.options.get("refusal_projection") is True)  # takes every default
    context = {"PORT": "8000", "TF_VERSION": "9.9.9"}  # a TensorFold version without a pinned SHA-256

    assert {setting.name for _, setting in ruled} == {
        "PS_REFUSAL_PROJECTION", "LLAMA_ABL_MTP", "VG_PREFIX_CACHE", "VF_KV_DTYPE", "TF_PROMPT_CACHE_GIB", "VG_PORT",
        "SG_PORT", "TF_SHA256",
    }  # fmt: skip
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
        other = next(b for b in registry.builds() if b.engine != engine.name)
        elsewhere = oracle_check(call("check_options", other.model, other.engine), {setting.name: "bogus"})
        assert (elsewhere != "") == (setting.checked == "start"), setting.name
