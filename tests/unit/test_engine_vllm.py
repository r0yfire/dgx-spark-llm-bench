"""The vLLM engine (spark-llm.sh vllm: needs_drafter 282-283, install 293, set_model_args 1284, missing_for 1302-1305,
vllm_start 1485-1505 with vllm_auth_module before stop_all 1546, wait_ready 1435, write_active 1573-1576; engine map
1.5), driven with the builds the real model files declare and checked against the oracle's own functions on the same
tree."""

import json
import secrets
from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core import vllm
from spark_llm.core.engine import ExtraDownload, Launch, Prepared
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.core.state import ActiveState
from spark_llm.engines.vllm.engine import Vllm
from spark_llm.errors import EngineExited, SparkLlmError
from spark_llm.registry import Registry
from spark_llm.schema import Build
from tests.fakes import ConsoleLine
from tests.fakes.http import HiddenKey
from tests.unit.half_drafter import Lock, declarations, half_a_drafter
from tests.unit.machine import Machine, registry
from tests.unit.oracle_shell import call, is_oracle_build, oracle_calls
from tests.unit.test_engine_llamacpp import home_machine, oracle_env, ready, rendered

IMAGE = registry().setting("VLLM_IMAGE").default  # pinned by digest (Task 24): the oracle is given it (oracle_env)
CUSTOM = "registry.example/vllm:custom"
# The builds the oracle has a row for, which the tests below compare with it; those added since are tested below.
BUILDS = [build for build in registry().builds() if build.engine == "vllm" and is_oracle_build(build)]
IDS = [build.model for build in BUILDS]
MTP = '{"method":"mtp","num_speculative_tokens":4}'
DFLASH = '{"method":"dflash","num_speculative_tokens":8}'
EXTRA = "--a 'b c'  x*  \"*\""
ENV_FORMAT = "{{range .Config.Env}}{{println .}}{{end}}"
ENVLINES = "PATH=/usr/bin\nPYTHONPATH=/workspace/lib\n\n"  # what the image sets: its own PYTHONPATH kept behind ours
PS_ALL = ["docker", "ps", "-a", "--format", "{{.Names}}"]
PS_LABELED = ["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"]
DRAFTER = "qwen27b-dflash2"
FIX_NOTE = "cleared actorder on non-group quantization groups"
# Each build's config.json when installed: the abliterated build needs no correction; RedHatAI's stock one records
# actorder "static" on an FP8 per-channel group, which vllm_config_fix clears in a copy it mounts over the original.
CONFIGS = {
    "qwen-nvfp4": json.dumps({"architectures": ["Qwen3ForCausalLM"], "quantization_config": {"quant_method": "x"}}),
    "qwen27b-stock-nvfp4": json.dumps(
        {
            "architectures": ["Qwen3ForCausalLM"],
            "quantization_config": {
                "config_groups": {
                    "group_0": {"weights": {"num_bits": 4, "strategy": "tensor_group", "actorder": None}},
                    "group_1": {"weights": {"num_bits": 8, "strategy": "channel", "actorder": "static"}},
                }
            },
        },
        indent=2,
    ),
    DRAFTER: json.dumps({"architectures": ["DFlash2DraftModel"]}),
}

# The oracle's docker, replaced: an image is there when HAVE_IMAGE=1 (its ID sha256:feed, its environment ENVLINES);
# a container runs when RUNNING=1; curl (kcurl's /version) prints VERSION_BODY; date is the world's instant.
PRELUDE = r"""
docker(){
  case "$1 $2" in
    "image inspect")
      [ "${HAVE_IMAGE:-1}" = 1 ] || return 1
      if [ "$3" = -f ]; then
        if [ "$4" = '{{.Id}}' ]; then echo "sha256:feed"; else printf '%s' "${ENVLINES:-}"; fi
      fi
      return 0 ;;
    "ps -a") return 0 ;;
    "inspect --type") [ "${RUNNING:-1}" = 1 ] && echo true || echo false ;;
    "logs --tail") printf 'loading\nCUDA error' ;;
  esac
}
need_docker(){ :; }
date(){ echo 2026-12-04T10:00:00+0000; }
curl(){ cat >/dev/null; printf '%s' "${VERSION_BODY:-}"; }
"""


def engine(m: Machine) -> Vllm:
    found = app.engine_class(registry().engines["vllm"])(m.ctx, registry().engines["vllm"])
    assert isinstance(found, Vllm)
    return found


def install(m: Machine, tmp_path: Path, folder: str, text: str | None = None) -> Path:
    """`folder`'s config.json (CONFIGS', or `text`), on disk for the oracle and in the fakes for the package."""
    path = tmp_path / "spark-llm" / "models" / folder / "config.json"
    content = CONFIGS[folder] if text is None else text
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    if m.files.exists(path):
        m.files.remove(path)  # installed again, with other contents
    m.files.add_file(path, content)
    return path


def spec_env(spec: str | None) -> dict[str, str]:
    """VLLM_SPEC unset (None: the MTP default), set empty (off) or set."""
    return {} if spec is None else {"VLLM_SPEC": spec}


SPECS = {"default": None, "dflash": DFLASH, "off": ""}


def test_the_engine_is_found_by_its_folder() -> None:
    assert app.engine_class(registry().engines["vllm"]) is Vllm
    assert IDS == ["qwen27b-abl", "qwen27b"]


# ---------------------------------------------------------------- model arguments and the drafter


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_model_args_are_set_model_args(build: Build, tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    [(status, oracle)] = oracle_calls([f'set_model_args vllm {build.model}; printf "%s\\n" "${{MODEL_ARGS[@]}}"'])

    assert status == 0
    assert engine(m).model_args(build) == oracle.split("\n")


@pytest.mark.parametrize("repo", [None, "example/Qwen3.8-27B-Drafter"], ids=["default-repo", "repo"])
@pytest.mark.parametrize("spec", list(SPECS))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_extra_downloads_are_needs_drafter(build: Build, spec: str, repo: str | None, tmp_path: Path) -> None:
    # install_model 288-291: `needs_drafter M vllm` (a 27B model, VLLM_SPEC naming dflash) downloads the drafter
    env = {**spec_env(SPECS[spec]), **({} if repo is None else {"DRAFTER_27B_REPO": repo})}
    m = home_machine(tmp_path, env)
    [(_, needs), (_, folder), (_, named)] = oracle_calls(
        [f"needs_drafter {build.model} vllm && echo yes || echo no", "drafter_27b", 'printf %s "$DRAFTER_27B_REPO"'],
        oracle_env(tmp_path, env),
    )

    # the default repo at its pin (Task 24; the oracle downloads its head), another repo as given
    revision = registry().setting("DRAFTER_27B_REPO").revision if repo is None else None
    expected = [ExtraDownload("DFlash2 drafter", named, revision, Path(folder))] if needs == "yes" else []
    assert engine(m).extra_downloads(build) == expected
    assert (needs == "yes") == (spec == "dflash")


# ---------------------------------------------------------------- missing


@pytest.mark.parametrize("spec", list(SPECS))
@pytest.mark.parametrize("drafter", [True, False], ids=["drafter", "no-drafter"])
@pytest.mark.parametrize("image", [True, False], ids=["image", "no-image"])
@pytest.mark.parametrize("weights", ["config", "empty", "none"])
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_missing_is_missing_for(
    build: Build, weights: str, image: bool, drafter: bool, spec: str, tmp_path: Path
) -> None:
    env = spec_env(SPECS[spec])
    m = home_machine(tmp_path, env)
    if weights != "none":
        install(m, tmp_path, build.folder, "" if weights == "empty" else None)  # [ -s ]: an empty file is missing
    if drafter:
        install(m, tmp_path, DRAFTER)
    m.commands.answer(["docker", "image", "inspect", IMAGE], returncode=0 if image else 1)
    [(status, oracle)] = oracle_calls(
        [call("missing_for", build.model, "vllm")],
        oracle_env(tmp_path, {**env, "HAVE_IMAGE": str(int(image))}),
        prelude=PRELUDE,
    )

    assert status == 0
    assert engine(m).missing(build) == ([] if oracle == "" else oracle.split("\n"))


# ---------------------------------------------------------------- install


def test_install_pulls_the_image_every_time(tmp_path: Path) -> None:
    m = home_machine(tmp_path, {"VLLM_IMAGE": CUSTOM})

    engine(m).install(BUILDS[0])

    assert [run.argv for run in m.commands.runs] == [["docker", "pull", CUSTOM]]
    assert engine(m).images() == {CUSTOM: "pulled"}


# ---------------------------------------------------------------- the start, as a dry run prints it

START_ENVS = {
    "default": {},
    "ctx": {"CTX": "131072"},
    "spec-off": {"VLLM_SPEC": ""},
    "spec-dflash": {"VLLM_SPEC": DFLASH},
    "gpu-util": {"VLLM_GPU_UTIL": "0.55"},
    "vllm-extra": {"VLLM_EXTRA": EXTRA},
    "qwen-extra": {"QWEN_EXTRA": EXTRA},
    "both-extra": {"VLLM_EXTRA": "-x 1", "QWEN_EXTRA": EXTRA},
    "bind-port": {"BIND": "127.0.0.1", "PORT": "8100"},
    "image": {"VLLM_IMAGE": CUSTOM},
}


@pytest.mark.parametrize("env", list(START_ENVS.values()), ids=list(START_ENVS))
@pytest.mark.parametrize("installed", [True, False], ids=["installed", "empty"])
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_dry_run_start_is_the_oracles(build: Build, installed: bool, env: dict[str, str], tmp_path: Path) -> None:
    # The whole dry run of a start (spark-llm.sh 1521-1562): the missing verdict, stop_all's lines, then vllm_start,
    # which has no dry-run branch but the key's: the config fix (written nowhere, its path still mounted), the image's
    # PYTHONPATH, its say line and the `+ docker run ...` (G1, G4, G7). x* is globbed in the run's folder.
    m = home_machine(tmp_path, env, dry_run=True)
    work = tmp_path / "work"
    work.mkdir()
    for name in ("x1.txt", "x2.txt"):
        (work / name).write_text("")
        m.files.add_file(work / name)
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"cwd": work}))
    if installed:
        install(m, tmp_path, build.folder)
        install(m, tmp_path, DRAFTER)
    image = env.get("VLLM_IMAGE", IMAGE)
    m.commands.answer(["docker", "info"])  # need_docker (the oracle's is replaced: PRELUDE)
    m.commands.answer(["docker", "image", "inspect", image], returncode=0 if installed else 1)
    m.commands.answer(PS_ALL)
    m.commands.answer(PS_LABELED)
    inspect_env = ["docker", "image", "inspect", "-f", ENV_FORMAT, image]
    m.commands.answer(inspect_env, ENVLINES if installed else "[]\n", returncode=0 if installed else 1)

    app.lifecycle(m.ctx).start(build.model, "vllm")
    # set +u: vllm_start expands arrays that may be empty ("${fixmount[@]}"), which the Mac's bash 3.2 refuses under
    # set -u; bash 4.4 and later (the Spark's 5.2) expand them to nothing.
    [(status, oracle)] = oracle_calls(
        [f"cd {work} && DRY=1 && set +u && start_model {build.model} vllm"],
        oracle_env(tmp_path, {**env, "HAVE_IMAGE": str(int(installed)), "ENVLINES": ENVLINES}),
        prelude=PRELUDE,
    )

    assert status == 0
    assert rendered(m.console.lines) == oracle
    assert ("/vllm-config/" in oracle) == (installed and build.model == "qwen27b")  # the fix, mounted, not written
    assert not m.files.exists(tmp_path / "spark-llm" / "vllm-config")
    # a dry run never makes the key, and reads it only for a build with container_env (none here: its own tests)
    assert not m.files.exists(tmp_path / "spark-llm" / ".api_key")
    assert m.commands.unused() == []


# ---------------------------------------------------------------- a real start


def real_start_machine(
    tmp_path: Path, model: str = "qwen27b", env: dict[str, str] | None = None, config: str | None = None
) -> tuple[Machine, str, list[str]]:
    """A machine where `model` on vllm is installed (its config.json CONFIGS', or `config`), a container of ours
    (llm-old) runs, and the new server answers with the key; with the key, and the docker run the start makes (for an
    oracle build)."""
    build = registry().resolve(model, "vllm")
    m = home_machine(tmp_path, {"BIND": "127.0.0.1", "PATH": "/usr/bin", **(env or {})})
    install(m, tmp_path, build.folder, config)
    install(m, tmp_path, DRAFTER)
    base = tmp_path / "spark-llm"
    key = f"sk-local-{secrets.token_hex(16)}"
    m.files.add_file(base / ".api_key", f"{key}\n", mode=0o600)
    m.commands.answer(["docker", "info"])
    m.commands.answer(["docker", "image", "inspect", IMAGE])
    m.commands.answer(PS_ALL, "llm-old\n")
    m.commands.answer(PS_LABELED, "llm-old\n")
    m.commands.answer(["docker", "image", "inspect", "-f", ENV_FORMAT, IMAGE], ENVLINES)
    running = ["docker", "inspect", "--type", "container", "-f", "{{.State.Running}}", f"llm-{model}"]
    m.commands.answer(running, "true\n")
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:feed\n")
    ready(m, key)
    m.http.answer("GET", "http://127.0.0.1:8000/version", 200, '{"version":"0.15.1"}\n', key=key)
    fix = ["-v", f"{base}/vllm-config/{model}-config.json:/model/config.json:ro"] if model == "qwen27b" else []
    run = [
        "docker", "run", "-d", "--name", f"llm-{model}", "--label", "spark-llm=1", "--gpus", "all", "--ipc=host",
        "-p", "127.0.0.1:8000:8000", "-e", "TORCH_CUDA_ARCH_LIST=12.1a", "-e", "CUTE_DSL_ARCH=sm_121a",
        "-e", "VLLM_USE_FLASHINFER_SAMPLER=1", "-e", "VLLM_ENABLE_CUDA_COMPATIBILITY=0",
        "-e", "VLLM_API_KEY", "-e", "PYTHONPATH=/opt/spark-llm-auth:/workspace/lib",
        "-v", f"{base}/vllm-auth:/opt/spark-llm-auth:ro", "-v", f"{base}/models/{build.folder}:/model:ro", *fix,
        "--entrypoint", "vllm", IMAGE, "serve", "/model", "--served-model-name", build.served,
        "--speculative-config", MTP, "--gpu-memory-utilization", "0.70", "--max-model-len", "262144",
        "--max-num-seqs", "4", "--trust-remote-code",
        "--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
        "--middleware", "spark_llm_auth.RequireApiKey", "--host", "0.0.0.0", "--port", "8000",
    ]  # fmt: skip
    return m, key, run


@pytest.mark.parametrize("model", IDS)
def test_a_real_start_writes_the_middleware_runs_the_container_and_writes_the_active_state(
    model: str, tmp_path: Path
) -> None:
    # vllm_auth_module before stop_all (1546); the config fix and the image's PYTHONPATH after it, in vllm_start
    # (1489-1491, G14); then the docker run, the wait with /invocations among the routes that must refuse (1404), and
    # write_active's vllm keys (1573-1576).
    m, _, run = real_start_machine(tmp_path, model)
    base = tmp_path / "spark-llm"
    at_sweep: list[tuple[bool, bool]] = []
    m.commands.run_returns(
        ["docker", "rm", "-f", "llm-old"],
        0,
        effect=lambda: at_sweep.append(
            (m.files.exists(base / "vllm-auth" / "spark_llm_auth.py"), m.files.exists(base / "vllm-config"))
        ),
    )

    app.lifecycle(m.ctx).start(model, "vllm")

    assert [call.argv for call in m.commands.runs] == [["docker", "rm", "-f", "llm-old"], run]
    assert at_sweep == [(True, False)]  # the middleware is there before stop_all, the fix only after it
    assert m.files.read_text(base / "vllm-auth" / "spark_llm_auth.py") == vllm.MODULE
    build = registry().resolve(model, "vllm")
    assert m.console.texts("say") == [
        "Stopping llm-old",
        f"Starting {build.title} on vLLM (speculative: {MTP}, 262144 ctx, gpu-util 0.70)",
        "Waiting for the server (first start can take 10+ minutes: weights load, kernels compile)",
        "Auth check passed: requests without a valid key are refused (/v1/chat/completions /invocations and other "
        "inference paths)",
        f"Ready: http://127.0.0.1:8000/v1  (model: {build.served}, engine: vllm)",
    ]
    meta = json.loads(m.files.read_text(base / ".active.json"))
    assert {name: meta[name] for name in ("image", "image_id", "vllm_spec", "config_fix", "vllm_version")} == {
        "image": IMAGE,
        "image_id": "sha256:feed",
        "vllm_spec": MTP,
        "config_fix": FIX_NOTE if model == "qwen27b" else "",
        "vllm_version": "0.15.1",
    }
    assert m.files.exists(base / "vllm-config" / "qwen27b-config.json") == (model == "qwen27b")
    assert m.http.unused() == [] and m.commands.unused() == []


def test_key_passed_by_env_name_only(tmp_path: Path) -> None:
    # The key reaches vLLM as VLLM_API_KEY: `-e VLLM_API_KEY` (no value) copies it from the docker client's
    # environment, which is the run's own plus the key (1493-1499). It is in no argv.
    m, key, run = real_start_machine(tmp_path)

    app.lifecycle(m.ctx).start("qwen27b", "vllm")

    docker_run = m.commands.runs[-1]
    assert docker_run.argv == run
    assert docker_run.argv[docker_run.argv.index("VLLM_API_KEY") - 1] == "-e"
    in_argv = any(key in word or "VLLM_API_KEY=" in word for word in docker_run.argv)
    assert not in_argv
    assert docker_run.env is not None
    assert docker_run.env.names() == sorted({*m.ctx.settings.env, "VLLM_API_KEY"})
    given = docker_run.env.as_dict()
    got, want = HiddenKey(given.pop("VLLM_API_KEY")), HiddenKey(key)
    assert got == want
    assert given == dict(m.ctx.settings.env)


def test_dflash_adds_drafter_download_and_mount(tmp_path: Path) -> None:
    # VLLM_SPEC naming dflash: an install downloads the DFlash2 drafter after the weights (needs_drafter 283,
    # install_model 288-291), a start needs it (1305), mounts it read-only at /drafter after the config fix (1488,
    # 1500) and passes the spec to --speculative-config as given. Without dflash: none of the three.
    m, _, run = real_start_machine(tmp_path, env={"VLLM_SPEC": DFLASH})
    drafter = tmp_path / "spark-llm" / "models" / DRAFTER
    vllm_engine = engine(m)
    build = registry().resolve("qwen27b", "vllm")

    revision = registry().setting("DRAFTER_27B_REPO").revision  # its default repo's pin (Task 24)
    assert vllm_engine.extra_downloads(build) == [
        ExtraDownload("DFlash2 drafter", "z-lab/Qwen3.8-27B-DFlash2", revision, drafter)
    ]
    app.lifecycle(m.ctx).start("qwen27b", "vllm")

    entrypoint = run.index("--entrypoint")
    spec = run.index("--speculative-config")
    mount = ["-v", f"{drafter}:/drafter:ro"]
    expected = [*run[:entrypoint], *mount, *run[entrypoint:spec], "--speculative-config", DFLASH, *run[spec + 2 :]]
    assert m.commands.runs[-1].argv == expected
    m.files.remove(drafter / "config.json")
    m.commands.answer(["docker", "image", "inspect", IMAGE])
    assert vllm_engine.missing(build) == [f"DFlash2 drafter ({drafter})"]

    off = home_machine(tmp_path / "off", {"VLLM_SPEC": ""})
    off.commands.answer(["docker", "image", "inspect", IMAGE])
    assert engine(off).extra_downloads(build) == []
    assert not any(item.startswith("DFlash2 drafter") for item in engine(off).missing(build))


def test_a_config_json_it_cannot_read_ends_the_start_after_stop_all(tmp_path: Path) -> None:
    # vllm_config_fix runs in vllm_start, after stop_all (1489): the server that ran is stopped, nothing starts, and
    # the start fails naming the file (the oracle's python3 prints a traceback; differences.toml,
    # config-fix-unreadable).
    m, _, _ = real_start_machine(tmp_path)
    config = install(m, tmp_path, "qwen27b-stock-nvfp4", "{not json\n")

    with pytest.raises(SparkLlmError) as raised:
        app.lifecycle(m.ctx).start("qwen27b", "vllm")

    assert str(raised.value).startswith(f"cannot read {config}: Expecting property name")
    assert [call.argv for call in m.commands.runs] == [["docker", "rm", "-f", "llm-old"]]


# ---------------------------------------------------------------- liveness


def test_check_alive_reads_the_container_state_and_shows_its_logs_when_gone(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    inspect = ["docker", "inspect", "--type", "container", "-f", "{{.State.Running}}", "llm-qwen27b"]
    m.commands.answer(inspect, "true\n")
    m.commands.answer(inspect, "false\n")
    m.commands.answer(["docker", "logs", "--tail", "60", "llm-qwen27b"], "loading\n", stderr="CUDA error")
    vllm_engine = engine(m)

    vllm_engine.check_alive(BUILDS[1], Launch("llm-qwen27b"))
    with pytest.raises(EngineExited) as raised:
        vllm_engine.check_alive(BUILDS[1], Launch("llm-qwen27b"))
    assert (raised.value.message, raised.value.cleanup) == ("container llm-qwen27b exited", None)  # not removed
    assert raised.value.show_tail is not None
    raised.value.show_tail()

    assert m.console.lines == [ConsoleLine("out", "loading\nCUDA error")]


# ---------------------------------------------------------------- the run configuration


@pytest.mark.parametrize("version", ['{"version":"0.15.1"}', "", "not json"], ids=["json", "none", "text"])
@pytest.mark.parametrize(
    "env",
    [{}, {"VLLM_SPEC": "", "VLLM_GPU_UTIL": "0.55"}, {"VLLM_SPEC": DFLASH, "QWEN_EXTRA": EXTRA},
     {"VLLM_EXTRA": "-x 1", "QWEN_EXTRA": EXTRA, "VLLM_IMAGE": CUSTOM}],
    ids=["default", "spec-off", "dflash-qwen-extra", "extra-image"],
)  # fmt: skip
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_active_json_is_write_actives(build: Build, env: dict[str, str], version: str, tmp_path: Path) -> None:
    m = home_machine(tmp_path, env)
    install(m, tmp_path, build.folder)
    install(m, tmp_path, DRAFTER)
    base = tmp_path / "spark-llm"
    key = f"sk-local-{secrets.token_hex(16)}"
    m.files.add_file(base / ".api_key", f"{key}\n", mode=0o600)
    (base / ".api_key").write_text(f"{key}\n")
    image = env.get("VLLM_IMAGE", IMAGE)
    m.commands.answer(["docker", "image", "inspect", "-f", ENV_FORMAT, image], ENVLINES)
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", image], "sha256:feed\n")
    m.http.answer("GET", "http://127.0.0.1:8000/version", 200 if version else 0, version, key=key)
    vllm_engine = engine(m)
    prepared = Prepared(m.ctx.settings.ctx, vllm_engine.model_args(build))
    oracle_state = tmp_path / "oracle-state"

    launch = vllm_engine.launch(build, prepared)
    ActiveState(m.ctx).write(build, prepared.context, lambda: vllm_engine.run_config(build, prepared, launch))
    [(status, _)] = oracle_calls(
        [f"ACTIVE={oracle_state}/a; ACTIVE_META={oracle_state}/a.json; mkdir -p {oracle_state}; "
         f"VLLM_CONFIG_FIX=$(vllm_config_fix {build.model}); write_active {build.model} vllm llm-x"],
        oracle_env(tmp_path, {**env, "VERSION_BODY": version}),
        prelude=PRELUDE,
    )  # fmt: skip

    assert status == 0
    package = json.loads(m.files.read_text(base / ".active.json"))
    oracle = json.loads((oracle_state / "a.json").read_text())
    assert package == oracle | {"started": package["started"]}
    assert package["config_fix"] == (FIX_NOTE if build.model == "qwen27b" else "")


# ---------------------------------------------------------------- a build whose drafter is half declared


@pytest.mark.parametrize("action", ["install", "start", "dry-install", "dry-start"])
@pytest.mark.parametrize("spec", list(SPECS))
@pytest.mark.parametrize("kept", ["drafter", "drafter_repo"])
def test_a_build_with_half_a_drafter_is_refused_at_install_and_start(
    kept: str, spec: str, action: str, tmp_path: Path
) -> None:
    # Nothing in the schema ties drafter to drafter_repo: a build of a model file with one and not the other is
    # refused at the first step of an install or a start, with or without dflash (Task 14 review, F2): before the
    # preflight (Docker included), the lock, the Hugging Face CLI, any download or anything stopped. The engine's own
    # reads of its drafter (the install's extra downloads, the start's missing items) refuse it too.
    m = home_machine(tmp_path, spec_env(SPECS[spec]), dry_run=action.startswith("dry"))
    lone = half_a_drafter(m, tmp_path, BUILDS[1], kept)
    lock = Lock()

    with pytest.raises(SparkLlmError) as raised:
        getattr(Lifecycle(m.ctx, app.engines(m.ctx), lock=lock), action.removeprefix("dry-"))("qwen27b", "vllm")

    assert str(raised.value).startswith(f"the vllm build of qwen27b has the option {kept} but not ")
    assert (m.commands.calls, m.console.lines, lock.taken) == ([], [], 0)
    m.commands.answer(["docker", "image", "inspect", IMAGE], repeat=True)
    for hook in (engine(m).extra_downloads, engine(m).missing):
        with pytest.raises(SparkLlmError, match=f"^the vllm build of qwen27b has the option {kept} but not "):
            hook(lone)


@pytest.mark.parametrize("spec", ["default", "off"])
def test_a_build_without_a_drafter_downloads_and_mounts_none(spec: str, tmp_path: Path) -> None:
    # A vllm build that declares no drafter gets none: the oracle's one drafter folder belongs to the 27B family, which
    # the model files say through the option. With VLLM_SPEC naming dflash it is refused (the next test).
    m, _, _ = real_start_machine(tmp_path, env=spec_env(SPECS[spec]))
    bare = without_drafter(BUILDS[1])
    vllm_engine = engine(m)

    assert vllm_engine.extra_downloads(bare) == []
    m.files.remove(tmp_path / "spark-llm" / "models" / DRAFTER / "config.json")
    assert vllm_engine.missing(bare) == []
    vllm_engine.launch(bare, Prepared("262144", vllm_engine.model_args(bare)))
    assert "/drafter:ro" not in " ".join(m.commands.runs[-1].argv)


def without_drafter(build: Build) -> Build:
    return build.model_copy(
        update={"options": {k: v for k, v in build.options.items() if k not in ("drafter", "drafter_repo")}}
    )


NO_DRAFTER = (
    "VLLM_SPEC names dflash, but the vllm build of {model} has no DFlash2 drafter (the options drafter and "
    "drafter_repo): set VLLM_SPEC to an MTP spec, or empty for none"
)


@pytest.mark.parametrize("action", ["install", "start", "dry-install", "dry-start"])
def test_dflash_on_a_build_without_a_drafter_is_refused_at_once(action: str, tmp_path: Path) -> None:
    # vLLM itself would refuse a dflash spec with no draft model only once the container runs (review of Task 32,
    # M8): the install and the start refuse it first, before Docker, the lock, a download or anything stopped. No
    # oracle build lacks a drafter, so no oracle behavior changes.
    [build] = [build for build in registry().builds() if build.engine == "vllm" and "drafter" not in build.options]
    m = home_machine(tmp_path, spec_env(DFLASH), dry_run=action.startswith("dry"))
    lock = Lock()

    with pytest.raises(SparkLlmError) as raised:
        getattr(Lifecycle(m.ctx, app.engines(m.ctx), lock=lock), action.removeprefix("dry-"))(build.model, "vllm")

    assert str(raised.value) == NO_DRAFTER.format(model=build.model)
    assert (m.commands.calls, m.console.lines, lock.taken) == ([], [], 0)
    for hook in (engine(m).extra_downloads, engine(m).missing):
        with pytest.raises(SparkLlmError, match=r"^VLLM_SPEC names dflash, but "):
            hook(build)
    with pytest.raises(SparkLlmError, match=r"^VLLM_SPEC names dflash, but "):
        engine(m).launch(build, Prepared("262144", []))


# ---------------------------------------------------------------- the builds added since v1.0.0 (Task 32)

ADDED = [build for build in registry().builds() if build.engine == "vllm" and not is_oracle_build(build)]
# NVIDIA's ModelOpt checkpoint's config.json, as far as the start reads it: its quantization groups record no actorder
NVIDIA_CONFIG = json.dumps({
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "quantization_config": {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
        "config_groups": {
            "group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}},
            "group_1": {"weights": {"num_bits": 8, "type": "float"}},
        },
    },
})  # fmt: skip
# What each build added since serves with, by (model, engine): its config.json, as far as the start reads it, its
# flags, and the variables its container gets after the engine's own (the option container_env). A build added later
# adds its entry here (review of Task 32, M4).
ADDED_SERVES = {
    ("qwen4", "vllm"): (
        NVIDIA_CONFIG,
        # Qwen4's parsers and the n-gram table read from the checkpoint's own files, as AEON's single-Spark Qwen4
        # recipe on the pinned image serves it
        ["--reasoning-parser", "qwen4", "--enable-auto-tool-choice", "--tool-call-parser", "qwen4",
         "--engram-config", '{"disk_offload": true}'],
        ["-e", "AEON_PLE_FILE_DIR="],  # the image's file-backed table under /ple, off
    ),
}  # fmt: skip


def test_every_added_build_says_what_it_serves_with() -> None:
    assert sorted((build.model, build.engine) for build in ADDED) == sorted(ADDED_SERVES)


def added_run(tmp_path: Path, build: Build, key_env: list[str], container_env: list[str], args: list[str]) -> list[str]:
    base = tmp_path / "spark-llm"
    return [
        "docker", "run", "-d", "--name", f"llm-{build.model}", "--label", "spark-llm=1", "--gpus", "all", "--ipc=host",
        "-p", "127.0.0.1:8000:8000", "-e", "TORCH_CUDA_ARCH_LIST=12.1a", "-e", "CUTE_DSL_ARCH=sm_121a",
        "-e", "VLLM_USE_FLASHINFER_SAMPLER=1", "-e", "VLLM_ENABLE_CUDA_COMPATIBILITY=0", *key_env,
        "-e", "PYTHONPATH=/opt/spark-llm-auth:/workspace/lib", *container_env,
        "-v", f"{base}/vllm-auth:/opt/spark-llm-auth:ro", "-v", f"{base}/models/{build.folder}:/model:ro",
        "--entrypoint", "vllm", IMAGE, "serve", "/model", "--served-model-name", build.served,
        "--speculative-config", MTP, "--gpu-memory-utilization", "0.70", "--max-model-len", "262144",
        "--max-num-seqs", "4", "--trust-remote-code", *args,
        "--middleware", "spark_llm_auth.RequireApiKey", "--host", "0.0.0.0", "--port", "8000",
    ]  # fmt: skip


@pytest.mark.parametrize("build", ADDED, ids=[build.model for build in ADDED])
def test_an_added_build_serves_with_its_flags_container_variables_and_mtp_head(build: Build, tmp_path: Path) -> None:
    # The default VLLM_SPEC drafts with the checkpoint's own MTP head, and no VLLM_SPEC but dflash (refused) fetches
    # a drafter for it; its variables go after the engine's own, its flags after the engine's
    config, args, container_env = ADDED_SERVES[(build.model, build.engine)]
    m, key, _ = real_start_machine(tmp_path, build.model, config=config)

    assert engine(m).model_args(build) == args
    app.lifecycle(m.ctx).start(build.model, "vllm")  # a real start: nothing missing

    docker_run = m.commands.runs[-1]
    assert docker_run.argv == added_run(tmp_path, build, ["-e", "VLLM_API_KEY"], container_env, args)
    assert not any(key in word for word in docker_run.argv)
    assert "/vllm-config/" not in " ".join(docker_run.argv)  # nothing in its config.json to correct
    for spec in ("default", "off"):
        assert engine(home_machine(tmp_path / spec, spec_env(SPECS[spec]))).extra_downloads(build) == []


# ---------------------------------------------------------------- the option container_env (Task 32)


def with_container_env(m: Machine, tmp_path: Path, variables: str) -> Build:
    """Give the machine the registry loaded from a copy of the model files in which the qwen4 vllm build's
    container_env is `variables` (TOML inline-table text); returns that build."""
    root = declarations(tmp_path)
    path = root / "models" / "60-qwen4.toml"
    text = path.read_text()
    line = 'container_env = { AEON_PLE_FILE_DIR = "" }'
    assert text.count(line) == 1
    path.write_text(text.replace(line, f"container_env = {variables}"))
    loaded = Registry.load(root)
    object.__setattr__(m.ctx, "registry", loaded)
    return loaded.resolve("qwen4", "vllm")


def test_container_env_goes_after_the_engines_own_variables_in_order(tmp_path: Path) -> None:
    m, _, _ = real_start_machine(tmp_path, "qwen4", config=NVIDIA_CONFIG)
    build = with_container_env(m, tmp_path / "declarations-copy", '{ B_SECOND = "2", A_FIRST = "one two", EMPTY = "" }')

    assert (engine(m).need_gb(build), engine(m).context(build)) == (80, "262144")  # the checks pass such a build
    engine(m).launch(build, Prepared("262144", engine(m).model_args(build)))

    argv = m.commands.runs[-1].argv
    at = argv.index("PYTHONPATH=/opt/spark-llm-auth:/workspace/lib") + 1
    assert argv[at : at + 6] == ["-e", "B_SECOND=2", "-e", "A_FIRST=one two", "-e", "EMPTY="]
    assert argv[at + 6] == "-v"


ENGINE_SETS = ["VLLM_API_KEY", "PYTHONPATH", "TORCH_CUDA_ARCH_LIST", "CUTE_DSL_ARCH", "VLLM_USE_FLASHINFER_SAMPLER",
               "VLLM_ENABLE_CUDA_COMPATIBILITY"]  # fmt: skip
# Every form the screen refuses (docs/engines/vllm.md lists them), each once at least, in any case; the last is a vLLM
# knob with TOKEN as a word, refused all the same
CREDENTIALS = ["HF_TOKEN", "OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY", "DB_PASSWORD", "GITHUB_TOKEN", "AUTHORIZATION",
               "BEARER", "PASSPHRASE", "AUTHKEY", "DB_PWD", "COOKIE", "GH_PAT", "hf_token", "GITHUBTOKEN", "AUTHTOKEN",
               "HFTOKEN", "TOKEN_FILE", "MY_SECRETS", "PASSWD", "GCP_CREDENTIALS", "OPENAIAPIKEY", "AUTH_KEY",
               "ACCESSKEY", "PRIVATE_KEYS", "KEY", "SSH_KEYS", "SESSION_COOKIES", "PAT",
               "VLLM_MAX_STOP_TOKEN_IDS"]  # fmt: skip
# Names the screen lets through (a list of words, not a guarantee: docs/engines/vllm.md): a credential word only as a
# part of another word (vLLM's knobs named with TOKENS among them), or none
NOT_CREDENTIALS = ["TOKENIZERS_PARALLELISM", "VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE", "VLLM_MAX_TOKENIZE_TOKENS",
                   "MAX_TOKENS", "NUM_TOKENS", "KEYBOARD_LAYOUT", "MONKEY", "ACCESS_KEYBOARD", "PATH_PREFIX",
                   "LD_LIBRARY_PATH", "AEON_DRAFT_LMHEAD_FP8", "AEON_PLE_FILE_DIR"]  # fmt: skip
NOT_NAMES = ["1ST", "A-B", "A B", "A=B"]


def refusal(name: str) -> str:
    if name in ENGINE_SETS:
        return f"the vllm build of qwen4 sets {name} in its option container_env, which the engine sets itself"
    if name in CREDENTIALS:
        return (
            f"the vllm build of qwen4 sets {name} in its option container_env, a name for a credential: a secret "
            "never goes on a command line"
        )
    return f"the vllm build of qwen4 has {name!r} in its option container_env, which is no variable name"


@pytest.mark.parametrize("action", ["install", "start", "dry-install", "dry-start"])
@pytest.mark.parametrize("name", [*ENGINE_SETS, *CREDENTIALS, *NOT_NAMES])
def test_a_container_variable_the_engine_sets_names_a_credential_or_is_no_name_is_refused_at_once(
    name: str, action: str, tmp_path: Path
) -> None:
    m = home_machine(tmp_path, dry_run=action.startswith("dry"))
    build = with_container_env(m, tmp_path, f'{{ "{name}" = "x" }}')
    lock = Lock()

    with pytest.raises(SparkLlmError) as raised:
        getattr(Lifecycle(m.ctx, app.engines(m.ctx), lock=lock), action.removeprefix("dry-"))("qwen4", "vllm")

    assert str(raised.value) == refusal(name)
    assert (m.commands.calls, m.console.lines, lock.taken) == ([], [], 0)
    with pytest.raises(SparkLlmError):
        engine(m).launch(build, Prepared("262144", []))


@pytest.mark.parametrize("name", NOT_CREDENTIALS)
def test_a_name_with_no_credential_word_is_passed_on(name: str, tmp_path: Path) -> None:
    m, _, _ = real_start_machine(tmp_path, "qwen4", config=NVIDIA_CONFIG)
    build = with_container_env(m, tmp_path / "copy", f'{{ {name} = "1" }}')

    assert engine(m).need_gb(build) == 80 and engine(m).container_env(build) == {name: "1"}
    engine(m).launch(build, Prepared("262144", engine(m).model_args(build)))

    assert f"{name}=1" in m.commands.runs[-1].argv


HOLDING_REFUSAL = (
    "the vllm build of qwen4 sets HOLDS in its option container_env to a value that holds the API key: the key never "
    "goes on a command line"
)


@pytest.mark.parametrize("action", ["start", "dry-start", "install", "dry-install"])
def test_a_container_variable_holding_the_key_is_refused_before_anything_runs(action: str, tmp_path: Path) -> None:
    # The key is the state folder's, there before the start reads it: the value check runs with the name checks, at
    # the engine's first step (context, need_gb), before the lock, Docker or any download, so a start stops nothing
    # (llm-old runs) and a dry run prints nothing that holds it. Without a key file, no value can hold the key yet.
    m, key, _ = real_start_machine(tmp_path, "qwen4", config=NVIDIA_CONFIG)
    object.__setattr__(m.ctx.settings, "dry_run", action.startswith("dry"))
    with_container_env(m, tmp_path / "copy", f'{{ HOLDS = "prefix-{key}" }}')
    lock = Lock()

    with pytest.raises(SparkLlmError) as raised:
        getattr(Lifecycle(m.ctx, app.engines(m.ctx), lock=lock), action.removeprefix("dry-"))("qwen4", "vllm")

    assert str(raised.value) == HOLDING_REFUSAL
    assert (m.commands.calls, m.console.lines, lock.taken) == ([], [], 0)


@pytest.mark.parametrize("action", ["start", "dry-start"])
def test_a_key_file_that_is_not_utf8_ends_the_start_in_one_line(action: str, tmp_path: Path) -> None:
    # Re-review of Task 32 round 3, N-b: the container_env check reads the key file first, in a dry run too
    m, _, _ = real_start_machine(tmp_path, "qwen4", config=NVIDIA_CONFIG)
    object.__setattr__(m.ctx.settings, "dry_run", action.startswith("dry"))
    with_container_env(m, tmp_path / "copy", '{ AEON_PLE_FILE_DIR = "" }')
    key_file = tmp_path / "spark-llm" / ".api_key"
    m.files.remove(key_file)
    m.files.add_file(key_file, b"sk-local-\xff\n", mode=0o600)
    lock = Lock()

    with pytest.raises(SparkLlmError) as raised:
        getattr(Lifecycle(m.ctx, app.engines(m.ctx), lock=lock), action.removeprefix("dry-"))("qwen4", "vllm")

    assert str(raised.value) == f"the API key file {key_file} is not UTF-8 text"
    assert (m.commands.calls, m.console.lines, lock.taken) == ([], [], 0)


@pytest.mark.parametrize("action", ["start", "dry-start"])
def test_a_key_file_that_is_not_utf8_is_refused_before_the_running_container_is_stopped(
    action: str, tmp_path: Path
) -> None:
    # A build without container_env reads the key first for the container's environment, after stop_all: the start
    # refuses such a file before that, so llm-old keeps running and neither the middleware nor a container is made
    m, _, _ = real_start_machine(tmp_path, "qwen27b")
    object.__setattr__(m.ctx.settings, "dry_run", action.startswith("dry"))
    base = tmp_path / "spark-llm"
    key_file = base / ".api_key"
    m.files.remove(key_file)
    m.files.add_file(key_file, b"sk-local-\xff\n", mode=0o600)
    lock = Lock()

    with pytest.raises(SparkLlmError) as raised:
        getattr(Lifecycle(m.ctx, app.engines(m.ctx), lock=lock), action.removeprefix("dry-"))("qwen27b", "vllm")

    assert str(raised.value) == f"the API key file {key_file} is not UTF-8 text"
    assert (m.commands.runs, m.console.lines, lock.taken) == ([], [], 0)  # llm-old not removed, nothing run
    assert not any(call.argv[:2] == ["docker", "ps"] for call in m.commands.queries)
    assert not m.files.exists(base / "vllm-auth")


def test_without_a_key_file_no_value_holds_the_key(tmp_path: Path) -> None:
    m, key, _ = real_start_machine(tmp_path, "qwen4", config=NVIDIA_CONFIG)
    build = with_container_env(m, tmp_path / "copy", f'{{ HOLDS = "prefix-{key}" }}')
    m.files.remove(tmp_path / "spark-llm" / ".api_key")

    passed = engine(m).container_env(build) == {"HOLDS": f"prefix-{key}"}  # a bool, not the key
    assert passed  # checked again at launch, once the start has made the key (a random one)
    assert not m.files.exists(tmp_path / "spark-llm" / ".api_key")  # read, never made, by the check


def test_a_container_variable_holding_the_key_is_refused_before_the_container_runs(tmp_path: Path) -> None:
    # The values are the model file's, as written; one that holds the key (by mistake) would put it on docker's
    # command line, so the launch refuses it, naming the variable and not its value
    m, key, _ = real_start_machine(tmp_path, "qwen4", config=NVIDIA_CONFIG)
    build = with_container_env(m, tmp_path / "copy", f'{{ HOLDS = "prefix-{key}" }}')

    with pytest.raises(SparkLlmError) as raised:
        engine(m).launch(build, Prepared("262144", engine(m).model_args(build)))

    assert str(raised.value) == (
        "the vllm build of qwen4 sets HOLDS in its option container_env to a value that holds the API key: the key "
        "never goes on a command line"
    )
    assert not any(call.argv[:2] == ["docker", "run"] for call in m.commands.runs)
    shown = key in str(raised.value) or any(key in line.text for line in m.console.lines)  # a bool, not the key
    assert not shown
