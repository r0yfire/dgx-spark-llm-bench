"""The llama.cpp engine (spark-llm.sh llamacpp: set_model_args 1285-1293, missing_for 1306-1309, install 294,
llama_start 1507-1519, wait_ready 1435, write_active 1577-1579), driven with the builds the real model files declare
and checked against the oracle's own functions on the same tree."""

import fnmatch
import json
import os
import secrets
from pathlib import Path

import pytest

from spark_llm import app, cli
from spark_llm.core import gguf as gguf_module
from spark_llm.core import serving
from spark_llm.core.engine import Launch, Prepared
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.core.lock import HELD_VARIABLE
from spark_llm.engines.llamacpp.engine import LlamaCpp
from spark_llm.errors import EngineExited, SparkLlmError
from spark_llm.registry import Registry
from spark_llm.schema import Build
from spark_llm.settings import Settings
from tests.fakes import ConsoleLine
from tests.unit.half_drafter import Lock, declarations
from tests.unit.machine import Machine, machine, registry
from tests.unit.oracle_shell import call, is_oracle_build, oracle_calls

# LLAMA_IMAGE's default, pinned by digest (Task 24). The oracle, whose default is the tag that digest was read from, is
# given the pinned images as VLLM_IMAGE and LLAMA_IMAGE (oracle_env), its own way to pin them, so both name one image.
IMAGE = registry().setting("LLAMA_IMAGE").default
PINNED_IMAGES = {name: registry().setting(name).default for name in ("VLLM_IMAGE", "LLAMA_IMAGE")}
# The builds the oracle has a row for, which the tests below compare with it; those added since are tested below.
BUILDS = [build for build in registry().builds() if build.engine == "llamacpp" and is_oracle_build(build)]
IDS = [build.model for build in BUILDS]
EXTRA = "--a 'b c'  x*  \"*\""
# What each build's folder holds when installed: its GGUF shards (and the draft model), as the model files name them.
INSTALLED = {
    "cybertiel-q4": ["Cyber-Tiel-Coder-35B-A3B-UD-Q4_K_XL.gguf", "mmproj-F16.gguf"],
    "cybertiel-q8": ["Cyber-Tiel-Coder-35B-A3B-UD-Q8_K_XL.gguf"],
    "flashnext-iq3s": [f"IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000{i}-of-00003.gguf" for i in (1, 2, 3)],
    "flashnext-abl-iq3xxs": [
        *(f"Qwen3.8-Flash-Next-Uncensored-IQ3_XXS-0000{i}-of-00002.gguf" for i in (1, 2)),
        "Qwen3.8-Flash-Next-Uncensored-MTP-draft.gguf",
    ],
}

# The oracle's docker, replaced: the image is there when HAVE_IMAGE=1; a container runs when RUNNING=1; `run`
# prints as under --dry-run; date is the world's instant.
PRELUDE = r"""
docker(){
  case "$1 $2" in
    "image inspect") [ "${HAVE_IMAGE:-1}" = 1 ] || return 1; [ "$3" = -f ] && echo "sha256:feed"; return 0 ;;
    "ps -a") return 0 ;;
    "inspect --type") [ "${RUNNING:-1}" = 1 ] && echo true || echo false ;;
    "logs --tail") printf 'loading\nCUDA error' ;;
  esac
}
need_docker(){ :; }
date(){ echo 2026-12-04T10:00:00+0000; }
"""


def home_machine(tmp_path: Path, env: dict[str, str] | None = None, *, dry_run: bool = False) -> Machine:
    """A machine whose state folder is `tmp_path`/spark-llm, the same path the oracle's BASE gets here, so the two
    sides name the same files."""
    return machine({"SPARK_LLM_HOME": str(tmp_path / "spark-llm"), **(env or {})}, dry_run=dry_run,
                   which={"docker": "/usr/bin/docker"})  # fmt: skip


def install_weights(m: Machine, tmp_path: Path, folder: str, names: list[str] | None = None) -> Path:
    """The build's files, on disk (for the oracle) and in the fakes (for the package), at the same paths."""
    base = tmp_path / "spark-llm" / "models" / folder
    for name in INSTALLED[folder] if names is None else names:
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).write_bytes(b"gguf")
        m.files.add_file(base / name, b"gguf")
    return base


def engine(m: Machine) -> LlamaCpp:
    found = app.engine_class(registry().engines["llamacpp"])(m.ctx, registry().engines["llamacpp"])
    assert isinstance(found, LlamaCpp)
    return found


def oracle_env(tmp_path: Path, env: dict[str, str] | None = None) -> dict[str, str]:
    return {"SPARK_LLM_HOME": str(tmp_path / "spark-llm"), **PINNED_IMAGES, **(env or {})}


def rendered(lines: list[ConsoleLine]) -> str:
    """The console as the terminal shows it (say bold), without the trailing newline `$(...)` drops."""
    text = ""
    for line in lines:
        text += (
            line.text
            if line.kind in ("out", "err")
            else (f"\033[1m{line.text}\033[0m\n" if line.kind == "say" else f"{line.text}\n")
        )
    return text.rstrip("\n")


def test_the_engine_is_found_by_its_folder() -> None:
    assert app.engine_class(registry().engines["llamacpp"]) is LlamaCpp
    assert [build.model for build in BUILDS] == ["cybertiel", "cybertiel-q8", "flashnext", "flashnext-abl"]


# ---------------------------------------------------------------- model arguments


@pytest.mark.parametrize("mtp", ["on", "off"])
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_model_args_are_set_model_args(build: Build, mtp: str) -> None:
    m = machine({"LLAMA_ABL_MTP": mtp})
    [(status, oracle)] = oracle_calls(
        [f'set_model_args llamacpp {build.model}; printf "%s\\n" "${{MODEL_ARGS[@]}}"'], {"LLAMA_ABL_MTP": mtp}
    )

    assert status == 0
    assert engine(m).model_args(build) == oracle.split("\n")


# ---------------------------------------------------------------- missing


MISSING_CASES = {
    "installed": None,
    "nothing": [],
    "a shard short": ["one"],
    "no draft": ["shards"],
}


@pytest.mark.parametrize("image", [True, False], ids=["image", "no image"])
@pytest.mark.parametrize("mtp", ["on", "off"])
@pytest.mark.parametrize("case", list(MISSING_CASES))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_missing_is_missing_for(build: Build, case: str, mtp: str, image: bool, tmp_path: Path) -> None:
    m = home_machine(tmp_path, {"LLAMA_ABL_MTP": mtp})
    names = INSTALLED[build.folder]
    chosen = {"installed": names, "nothing": [], "a shard short": names[:1], "no draft": names[:-1]}[case]
    install_weights(m, tmp_path, build.folder, chosen)
    m.commands.answer(["docker", "image", "inspect", IMAGE], returncode=0 if image else 1)
    [(status, oracle)] = oracle_calls(
        [call("missing_for", build.model, "llamacpp")],
        oracle_env(tmp_path, {"LLAMA_ABL_MTP": mtp, "HAVE_IMAGE": str(int(image))}),
        prelude=PRELUDE,
    )

    assert status == 0
    assert engine(m).missing(build) == ([] if oracle == "" else oracle.split("\n"))


# ---------------------------------------------------------------- install


def test_install_pulls_the_image_every_time(tmp_path: Path) -> None:
    m = home_machine(tmp_path, {"LLAMA_IMAGE": "registry.example/llama:custom"})

    engine(m).install(BUILDS[0])

    assert [run.argv for run in m.commands.runs] == [["docker", "pull", "registry.example/llama:custom"]]
    assert engine(m).images() == {"registry.example/llama:custom": "pulled"}


# ---------------------------------------------------------------- the start, as a dry run prints it


@pytest.mark.parametrize(
    "env",
    [{}, {"CTX": "131072"}, {"LLAMA_ABL_MTP": "off"}, {"LLAMA_EXTRA": EXTRA}, {"TIEL_EXTRA": EXTRA},
     {"BIND": "127.0.0.1", "PORT": "8100"}, {"LLAMA_IMAGE": "registry.example/llama:custom"}],
    ids=["default", "ctx", "mtp-off", "llama-extra", "tiel-extra", "bind-port", "image"],
)  # fmt: skip
@pytest.mark.parametrize("installed", [True, False], ids=["installed", "empty"])
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_model_args_and_ctx_reach_dry_run_preview(
    build: Build, installed: bool, env: dict[str, str], tmp_path: Path
) -> None:
    # The whole dry run of a start (spark-llm.sh 1521-1562): the missing verdict, stop_all's lines, then llama_start
    # with no dry-run branch of its own: its say line and the `+ docker run ...` the model's arguments and the CTX
    # reach (G1, G4). x* is globbed in the run's folder: here an empty one, as the oracle's (oracle_shell).
    m = home_machine(tmp_path, env, dry_run=True)
    work = tmp_path / "work"
    work.mkdir()
    for name in ("x1.txt", "x2.txt"):
        (work / name).write_text("")
        m.files.add_file(work / name)
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"cwd": work}))
    if installed:
        install_weights(m, tmp_path, build.folder)
    image = env.get("LLAMA_IMAGE", IMAGE)
    m.commands.answer(["docker", "info"])  # need_docker (the oracle's is replaced: PRELUDE)
    m.commands.answer(["docker", "image", "inspect", image])
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"])
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])

    app.lifecycle(m.ctx).start(build.model, "llamacpp")
    [(status, oracle)] = oracle_calls(
        [f"cd {work} && DRY=1 && start_model {build.model} llamacpp"], oracle_env(tmp_path, env), prelude=PRELUDE
    )

    assert status == 0
    assert rendered(m.console.lines) == oracle
    assert ("--ctx-size 131072" in oracle) == ("CTX" in env)


# ---------------------------------------------------------------- liveness


def test_check_alive_reads_the_container_state_and_shows_its_logs_when_gone(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    inspect = ["docker", "inspect", "--type", "container", "-f", "{{.State.Running}}", "llm-cybertiel"]
    logs = ["docker", "logs", "--tail", "60", "llm-cybertiel"]
    m.commands.answer(inspect, "true\n")
    m.commands.answer(inspect, "false\n")
    m.commands.answer(logs, "loading\n", stderr="CUDA error")
    llama = engine(m)

    llama.check_alive(BUILDS[0], Launch("llm-cybertiel"))
    with pytest.raises(EngineExited) as raised:
        llama.check_alive(BUILDS[0], Launch("llm-cybertiel"))
    assert (raised.value.message, raised.value.cleanup) == ("container llm-cybertiel exited", None)  # not removed
    assert raised.value.show_tail is not None
    raised.value.show_tail()

    assert m.console.lines == [ConsoleLine("out", "loading\nCUDA error")]
    assert m.commands.queries[-1].stderr_to_stdout and m.commands.queries[-1].show_stdout


# ---------------------------------------------------------------- the run configuration


@pytest.mark.parametrize("env", [{}, {"LLAMA_ABL_MTP": "off", "TIEL_EXTRA": EXTRA}, {"LLAMA_EXTRA": "-c 1"}],
                         ids=["default", "mtp-off", "extra"])  # fmt: skip
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_active_json_is_write_actives(build: Build, env: dict[str, str], tmp_path: Path) -> None:
    m = home_machine(tmp_path, env)
    install_weights(m, tmp_path, build.folder)
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:feed\n")
    m.files.add_file(tmp_path / "spark-llm" / ".api_key", "sk-local-x\n", mode=0o600)
    llama = engine(m)
    prepared = Prepared(m.ctx.settings.ctx, llama.model_args(build))
    oracle_state = tmp_path / "oracle-state"

    from spark_llm.core.state import ActiveState

    ActiveState(m.ctx).write(build, prepared.context, lambda: llama.run_config(build, prepared, Launch("llm-x")))
    [(status, _)] = oracle_calls(
        [f'ACTIVE={oracle_state}/a; ACTIVE_META={oracle_state}/a.json; mkdir -p {oracle_state}; '
         f"write_active {build.model} llamacpp llm-x"],
        oracle_env(tmp_path, env),
        prelude=PRELUDE,
    )  # fmt: skip

    assert status == 0
    package = json.loads(m.files.read_text(tmp_path / "spark-llm" / ".active.json"))
    oracle = json.loads((oracle_state / "a.json").read_text())
    assert package == oracle | {"started": package["started"]}
    assert package["gguf"] == Path(INSTALLED[build.folder][0]).name


def ready(m: Machine, key: str) -> None:
    """The server answers the readiness probes with the key, and refuses every inference route without it."""
    url = "http://127.0.0.1:8000"
    m.http.answer("GET", f"{url}/v1/models", 200, '{"data": []}', key=key)
    m.http.answer("POST", f"{url}/v1/chat/completions", 200, "{}", key=key)
    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for sent in (None, serving.WRONG_KEY):
            m.http.answer("POST", f"{url}{route}", 401, key=sent)


def real_start_machine(tmp_path: Path) -> tuple[Machine, str, list[str]]:
    m = home_machine(tmp_path, {"BIND": "127.0.0.1", "PATH": "/usr/bin"})
    install_weights(m, tmp_path, "cybertiel-q4")
    base = tmp_path / "spark-llm"
    key = f"sk-local-{secrets.token_hex(16)}"
    m.files.add_file(base / ".api_key", f"{key}\n", mode=0o600)
    m.commands.answer(["docker", "info"])
    m.commands.answer(["docker", "image", "inspect", IMAGE])
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"])
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])
    m.commands.answer(
        ["docker", "inspect", "--type", "container", "-f", "{{.State.Running}}", "llm-cybertiel"], "true\n"
    )
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:feed\n")
    ready(m, key)
    run = [
        "docker", "run", "-d", "--name", "llm-cybertiel", "--label", "spark-llm=1", "--gpus", "all",
        "-p", "127.0.0.1:8000:8000", "--health-cmd", "curl -fs http://localhost:8000/health || exit 1",
        "--health-interval", "30s", "--health-start-period", "10m", "-v", f"{base}/models/cybertiel-q4:/models:ro",
        "-v", f"{base}/.api_key:/run/secrets/spark-llm-api-key:ro", IMAGE,
        "-m", "/models/Cyber-Tiel-Coder-35B-A3B-UD-Q4_K_XL.gguf", "--alias", "CyberTiel", "-ngl", "99", "--jinja",
        "-fa", "on", "--ctx-size", "262144", "-np", "1", "--spec-type", "draft-mtp", "--temp", "0.6", "--top-p",
        "0.95", "--top-k", "40", "--min-p", "0.05", "--host", "0.0.0.0", "--port", "8000",
        "--api-key-file", "/run/secrets/spark-llm-api-key",
    ]  # fmt: skip
    return m, key, run


def test_a_real_start_runs_the_container_waits_and_writes_the_active_state(tmp_path: Path) -> None:
    m, _, run = real_start_machine(tmp_path)

    app.lifecycle(m.ctx).start("cybertiel", "llamacpp")

    assert [call.argv for call in m.commands.runs] == [run]
    assert m.console.texts("say") == [
        "Starting CyberTiel 35B-A3B UD-Q4_K_XL (Cyber-Tiel-Coder-35B-A3B-UD-Q4_K_XL.gguf) on llama.cpp "
        "(MTP, 262144 ctx)",
        serving.WAITING,
        "Auth check passed: requests without a valid key are refused (/v1/chat/completions and other inference paths)",
        "Ready: http://127.0.0.1:8000/v1  (model: CyberTiel, engine: llamacpp)",
    ]
    assert m.files.read_text(tmp_path / "spark-llm" / ".active") == "cybertiel llamacpp 127.0.0.1\n"
    assert m.http.unused() == [] and m.commands.unused() == []


@pytest.mark.parametrize("dry_run", [False, True], ids=["start", "dry-start"])
def test_a_key_file_that_is_not_utf8_is_refused_before_anything_is_stopped_or_launched(
    dry_run: bool, tmp_path: Path
) -> None:
    # The server would read the mounted key file itself, and the start reads the key at its readiness check, once
    # the server is up: such a file is refused before stop_all instead, in one line naming the file, never its bytes,
    # and a dry run says the same (differences.toml, key-file-not-utf8). What serves is left as it is.
    m, _, _ = real_start_machine(tmp_path)
    object.__setattr__(m.ctx.settings, "dry_run", dry_run)
    base = tmp_path / "spark-llm"
    m.files.add_file(base / ".active", "qwen27b vllm 0.0.0.0\n")
    key_file = base / ".api_key"
    m.files.remove(key_file)
    m.files.add_file(key_file, b"sk-local-\xff\n", mode=0o600)
    lock = Lock()

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, app.engines(m.ctx), lock=lock).start("cybertiel", "llamacpp")

    assert str(raised.value) == f"the API key file {key_file} is not UTF-8 text"
    assert raised.value.__suppress_context__
    assert (m.commands.runs, m.console.lines, lock.taken) == ([], [], 0)  # nothing stopped, run or printed
    assert [call.argv for call in m.commands.queries] == [["docker", "info"], ["docker", "image", "inspect", IMAGE]]
    assert m.files.read_text(base / ".active") == "qwen27b vllm 0.0.0.0\n"


def test_a_start_through_the_cli_holds_the_lock_and_gives_its_children_the_holder(tmp_path: Path) -> None:
    # The lock records the command line (`<pid> spark-llm start ...`, Task 12) while the start runs, and every program
    # the run's own environment reaches gets SPARK_LLM_LOCK_HELD=<pid>, so a nested spark-llm does not wait for it.
    m, _, run = real_start_machine(tmp_path)
    lock = tmp_path / "spark-llm" / ".bench.lock"
    seen: list[str] = []
    m.commands.run_returns(run, 0, effect=lambda: seen.append(m.files.read_text(lock)))
    env = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(tmp_path / "spark-llm"), "BIND": "127.0.0.1", "PATH": "/usr/bin"}

    def ports(settings: Settings) -> cli.Ports:
        return cli.Ports(m.commands, m.files, m.http, m.clock, m.console, m.processes)

    assert cli.main(["start", "cybertiel", "--engine", "llamacpp"], env=env, ports=ports) == 0
    assert seen == [f"{os.getpid()} spark-llm start cybertiel --engine llamacpp\n"]
    assert m.files.read_text(lock) == ""  # emptied before it was let go
    [docker_run] = m.commands.runs
    assert docker_run.env is not None and docker_run.env.as_dict()[HELD_VARIABLE] == str(os.getpid())
    before_lock = [call for call in m.commands.queries if call.argv[:2] in (["docker", "info"], ["docker", "image"])]
    assert all(call.env is None for call in before_lock[:2])  # docker info, image inspect: before the lock


def test_a_start_with_no_wait_fails_at_once_when_the_lock_is_held(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    m, _, _ = real_start_machine(tmp_path)
    m.files.hold_lock(tmp_path / "spark-llm" / ".bench.lock", released_on_wait=False)
    env = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(tmp_path / "spark-llm"), "BIND": "127.0.0.1", "PATH": "/usr/bin"}

    def ports(settings: Settings) -> cli.Ports:
        return cli.Ports(m.commands, m.files, m.http, m.clock, m.console, m.processes)

    assert cli.main(["--no-wait", "start", "cybertiel", "--engine", "llamacpp"], env=env, ports=ports) == 1
    assert capsys.readouterr().err == "error: the benchmark lock is held by an unknown process\n"
    assert m.commands.runs == []  # refused before anything was stopped


# ---------------------------------------------------------------- the builds added since v1.0.0 (Task 32)

ADDED = [build for build in registry().builds() if build.engine == "llamacpp" and not is_oracle_build(build)]
# The GGUFs of each added build's repo at its pinned revision (the Hugging Face API's tree, 2026-12-21), the weights
# and nothing else: Unsloth's UD sets are two shards in a folder (the second the n-gram table), beside the separate MTP
# drafters, the image projectors and the Engram tables; OrcaRouter's builds are a file each.
REPO_GGUFS = {
    "unsloth/Qwen4-35B-A3B-GGUF": [
        *(f"{q}/Qwen4-35B-A3B-{q}-0000{i}-of-00002.gguf" for q in ("Q8_0", "UD-Q4_K_M", "UD-Q4_K_XL", "UD-Q8_K_XL")
          for i in (1, 2)),
        *(f"BF16/Qwen4-35B-A3B-BF16-0000{i}-of-00003.gguf" for i in (1, 2, 3)),
        "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", "mmproj-F16.gguf",
    ],
    "orcarouter/Qwen4-35B-A3B-abliterated-GGUF": [
        "Qwen4-35B-A3B-abliterated-Mix-31G.gguf", "Qwen4-35B-A3B-abliterated-Mix-33G.gguf",
    ],
}  # fmt: skip
SAMPLING = ["--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0"]  # the cards' thinking mode
MTP_2 = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]  # OrcaRouter's card's depth, for all four (R32-4)
# What each build added since installs and serves with, by (model, engine): its files in its folder, then the flags it
# adds. A build added later adds its entry here (review of Task 32, M4).
ADDED_SERVES = {
    ("qwen4", "llamacpp"): ([f"UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{i}-of-00002.gguf" for i in (1, 2)],
                            [*MTP_2, *SAMPLING]),
    ("qwen4-q8", "llamacpp"): ([f"UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-0000{i}-of-00002.gguf" for i in (1, 2)],
                               [*MTP_2, *SAMPLING]),
    ("qwen4-abl", "llamacpp"): (["Qwen4-35B-A3B-abliterated-Mix-33G.gguf"], [*MTP_2, *SAMPLING]),
    ("qwen4-abl-mix31g", "llamacpp"): (["Qwen4-35B-A3B-abliterated-Mix-31G.gguf"], [*MTP_2, *SAMPLING]),
}  # fmt: skip


def test_every_added_build_says_what_it_serves_with() -> None:
    assert sorted((build.model, build.engine) for build in ADDED) == sorted(ADDED_SERVES)


def test_the_added_builds_download_their_weights_and_nothing_else() -> None:
    # hf download matches --include with fnmatch, as here; each build its own folder (llama.cpp serves its first GGUF)
    assert len({build.folder for build in ADDED}) == len(ADDED)
    for build in ADDED:
        chosen = [name for name in REPO_GGUFS[build.repo] if any(fnmatch.fnmatch(name, p) for p in build.include)]
        assert sorted(chosen) == ADDED_SERVES[(build.model, build.engine)][0], build.model


@pytest.mark.parametrize("build", ADDED, ids=[build.model for build in ADDED])
def test_an_added_build_serves_its_first_shard_with_its_mtp_head(build: Build, tmp_path: Path) -> None:
    names, args = ADDED_SERVES[(build.model, build.engine)]
    m = home_machine(tmp_path, dry_run=True)
    install_weights(m, tmp_path, build.folder, names)
    m.commands.answer(["docker", "info"])
    m.commands.answer(["docker", "image", "inspect", IMAGE], repeat=True)
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"])
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])
    folder = tmp_path / "spark-llm" / "models" / build.folder

    assert engine(m).missing(build) == []
    assert engine(m).model_args(build) == args
    app.lifecycle(m.ctx).start(build.model, "llamacpp")

    said = rendered(m.console.lines)
    assert f"Starting {build.title} ({Path(names[0]).name}) on llama.cpp (MTP, 262144 ctx)" in said
    assert (
        f" -v {folder}:/models:ro -v {tmp_path}/spark-llm/.api_key:/run/secrets/spark-llm-api-key:ro {IMAGE}"
        f" -m /models/{names[0]} --alias {build.served} -ngl 99 --jinja -fa on --ctx-size 262144 -np 1"
        f" {' '.join(args)} --host 0.0.0.0 --port 8000"
    ) in said
    if len(names) > 1:  # a shard short is named, as for every split
        short = home_machine(tmp_path / "short")
        install_weights(short, tmp_path / "short", build.folder, names[:1])
        short.commands.answer(["docker", "image", "inspect", IMAGE])
        assert engine(short).missing(build) == [f"GGUF shard {Path(names[1]).name}"]


# ---------------------------------------------------------------- the image projector (LLAMA_VISION)

PROJECTOR = "mmproj-F16.gguf"
PROJECTOR_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
PROJECTOR_REVISION = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"  # its main on 2026-12-30
VISION = [registry().resolve(model, "llamacpp") for model in ("qwen4-abl", "qwen4-abl-mix31g")]
VISION_IDS = [build.model for build in VISION]
VISION_ARGS = ["--mmproj", "/models/mmproj-F16.gguf", "--image-min-tokens", "1024"]  # llama.cpp's Qwen-VL minimum


def vision_start(build: Build, tmp_path: Path, env: dict[str, str], names: list[str]) -> Machine:
    """A dry-run start of `build` with `env`, its folder holding `names`."""
    m = home_machine(tmp_path, env, dry_run=True)
    install_weights(m, tmp_path, build.folder, names)
    m.commands.answer(["docker", "info"])
    m.commands.answer(["docker", "image", "inspect", IMAGE], repeat=True)
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"])
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])
    app.lifecycle(m.ctx).start(build.model, "llamacpp")
    return m


def test_only_the_abliterated_qwen4_builds_have_a_projector() -> None:
    have = [build for build in registry().builds() if "mmproj" in build.options or "mmproj_repo" in build.options]
    assert [(build.model, build.engine) for build in have] == [(b.model, "llamacpp") for b in VISION]
    for build in VISION:
        assert (build.options["mmproj"], build.options["mmproj_repo"]) == (PROJECTOR, "QWEN4_MMPROJ_REPO")
        assert build.options["mmproj_args"] == ["--image-min-tokens", "1024"]
    setting = registry().setting("QWEN4_MMPROJ_REPO")
    assert (setting.default, setting.revision) == (PROJECTOR_REPO, PROJECTOR_REVISION)
    assert registry().setting("LLAMA_VISION").default == "off"


@pytest.mark.parametrize("build", VISION, ids=VISION_IDS)
def test_vision_is_off_by_default(build: Build, tmp_path: Path) -> None:
    gguf = ADDED_SERVES[(build.model, "llamacpp")][0]
    m = vision_start(build, tmp_path, {}, gguf)

    assert engine(m).missing(build) == []
    assert engine(m).model_args(build) == [*MTP_2, *SAMPLING]
    said = rendered(m.console.lines)
    assert "on llama.cpp (MTP, 262144 ctx)" in said
    assert "--mmproj" not in said


@pytest.mark.parametrize("build", VISION, ids=VISION_IDS)
def test_vision_on_serves_the_projector(build: Build, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A collation that ignores case, as the Spark's en_US.UTF-8 does: mmproj-F16.gguf then sorts before the GGUF, so
    # only first_gguf's exclusion of mmproj* keeps the model the file served (the tests' C collation sorts it first).
    monkeypatch.setattr(gguf_module, "collation_key", str.casefold)
    gguf = ADDED_SERVES[(build.model, "llamacpp")][0]
    m = vision_start(build, tmp_path, {"LLAMA_VISION": "on"}, [*gguf, PROJECTOR])

    assert engine(m).missing(build) == []
    assert engine(m).model_args(build) == [*MTP_2, *SAMPLING, *VISION_ARGS]
    said = rendered(m.console.lines)
    assert f"Starting {build.title} ({gguf[0]}) on llama.cpp (MTP, vision, 262144 ctx)" in said
    assert f" -m /models/{gguf[0]} --alias {build.served} " in said  # the model, never the projector beside it
    assert f"{' '.join([*SAMPLING, *VISION_ARGS])} --host 0.0.0.0 --port 8000" in said


def test_llama_extra_comes_after_the_projector_flags(tmp_path: Path) -> None:
    """llama.cpp keeps the last value of a flag, so LLAMA_EXTRA can change the build's image token minimum."""
    build = VISION[0]
    gguf = ADDED_SERVES[(build.model, "llamacpp")][0]
    m = vision_start(
        build, tmp_path, {"LLAMA_VISION": "on", "LLAMA_EXTRA": "--image-min-tokens 256"}, [*gguf, PROJECTOR]
    )

    said = rendered(m.console.lines)
    file_flag = "--api-key-file /run/secrets/spark-llm-api-key"
    assert f"{' '.join(VISION_ARGS)} --host 0.0.0.0 --port 8000 {file_flag} --image-min-tokens 256" in said


def test_vision_on_without_the_projector_names_it_missing(tmp_path: Path) -> None:
    build = VISION[0]
    m = home_machine(tmp_path, {"LLAMA_VISION": "on"})
    install_weights(m, tmp_path, build.folder, ADDED_SERVES[(build.model, "llamacpp")][0])
    m.commands.answer(["docker", "image", "inspect", IMAGE], repeat=True)
    folder = tmp_path / "spark-llm" / "models" / build.folder

    assert engine(m).missing(build) == [f"vision projector ({folder}/mmproj-F16.gguf)"]
    m.commands.answer(["docker", "info"])
    with pytest.raises(SparkLlmError, match="vision projector"):
        app.lifecycle(m.ctx).start(build.model, "llamacpp")
    assert m.commands.runs == []  # refused before anything was stopped


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_vision_on_leaves_a_build_without_a_projector_unchanged(build: Build, tmp_path: Path) -> None:
    plain, vision = home_machine(tmp_path / "plain"), home_machine(tmp_path / "vision", {"LLAMA_VISION": "on"})
    for m, root in ((plain, tmp_path / "plain"), (vision, tmp_path / "vision")):
        install_weights(m, root, build.folder)
        m.commands.answer(["docker", "image", "inspect", IMAGE], repeat=True)
    vision.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:feed\n")

    assert engine(vision).model_args(build) == engine(plain).model_args(build)
    assert engine(vision).missing(build) == []
    assert engine(vision).extra_downloads(build) == []
    assert "llama_vision" not in engine(vision).run_config(build, Prepared(context="262144"), Launch())


@pytest.mark.parametrize("value", ["ON", "yes"])
def test_llama_vision_takes_only_on_or_off(value: str, tmp_path: Path) -> None:
    build = VISION[0]
    m = home_machine(tmp_path, {"LLAMA_VISION": value})
    install_weights(m, tmp_path, build.folder, [*ADDED_SERVES[(build.model, "llamacpp")][0], PROJECTOR])
    m.commands.answer(["docker", "info"])
    m.commands.answer(["docker", "image", "inspect", IMAGE], repeat=True)

    with pytest.raises(SparkLlmError) as raised:
        app.lifecycle(m.ctx).start(build.model, "llamacpp")
    assert str(raised.value) == f"LLAMA_VISION must be on or off, not '{value}'"
    assert m.commands.runs == []


def test_an_empty_llama_vision_is_the_default(tmp_path: Path) -> None:
    build = VISION[0]
    m = vision_start(build, tmp_path, {"LLAMA_VISION": ""}, ADDED_SERVES[(build.model, "llamacpp")][0])
    assert "(MTP, 262144 ctx)" in rendered(m.console.lines)


@pytest.mark.parametrize("env", [{}, {"LLAMA_VISION": "on"}], ids=["vision-off", "vision-on"])
def test_install_downloads_the_projector_from_its_pin(env: dict[str, str], tmp_path: Path) -> None:
    build = VISION[0]
    m = home_machine(tmp_path, {"PATH": "/usr/bin", **env}, dry_run=True)
    m.files.add_file(Path("/usr/bin/python3"), mode=0o755)  # the python3 the Hugging Face CLI's venv is made by
    base = tmp_path / "spark-llm"
    m.files.add_dir(base)
    m.commands.answer(["docker", "info"])
    m.commands.answer(["df", "-BG", "--output=avail", str(base)], "Avail\n 900G\n")

    app.lifecycle(m.ctx).install(build.model, "llamacpp")

    hf, folder = base / "venv" / "bin" / "hf", base / "models" / build.folder
    lines = rendered(m.console.lines).split("\n")  # a dry run prints each command it would run, `+ ` first
    weights = lines.index(f"+ {hf} download {build.repo} --include {build.include[0]} --revision {build.revision} "
                          f"--local-dir {folder}")  # fmt: skip
    said = lines.index(f"\033[1mDownloading the vision projector ({PROJECTOR_REPO})\033[0m")
    projector = lines.index(f"+ {hf} download {PROJECTOR_REPO} {PROJECTOR} --revision {PROJECTOR_REVISION} "
                            f"--local-dir {folder}")  # fmt: skip
    assert weights < said == projector - 1
    assert sum(line.startswith(f"+ {hf} download") for line in lines) == 2


def test_another_projector_repo_is_downloaded_as_given() -> None:
    build = VISION[0]
    m = machine({"QWEN4_MMPROJ_REPO": "example/Projector"})

    [extra] = engine(m).extra_downloads(build)

    assert (extra.label, extra.repo, extra.revision, extra.files) == (
        "vision projector",
        "example/Projector",
        None,
        (PROJECTOR,),
    )
    assert extra.local_dir == m.ctx.paths.models / build.folder


@pytest.mark.parametrize("dropped", ["mmproj", "mmproj_repo"])
def test_half_a_projector_is_refused(dropped: str) -> None:
    build = VISION[0]
    half = build.model_copy(update={"options": {k: v for k, v in build.options.items() if k != dropped}})
    kept = "mmproj_repo" if dropped == "mmproj" else "mmproj"
    message = (
        f"the llamacpp build of qwen4-abl has the option {kept} but not {dropped}: an image projector needs its "
        "file (mmproj) and the setting that names its repo (mmproj_repo)"
    )
    for env in ({}, {"LLAMA_VISION": "on"}):
        llama = engine(machine(env))
        for read in (llama.model_args, llama.missing, llama.extra_downloads, llama.need_gb, llama.context):
            with pytest.raises(SparkLlmError) as raised:
                read(half)
            assert str(raised.value) == message


PROJECTOR_LINES = {"mmproj": 'mmproj = "mmproj-F16.gguf"\n', "mmproj_repo": 'mmproj_repo = "QWEN4_MMPROJ_REPO"\n'}


@pytest.mark.parametrize("action", ["install", "start", "dry-install", "dry-start"])
@pytest.mark.parametrize("dropped", ["mmproj", "mmproj_repo"])
def test_half_a_projector_is_refused_before_anything_happens(dropped: str, action: str, tmp_path: Path) -> None:
    """A model file that declares half a projector loads (nothing in the schema ties the two options), and an install
    or a start of the build refuses it at its first step: nothing is asked, run, said or locked."""
    build = VISION[0]
    m = home_machine(tmp_path, {"LLAMA_VISION": "on"}, dry_run=action.startswith("dry"))
    install_weights(m, tmp_path, build.folder, [*ADDED_SERVES[(build.model, "llamacpp")][0], PROJECTOR])
    root = declarations(tmp_path)
    marker = f'folder = "{build.folder}"\n'
    path = next(path for path in sorted((root / "models").glob("*.toml")) if marker in path.read_text())
    text = path.read_text()
    at = text.index(PROJECTOR_LINES[dropped], text.index(marker))  # the next one is in the build's own options
    path.write_text(text[:at] + text[at + len(PROJECTOR_LINES[dropped]) :])
    object.__setattr__(m.ctx, "registry", Registry.load(root))
    lock = Lock()
    flow = Lifecycle(m.ctx, app.engines(m.ctx), lock=lock)

    with pytest.raises(SparkLlmError) as raised:
        getattr(flow, action.removeprefix("dry-"))(build.model, "llamacpp")

    kept = "mmproj_repo" if dropped == "mmproj" else "mmproj"
    assert str(raised.value).startswith(f"the llamacpp build of qwen4-abl has the option {kept} but not {dropped}:")
    assert (m.commands.calls, m.console.lines, m.processes.launches, lock.taken) == ([], [], [], 0)


def test_llama_vision_is_checked_on_llama_cpp_starts_only() -> None:
    llama = engine(machine({"LLAMA_VISION": "yes"}))
    for other in (build for build in registry().builds() if build.engine != "llamacpp"):
        llama.check_settings(other)  # another engine's start: not this engine's setting to refuse
    with pytest.raises(SparkLlmError, match=r"^LLAMA_VISION must be on or off, not 'yes'$"):
        llama.check_settings(BUILDS[0])  # a llama.cpp build without a projector still refuses it


@pytest.mark.parametrize(
    ("env", "value"), [({}, "off"), ({"LLAMA_VISION": "off"}, "off"), ({"LLAMA_VISION": "on"}, "on")]
)
def test_the_active_state_records_llama_vision(env: dict[str, str], value: str, tmp_path: Path) -> None:
    build = VISION[0]
    m = home_machine(tmp_path, env)
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:feed\n")

    config = engine(m).run_config(build, Prepared(context="262144"), Launch(container="llm-qwen4-abl"))

    assert config["llama_vision"] == value
