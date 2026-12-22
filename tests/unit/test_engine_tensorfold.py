"""The TensorFold engine (spark-llm.sh tensorfold: TF_* 129-137, check_options 1366, needs_drafter 282-283,
missing_for 1328-1331, tf_bin and tf_install 849-869, tf_model_path, tf_env and tf_prompt_cache 871-892, tf_start
894-905, native_stop 1476, wait_ready 1431, write_active 1589-1591, status 1635; engine map 1.3), driven with the
builds the real model files declare and checked against the oracle's own functions on the same tree."""

import json
import secrets
from collections.abc import Callable
from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core import serving
from spark_llm.core.engine import ExtraDownload, Launch, Prepared
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.core.state import ActiveState
from spark_llm.engines.tensorfold.engine import TensorFold
from spark_llm.errors import EngineExited, SparkLlmError
from spark_llm.schema import Build
from tests.fakes import ConsoleLine, StopCall
from tests.unit import unpinned
from tests.unit.half_drafter import Lock, half_a_drafter
from tests.unit.machine import Machine, machine, registry
from tests.unit.oracle_shell import call, oracle_calls

BUILDS = [build for build in registry().builds() if build.engine == "tensorfold"]
IDS = [build.model for build in BUILDS]
DRAFTED = [build for build in BUILDS if "drafter" in build.options]
EXTRA = "--a 'b c'  x*  \"*\""
# TF_VERSION's default and TF_SHA256_1_3_6 (spark-llm.sh 132-133), at the package's pins (Task 31; oracle_shell)
VERSION = registry().setting("TF_VERSION").default
PIN = registry().engines["tensorfold"].pins["tarball_sha256"]
OTHER_SHA = "ab" * 32
DRAFTER = "qwen27b-dflash2"
CHUNK = "TF_FLASHNEXT_CHUNK_SOLO=8192"

# The oracle's calls that expand arrays which may be empty ("${env[@]}", "${drafter[@]}", download's "${pats[@]}")
# start with `set +u`: the Mac's bash 3.2 refuses that under set -u, where bash 4.4 and later (the Spark's 5.2) expand
# them to nothing.
# The oracle's programs, replaced: native_launch records the launch; docker is a function that finds nothing (so
# stop_all never asks the machine's Docker); need passes; df has 900 GB free; curl writes an empty file at its -o
# path; sha256sum reads its input and exits SHA_STATUS (0: the tarball matches); tar unpacks nothing; date is the
# world's instant.
PRELUDE = r"""
native_launch(){ printf 'launch %s %s:' "$1" "$2"; shift 2; printf ' <%s>' "$@"; printf '\n'; }
docker(){ return 1; }
need(){ :; }
df(){ printf 'Avail\n 900G\n'; }
curl(){ : > "$3"; }
sha256sum(){ cat > /dev/null; return "${SHA_STATUS:-0}"; }
tar(){ return 0; }
sleep(){ :; }
ss(){ :; }
date(){ echo 2026-12-04T10:00:00+0000; }
"""


def base(tmp_path: Path) -> Path:
    return tmp_path / "spark-llm"


def home_machine(
    tmp_path: Path, env: dict[str, str] | None = None, *, dry_run: bool = False, which: dict[str, str] | None = None
) -> Machine:
    """A machine whose state folder is `tmp_path`/spark-llm, the oracle's BASE here (its logs/ folder made on disk
    and in the fakes), with python3 on its PATH."""
    (base(tmp_path) / "logs").mkdir(parents=True, exist_ok=True)
    m = machine({"SPARK_LLM_HOME": str(base(tmp_path)), "PATH": "/usr/bin", **(env or {})}, dry_run=dry_run,
                which=which)  # fmt: skip
    m.files.add_file(Path("/usr/bin/python3"), mode=0o755)
    m.files.add_dir(base(tmp_path) / "logs")
    return m


def oracle_env(tmp_path: Path, env: dict[str, str] | None = None) -> dict[str, str]:
    return {"SPARK_LLM_HOME": str(base(tmp_path)), **(env or {})}


def model_path(tmp_path: Path, build: Build) -> Path:
    """tf_model_path: the build's folder, or its subfolder when its include is `<part>/...` (qwen27b-abl's 4-bit)."""
    folder = base(tmp_path) / "models" / build.folder
    return folder / build.include[0].split("/", 1)[0] if build.include and "/" in build.include[0] else folder


def binary(tmp_path: Path, version: str = VERSION) -> Path:
    return base(tmp_path) / "tensorfold" / f"tensorfold-{version}-linux-aarch64" / "bin" / "tensorfold-native"


def put(m: Machine, path: Path, data: bytes = b"{}", mode: int = 0o644) -> None:
    """A file on disk (for the oracle) and in the fakes (for the package), at the same path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(mode)
    m.files.add_file(path, data, mode=mode)


def install(
    m: Machine,
    tmp_path: Path,
    build: Build,
    *,
    weights: bool = True,
    engine: bool = True,
    drafter: bool = True,
    version: str = VERSION,
) -> None:
    """The build's weights (config.json at its model path), the release's binary and the DFlash2 drafter."""
    if weights:
        put(m, model_path(tmp_path, build) / "config.json")
    if engine:
        put(m, binary(tmp_path, version), b"elf", 0o755)
    if drafter:
        put(m, base(tmp_path) / "models" / DRAFTER / "config.json")


def engine(m: Machine) -> TensorFold:
    found = app.engine_class(registry().engines["tensorfold"])(m.ctx, registry().engines["tensorfold"])
    assert isinstance(found, TensorFold)
    return found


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


def outcome(m: Machine, action: Callable[[], object]) -> tuple[int, str]:
    """`action()`'s status and the console it leaves, with its error as the oracle prints it (`error: ...`)."""
    try:
        action()
    except SparkLlmError as error:
        return 1, "\n".join(part for part in (rendered(m.console.lines), f"error: {error}") if part)
    return 0, rendered(m.console.lines)


def test_the_engine_is_found_by_its_folder() -> None:
    assert app.engine_class(registry().engines["tensorfold"]) is TensorFold
    assert IDS == ["qwen27b-abl", "qwen27b", "flashnext-abl"]
    assert [build.model for build in DRAFTED] == ["qwen27b-abl", "qwen27b"]


# ---------------------------------------------------------------- the model path, the drafter, missing


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_the_model_path_is_tf_model_path(build: Build, tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    [(status, oracle)] = oracle_calls([call("tf_model_path", build.model)], oracle_env(tmp_path))

    assert status == 0
    assert engine(m).model_path(build) == Path(oracle) == model_path(tmp_path, build)


@pytest.mark.parametrize("repo", [None, "example/Qwen3.8-27B-Drafter"], ids=["default-repo", "repo"])
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_extra_downloads_are_needs_drafter(build: Build, repo: str | None, tmp_path: Path) -> None:
    # install_model 288-291: `needs_drafter M tensorfold` (the 27B family) downloads the DFlash2 drafter
    env = {} if repo is None else {"DRAFTER_27B_REPO": repo}
    m = home_machine(tmp_path, env)
    [(_, needs), (_, folder), (_, named)] = oracle_calls(
        [
            f"needs_drafter {build.model} tensorfold && echo yes || echo no",
            "drafter_27b",
            'printf %s "$DRAFTER_27B_REPO"',
        ],
        oracle_env(tmp_path, env),
    )

    # the default repo at its pin (Task 24; the oracle downloads its head), another repo as given
    revision = registry().setting("DRAFTER_27B_REPO").revision if repo is None else None
    expected = [ExtraDownload("DFlash2 drafter", named, revision, Path(folder))] if needs == "yes" else []
    assert engine(m).extra_downloads(build) == expected
    assert (needs == "yes") == (build in DRAFTED)


MISSING = ["installed", "no weights", "no engine", "no drafter", "other version", "nothing"]


@pytest.mark.parametrize("case", MISSING)
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_missing_is_missing_for(build: Build, case: str, tmp_path: Path) -> None:
    env = {"TF_VERSION": "1.3.7"} if case == "other version" else {}
    m = home_machine(tmp_path, env)
    install(m, tmp_path, build, weights=case not in ("no weights", "nothing"),
            engine=case not in ("no engine", "nothing"), drafter=case not in ("no drafter", "nothing"))  # fmt: skip
    [(status, oracle)] = oracle_calls([call("missing_for", build.model, "tensorfold")], oracle_env(tmp_path, env))

    assert status == 0
    assert engine(m).missing(build) == ([] if oracle == "" else oracle.split("\n"))
    assert (oracle == "") == (case == "installed" or (case == "no drafter" and build not in DRAFTED))


# ---------------------------------------------------------------- install


INSTALL_ENVS = {
    "default": {},
    "version-empty": {"TF_VERSION": ""},
    "other-version": {"TF_VERSION": "1.3.7"},
    "other-version-sha": {"TF_VERSION": "1.3.7", "TF_SHA256": OTHER_SHA},
    "other-version-upper-sha": {"TF_VERSION": "1.3.7", "TF_SHA256": OTHER_SHA.upper()},
    "sha-given": {"TF_SHA256": OTHER_SHA},
    "sha-short": {"TF_SHA256": "ab12"},
}


@pytest.mark.parametrize("installed", [None, VERSION, "1.3.7"], ids=["fresh", "installed", "installed-1.3.7"])
@pytest.mark.parametrize("env", list(INSTALL_ENVS))
def test_other_version_needs_sha(env: str, installed: str | None, tmp_path: Path) -> None:
    # tf_install (849-869): nothing when the release is there; else curl and sha256sum must be, and the SHA-256 in
    # effect (TF_SHA256, or the pinned one for the default TF_VERSION only) must be 64 hex digits before anything is
    # said or fetched; another version without its own TF_SHA256 is refused.
    settings = INSTALL_ENVS[env]
    m = home_machine(tmp_path, settings, dry_run=True, which={"curl": "/usr/bin/curl", "sha256sum": "/usr/bin/sha"})
    if installed is not None:
        put(m, binary(tmp_path, installed), b"elf", 0o755)
    tensorfold = engine(m)
    [oracle] = oracle_calls(["DRY=1; tf_install"], oracle_env(tmp_path, settings), prelude=PRELUDE)

    assert outcome(m, lambda: tensorfold.install(BUILDS[0])) == oracle
    version = settings.get("TF_VERSION") or VERSION
    refused = installed != version and env in ("other-version", "other-version-upper-sha", "sha-short")
    assert (oracle[0] == 1) == refused
    if env == "other-version" and installed is None:
        assert oracle[1].endswith(
            "error: no pinned SHA-256 for TensorFold 1.3.7: set TF_SHA256 to the tarball's sha256sum"
        )


def test_the_dry_run_install_fetches_the_pinned_release(tmp_path: Path) -> None:
    m = home_machine(tmp_path, dry_run=True, which={"curl": "/usr/bin/curl", "sha256sum": "/usr/bin/sha256sum"})
    folder = base(tmp_path) / "tensorfold"
    tarball = folder / f"tensorfold-{VERSION}-linux-aarch64.tar.gz"

    engine(m).install(BUILDS[0])

    assert m.console.texts("say") == [f"Installing TensorFold {VERSION} (native, CUDA kernels embedded)"]
    assert m.console.texts("info") == [
        f"+ mkdir -p {folder}",
        f"+ curl -fsSL -o {tarball} https://github.com/ashhart/TensorFold/releases/download/v{VERSION}/{tarball.name}",
        f"+ check sha256 of {tarball} is {PIN}",
        f"+ tar -xzf {tarball} -C {folder}",
    ]


def test_install_needs_curl_and_sha256sum(tmp_path: Path) -> None:
    m = home_machine(tmp_path, {"TF_VERSION": "1.3.7"}, which={"curl": "/usr/bin/curl"})

    with pytest.raises(SparkLlmError, match=r"^missing: sha256sum$"):  # before the SHA-256 is looked at
        engine(m).install(BUILDS[0])


@pytest.mark.parametrize("matches", [True, False], ids=["match", "mismatch"])
def test_a_real_install_checks_the_tarball_against_the_sha_in_effect(matches: bool, tmp_path: Path) -> None:
    settings = {"TF_VERSION": "1.3.7", "TF_SHA256": OTHER_SHA}
    m = home_machine(tmp_path, settings, which={"curl": "/usr/bin/curl", "sha256sum": "/usr/bin/sha256sum"})
    folder = base(tmp_path) / "tensorfold"
    name = "tensorfold-1.3.7-linux-aarch64.tar.gz"
    url = f"https://github.com/ashhart/TensorFold/releases/download/v1.3.7/{name}"
    m.commands.run_returns(["curl", "-fsSL", "-o", f"{folder}/{name}", url], 0,
                           effect=lambda: m.files.add_file(folder / name, b"tarball"))  # fmt: skip
    m.commands.run_returns(["sha256sum", "-c", "--quiet", "-"], 0 if matches else 1, cwd=folder,
                           input=f"{OTHER_SHA}  {name}\n")  # fmt: skip
    unpacked = binary(tmp_path, "1.3.7")
    m.commands.run_returns(["tar", "-xzf", f"{folder}/{name}", "-C", str(folder)], 0,
                           effect=lambda: m.files.add_file(unpacked, b"elf", mode=0o755))  # fmt: skip
    unpack = f'tar(){{ mkdir -p "{unpacked.parent}"; : > "{unpacked}"; chmod +x "{unpacked}"; }}\n'
    [oracle] = oracle_calls(["tf_install"], oracle_env(tmp_path, settings | {"SHA_STATUS": str(int(not matches))}),
                            prelude=PRELUDE + unpack)  # fmt: skip

    assert outcome(m, lambda: engine(m).install(BUILDS[0])) == oracle
    assert m.files.exists(folder / name) == matches == (folder / name).exists()
    assert [run.argv[0] for run in m.commands.runs] == ["curl", "sha256sum", *(["tar"] if matches else [])]


@pytest.mark.parametrize(
    "env",
    [{}, {"DRAFTER_27B_REPO": "example/Qwen3.8-27B-Drafter"}, {"TF_VERSION": "1.3.7"}, {"HF_TOKEN": "canary"}],
    ids=["default", "drafter-repo", "other-version", "hf-token"],
)
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_a_dry_run_install_is_install_models(build: Build, env: dict[str, str], tmp_path: Path) -> None:
    # install_model (285-305): the preflight (no Docker: a native engine), the Hugging Face CLI, the build's
    # download, the drafter's for the 27B family, then tf_install, through the Lifecycle
    m = home_machine(tmp_path, env, dry_run=True, which={"curl": "/usr/bin/curl", "sha256sum": "/usr/bin/sha256sum"})
    m.commands.answer(["df", "-BG", "--output=avail", str(base(tmp_path))], "Avail\n 900G\n")
    [oracle] = oracle_calls([f"set +u; DRY=1; install_model {build.model} tensorfold"], oracle_env(tmp_path, env),
                            prelude=PRELUDE)  # fmt: skip

    done = outcome(m, lambda: app.lifecycle(m.ctx).install(build.model, "tensorfold"))
    assert unpinned.outcome(done) == oracle  # Task 24's revisions and versions aside
    assert ("Downloading the DFlash2 drafter" in oracle[1]) == (build in DRAFTED)


# ---------------------------------------------------------------- the start


START_ENVS = {
    "default": {},
    "ctx": {"CTX": "131072"},
    "ctx-invalid": {"CTX": "abc"},  # TensorFold has no CTX check: it is passed on as given
    "prompt-cache-16": {"TF_PROMPT_CACHE_GIB": "16"},
    "prompt-cache-0": {"TF_PROMPT_CACHE_GIB": "0"},
    "bind-port": {"BIND": "127.0.0.1", "PORT": "8100"},
    "extra": {"TF_EXTRA": EXTRA},
    "other-version": {"TF_VERSION": "1.3.7"},
}


@pytest.mark.parametrize("env", list(START_ENVS))
@pytest.mark.parametrize("installed", [True, False], ids=["installed", "empty"])
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_dry_run_start_is_the_oracles(build: Build, installed: bool, env: str, tmp_path: Path) -> None:
    settings = START_ENVS[env]
    m = home_machine(tmp_path, settings, dry_run=True)
    if installed:
        install(m, tmp_path, build)

    app.lifecycle(m.ctx).start(build.model, "tensorfold")
    [(status, oracle)] = oracle_calls([f"set +u; DRY=1; start_model {build.model} tensorfold"],
                                      oracle_env(tmp_path, settings), prelude=PRELUDE)  # fmt: skip

    assert status == 0
    assert rendered(m.console.lines) == oracle
    assert m.processes.launches == [] and m.commands.runs == []


def work_folder(m: Machine, tmp_path: Path) -> Path:
    """A working folder holding x1.txt and x2.txt (so TF_EXTRA's `x*` matches them), the run's own."""
    work = tmp_path / "work"
    work.mkdir()
    for name in ("x1.txt", "x2.txt"):
        (work / name).write_text("")
        m.files.add_file(work / name)
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"cwd": work}))
    return work


def launched(m: Machine) -> list[str]:
    return [f"launch {x.pid_file} {x.log}:" + "".join(f" <{a}>" for a in x.argv) for x in m.processes.launches]


@pytest.mark.parametrize("env", list(START_ENVS))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_launch_is_tf_start(build: Build, env: str, tmp_path: Path) -> None:
    settings = START_ENVS[env]
    m = home_machine(tmp_path, settings)
    install(m, tmp_path, build)
    work = work_folder(m, tmp_path)
    context = settings.get("CTX", "262144")

    launch = engine(m).launch(build, Prepared(context))
    [(status, oracle)] = oracle_calls([f"set +u; cd {work} && tf_start {build.model}"], oracle_env(tmp_path, settings),
                                      prelude=PRELUDE)  # fmt: skip

    assert (status, launch) == (0, Launch())
    lines = oracle.split("\n")
    assert [f"\033[1m{text}\033[0m" for text in m.console.texts("say")] == lines[:-1]
    assert launched(m) == lines[-1:]
    assert m.processes.launches[0].cwd is None  # the caller's folder, as native_launch's subshell inherits it
    assert m.clock.sleeps == []


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_engine_variables_through_env_command(build: Build, tmp_path: Path) -> None:
    # The engine's own variables go through `env` (tf_env, 886; launch 902): native_launch's environment is the
    # scrub_env allow-list, which keeps TENSORFOLD_* but no TF_*, so the build's TF_FLASHNEXT_CHUNK_SOLO is an `env`
    # word of the argv, and the `env` word is there even when the build has none. A TF_* variable of the caller's
    # never reaches the server; a credential never does either.
    caller = {"TF_FLASHNEXT_CHUNK_SOLO": "1", "TENSORFOLD_LOG": "debug", "HF_TOKEN": "canary", "TF_EXTRA": ""}
    m = home_machine(tmp_path, caller)
    install(m, tmp_path, build)
    tensorfold = engine(m)

    tensorfold.launch(build, Prepared("262144"))

    [started] = m.processes.launches
    words = [CHUNK] if build.model == "flashnext-abl" else []
    assert started.argv[: 2 + len(words)] == ["env", *words, str(binary(tmp_path))]
    assert started.env.names() == ["HOME", "PATH", "TENSORFOLD_LOG"]
    assert tensorfold.run_config(build, Prepared("262144"), Launch())["engine_env"] == " ".join(words)
    dry = home_machine(tmp_path / "dry", dry_run=True)
    engine(dry).preview(build, Prepared("262144"))
    shown = f"8 GiB, {CHUNK}" if words else "TensorFold's default"
    assert dry.console.texts("say")[0].endswith(f", 262144 ctx, prompt cache {shown})")


def test_a_tf_extra_word_bash_cannot_be_matched_on_is_refused_before_anything_is_stopped(tmp_path: Path) -> None:
    # TF_EXTRA is passed on as unquoted words (904); a word fnmatch cannot read as bash does is refused before
    # stop_all, in a dry run too (differences.toml, extra-word-class-or-backslash)
    m = home_machine(tmp_path, {"TF_EXTRA": "--x [[:digit:]]*"}, dry_run=True)
    install(m, tmp_path, BUILDS[2])

    with pytest.raises(SparkLlmError, match=r"^cannot expand the word '\[\[:digit:\]\]\*' as bash would"):
        app.lifecycle(m.ctx).start("flashnext-abl", "tensorfold")
    assert m.console.lines == []


@pytest.mark.parametrize("dry_run", [False, True], ids=["start", "dry-start"])
def test_a_key_file_that_is_not_utf8_is_refused_before_anything_is_stopped_or_launched(
    dry_run: bool, tmp_path: Path
) -> None:
    # TensorFold reads the key file itself (--api-key-file) and the start reads it at the readiness check, once the
    # server runs: such a file is refused before stop_all instead, in one line, in a dry run too
    m = home_machine(tmp_path, dry_run=dry_run)
    install(m, tmp_path, BUILDS[2])
    key_file = base(tmp_path) / ".api_key"
    m.files.add_file(key_file, b"sk-local-\xff\n", mode=0o600)
    lock = Lock()

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, app.engines(m.ctx), lock=lock).start(BUILDS[2].model, "tensorfold")

    assert str(raised.value) == f"the API key file {key_file} is not UTF-8 text"
    assert (m.processes.stops, m.processes.launches, lock.taken) == ([], [], 0)  # no engine stopped or launched
    assert (m.commands.runs, m.console.lines) == ([], [])


# ---------------------------------------------------------------- liveness, stop and status


def started(tmp_path: Path, build: Build = BUILDS[2]) -> tuple[Machine, TensorFold]:
    m = home_machine(tmp_path)
    install(m, tmp_path, build)
    tensorfold = engine(m)
    tensorfold.launch(build, Prepared("262144"))
    return m, tensorfold


def test_check_alive_shows_the_tail_and_stops_nothing(tmp_path: Path) -> None:
    # wait_ready 1431: `native_alive $TF_PID $TF_MARK || { tail -40 <log>; die "TensorFold exited"; }`
    m, tensorfold = started(tmp_path)
    tensorfold.check_alive(BUILDS[2], Launch())  # running: nothing
    log = base(tmp_path) / "logs" / "tensorfold-flashnext-abl.log"
    m.processes.exit(base(tmp_path) / ".tensorfold.pid")
    m.commands.answer(["tail", "-40", str(log)], "the end")

    with pytest.raises(EngineExited) as raised:
        tensorfold.check_alive(BUILDS[2], Launch())

    assert (raised.value.message, raised.value.cleanup) == ("TensorFold exited", None)
    assert raised.value.show_tail is not None
    raised.value.show_tail()
    assert m.console.lines[-1] == ConsoleLine("out", "the end") and m.processes.stops == []


def test_stop_is_native_stop_and_status_is_native_status(tmp_path: Path) -> None:
    m, tensorfold = started(tmp_path)
    pid_file, marker = base(tmp_path) / ".tensorfold.pid", f"{base(tmp_path)}/tensorfold/"
    pid = m.processes.pid_of(pid_file, marker)

    assert pid is not None
    assert tensorfold.status_lines() == [f"TensorFold: running (pid {pid})"]
    tensorfold.stop()

    assert m.processes.stops == [StopCall(pid_file, "TensorFold", marker)]
    assert tensorfold.status_lines() == ["TensorFold: not running"]
    assert tensorfold.owned_dirs() == [base(tmp_path) / "tensorfold"]
    assert (tensorfold.images(), tensorfold.weight_dirs(), tensorfold.container_name(BUILDS[2])) == (
        {}, [], "llm-flashnext-abl")  # fmt: skip


# ---------------------------------------------------------------- the run configuration


RUN_ENVS = {
    "default": {},
    "settings": {"TF_EXTRA": EXTRA, "TF_PROMPT_CACHE_GIB": "16", "DRAFTER_27B_REPO": "example/Qwen3.8-27B-Drafter"},
    "prompt-cache-0": {"TF_PROMPT_CACHE_GIB": "0"},
    "other-version": {"TF_VERSION": "1.3.7"},
    "other-version-sha": {"TF_VERSION": "1.3.7", "TF_SHA256": OTHER_SHA},
}


@pytest.mark.parametrize("env", list(RUN_ENVS))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_active_json_is_write_actives(build: Build, env: str, tmp_path: Path) -> None:
    settings = RUN_ENVS[env]
    m = home_machine(tmp_path, settings)
    oracle_state = tmp_path / "oracle-state"
    tensorfold = engine(m)

    ActiveState(m.ctx).write(build, "262144", lambda: tensorfold.run_config(build, Prepared("262144"), Launch()))
    [(status, _)] = oracle_calls(
        [f"ACTIVE={oracle_state}/a; ACTIVE_META={oracle_state}/a.json; mkdir -p {oracle_state}; "
         f"write_active {build.model} tensorfold x"],
        oracle_env(tmp_path, settings),
        prelude=PRELUDE,
    )  # fmt: skip

    assert status == 0
    package = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    oracle = json.loads((oracle_state / "a.json").read_text())
    assert package == oracle | {"started": package["started"]}
    assert ("drafter" in package) == (build in DRAFTED)


# ---------------------------------------------------------------- a whole start, with the builds of the model file


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_the_build_from_the_model_file_drives_a_real_start(build: Build, tmp_path: Path) -> None:
    # The whole real start through the Lifecycle, on the declared build: the launch, readiness with the key, the key
    # check, then .active and .active.json.
    m = home_machine(tmp_path, {"BIND": "127.0.0.1"})
    install(m, tmp_path, build)
    key = f"sk-local-{secrets.token_hex(16)}"
    m.files.add_file(base(tmp_path) / ".api_key", f"{key}\n", mode=0o600)
    url = "http://127.0.0.1:8000"
    m.http.answer("GET", f"{url}/v1/models", 200, '{"data": []}', key=key)
    m.http.answer("POST", f"{url}/v1/chat/completions", 200, "{}", key=key)
    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for sent in (None, serving.WRONG_KEY):
            m.http.answer("POST", f"{url}{route}", 401, key=sent)

    app.lifecycle(m.ctx).start(build.model, "tensorfold")

    [started] = m.processes.launches
    argv = started.argv
    leaked = any(key in word for word in argv)  # a bool first: an assertion never shows the key
    assert argv[argv.index("--api-key-file") + 1] == str(base(tmp_path) / ".api_key") and not leaked
    assert argv[argv.index("serve") + 1] == str(model_path(tmp_path, build))
    assert ("--drafter" in argv) == (build in DRAFTED)
    meta = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    assert (meta["tf_version"], meta["tf_sha256"], meta["ctx"]) == (VERSION, PIN, "262144")
    assert meta["prompt_cache_gib"] == ("8" if build.model == "flashnext-abl" else "")
    assert m.files.read_text(base(tmp_path) / ".active") == f"{build.model} tensorfold 127.0.0.1\n"
    assert m.http.unused() == []


# ---------------------------------------------------------------- a build with half a DFlash2 drafter


@pytest.mark.parametrize("action", ["install", "start", "dry-install", "dry-start"])
@pytest.mark.parametrize("kept", ["drafter", "drafter_repo"])
@pytest.mark.parametrize("build", DRAFTED, ids=[build.model for build in DRAFTED])
def test_a_build_with_half_a_drafter_is_refused_before_anything_happens(
    build: Build, kept: str, action: str, tmp_path: Path
) -> None:
    # Task 14 review, F2: refused at the first step of an install or a start, before the preflight, the lock, the
    # Hugging Face CLI, any download or anything stopped; nothing is asked, run, said or written.
    m = home_machine(tmp_path, dry_run=action.startswith("dry"),
                     which={"curl": "/usr/bin/curl", "sha256sum": "/usr/bin/sha256sum"})  # fmt: skip
    install(m, tmp_path, build)
    lone = half_a_drafter(m, tmp_path, build, kept)
    lock = Lock()
    flow = Lifecycle(m.ctx, app.engines(m.ctx), lock=lock)

    with pytest.raises(SparkLlmError) as raised:
        getattr(flow, action.removeprefix("dry-"))(build.model, "tensorfold")

    lacking = "drafter_repo" if kept == "drafter" else "drafter"
    assert str(raised.value).startswith(
        f"the tensorfold build of {build.model} has the option {kept} but not {lacking}:"
    )
    assert (m.commands.calls, m.console.lines, m.processes.launches, lock.taken) == ([], [], [], 0)
    for hook in (engine(m).extra_downloads, engine(m).missing):  # the engine's own reads of it refuse it too
        with pytest.raises(SparkLlmError, match=f"^the tensorfold build of {build.model} has the option {kept} "):
            hook(lone)
