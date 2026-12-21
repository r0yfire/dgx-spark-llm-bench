"""The vllm-flash engine: vLLM v0.33 as blazux's recipe builds it, started by the recipe's own serve.sh (spark-llm.sh:
VF_* 152-158, VF_SETTINGS and VF_MODE 1082-1083, vf_repo to vf_ref_ok 1085-1090, vf_snapshot 1094-1103, vf_install
1105-1133, vf_env_keep 1137, vf_start 1139-1158, vf_alive 1159-1162, missing_for 1337-1342, check_options 1365, the CTX
check 1531-1533, wait_ready 1437, write_active 1592-1595; engine map 1.6), driven with the build the real model file
declares and checked against the oracle's own functions on the same tree."""

import json
import os
import secrets
from pathlib import Path

import pytest

from spark_llm import app, cli
from spark_llm.core import serving, vllm
from spark_llm.core.allowlists import recipe_env
from spark_llm.core.engine import Launch, Prepared
from spark_llm.core.lock import HELD_VARIABLE
from spark_llm.core.state import ActiveState
from spark_llm.engines.vllm_flash.engine import MODE, VllmFlash
from spark_llm.errors import EngineExited, SparkLlmError
from spark_llm.settings import Settings
from tests.fakes import ConsoleLine
from tests.fakes.http import HiddenKey
from tests.parity.compare import Moved
from tests.unit.machine import Machine, machine, registry
from tests.unit.oracle_shell import call, oracle_calls, oracle_variables, settings_block
from tests.unit.test_allowlists import oracle_function
from tests.unit.test_engine_llamacpp import rendered

SPEC = registry().engines["vllm-flash"]
BUILD = next(build for build in registry().builds() if build.engine == "vllm-flash")
NAME = f"llm-{BUILD.model}"
ORACLE_VARS = oracle_variables(["VF_IMAGE", "VF_BASE", "VF_REF", "VF_REPO", "VF_SETTINGS"])
IMAGE, BASE_IMAGE, REF, REPO = (ORACLE_VARS[name] for name in ("VF_IMAGE", "VF_BASE", "VF_REF", "VF_REPO"))
LABEL_FORMAT = '{{index .Config.Labels "qwen38.base"}}'
ENV_FORMAT = "{{range .Config.Env}}{{println .}}{{end}}"
ENVLINES = "PATH=/usr/bin\nPYTHONPATH=/workspace/lib\n\n"  # what the image sets: its own PYTHONPATH kept behind ours
STATE = ["docker", "inspect", "--type", "container", "-f", "{{.State.Status}} {{.RestartCount}}", NAME]
PS_ALL = ["docker", "ps", "-a", "--format", "{{.Names}}"]
PS_LABELED = ["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"]
INDEX_WITH_SCALES = '{"weight_map": {"layers.0.mlp.weight_scale_inv": "fp8.safetensors", "a.weight": "x"}}'
# The model folder an install reads: two small files, two shards, a folder and a hidden file (neither is copied).
MODEL_FILES = {
    "config.json": b'{"model_type": "qwen3_next"}',
    "tokenizer.json": b'{"version": "1.0"}\xff',  # a copy keeps every byte
    "model-00001-of-00002.safetensors": b"shard-1",
    "model-00002-of-00002.safetensors": b"shard-2",
    ".hidden": b"not copied",
    "sub/inner.json": b"{}",
}

# The oracle's programs, replaced: docker answers from HAVE_IMAGE (the image is there), LABEL (its qwen38.base label),
# ENVLINES (its environment) and STATE (a container's status and restart count); its build prints a line and fails
# with BUILD_FAILS=1; the fp8 converter writes the hybrid snapshot's index (CONVERT: scales, none or a failure). git
# answers rev-parse with HEAD (none: not a checkout) and does nothing else; curl prints VERSION_BODY.
PRELUDE = r"""
docker(){
  case "$1 $2" in
    "image inspect")
      if [ "${HAVE_IMAGE:-1}" != 1 ]; then [ "$3" = -f ] && echo "[]"; return 1; fi
      if [ "$3" = -f ]; then
        case "$4" in
          "{{.Id}}") echo "sha256:feed" ;;
          "{{range .Config.Env}}{{println .}}{{end}}") printf '%s' "${ENVLINES:-}" ;;
          *) echo "${LABEL-v0.33}" ;;
        esac
      fi
      return 0 ;;
    "ps -a") return 0 ;;
    "inspect --type") echo "${STATE:-running 0}" ;;
    "logs --tail") printf 'loading\nCUDA error' ;;
    "build -t") echo "Step 1/9 : FROM vllm"; [ "${BUILD_FAILS:-0}" = 0 ] ;;
    "run --rm")
      case "${CONVERT:-scales}" in
        scales) printf '%s' "$INDEX_WITH_SCALES" > "${8%:/dst}/model.safetensors.index.json" ;;
        none) printf '%s' '{"weight_map": {"a.weight": "x"}}' > "${8%:/dst}/model.safetensors.index.json" ;;
        fails) echo "Traceback: out of memory"; return 1 ;;
      esac ;;
  esac
}
git(){
  case "$*" in
    *"rev-parse HEAD") [ -n "${HEAD:-}" ] && echo "$HEAD"; [ -n "${HEAD:-}" ] ;;
  esac
}
need_docker(){ :; }
date(){ echo 2026-12-04T10:00:00+0000; }
curl(){ cat >/dev/null; printf '%s' "${VERSION_BODY:-}"; }
"""


def base(tmp_path: Path) -> Path:
    return tmp_path / "spark-llm"


def model_dir(tmp_path: Path) -> Path:
    return base(tmp_path) / "models" / BUILD.folder


def cache_dir(tmp_path: Path) -> Path:
    return base(tmp_path) / "blazux-hf" / "hub" / f"models--{BUILD.repo.replace('/', '--')}"


def snap(tmp_path: Path) -> Path:
    return cache_dir(tmp_path) / "snapshots" / "local"


def hyb(tmp_path: Path) -> Path:
    return cache_dir(tmp_path) / "snapshots" / "local-fp8hybrid"


def recipe(tmp_path: Path) -> Path:
    """The package's own checkout of the recipe (differences.toml, vllm-flash-recipe-checkout)."""
    return base(tmp_path) / SPEC.paths["recipe"]


def oracle_recipe(tmp_path: Path) -> Path:
    """VF_DIR, the Bash tool's checkout: where the oracle's functions here find the recipe."""
    return base(tmp_path) / "blazux"


def as_package(text: str, tmp_path: Path) -> str:
    """The oracle's text with its checkout named as the package's, as a whole path (compare.Moved)."""
    return Moved(str(oracle_recipe(tmp_path)), str(recipe(tmp_path))).forward(text)


def git_folder(m: Machine, tmp_path: Path) -> None:
    """A checkout's .git: on disk at the oracle's checkout, in the fakes at the package's."""
    (oracle_recipe(tmp_path) / ".git").mkdir(parents=True, exist_ok=True)
    m.files.add_dir(recipe(tmp_path) / ".git")


def home_machine(tmp_path: Path, env: dict[str, str] | None = None, *, dry_run: bool = False) -> Machine:
    """A machine whose state folder is `tmp_path`/spark-llm, the oracle's BASE here, with Docker and git."""
    m = machine({"SPARK_LLM_HOME": str(base(tmp_path)), "PATH": "/usr/bin", **(env or {})}, dry_run=dry_run,
                which={"docker": "/usr/bin/docker", "git": "/usr/bin/git"})  # fmt: skip
    m.files.add_dir(base(tmp_path) / "logs")
    (base(tmp_path) / "logs").mkdir(parents=True, exist_ok=True)  # the oracle's logs go to the disk
    return m


def put(m: Machine, path: Path, data: bytes | str = b"") -> None:
    """A file on disk (for the oracle) and in the fakes (for the package), at the same path."""
    content = data.encode() if isinstance(data, str) else data
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    m.files.add_file(path, content)


def install_weights(m: Machine, tmp_path: Path) -> None:
    for name, data in MODEL_FILES.items():
        put(m, model_dir(tmp_path) / name, data)


def install_recipe(m: Machine, tmp_path: Path, *, base_image: str = BASE_IMAGE) -> None:
    git_folder(m, tmp_path)
    dockerfile = f"FROM {base_image}\nCOPY patches /patches\n"
    (oracle_recipe(tmp_path) / "Dockerfile").write_text(dockerfile)
    m.files.add_file(recipe(tmp_path) / "Dockerfile", dockerfile)


def install_layout(m: Machine, tmp_path: Path, *, prepared: bool = True) -> None:
    put(m, snap(tmp_path) / "config.json", "{}")
    if prepared:
        put(m, hyb(tmp_path) / ".prepared")


def engine(m: Machine) -> VllmFlash:
    found = app.engine_class(SPEC)(m.ctx, SPEC)
    assert isinstance(found, VllmFlash)
    return found


def oracle_env(tmp_path: Path, env: dict[str, str] | None = None) -> dict[str, str]:
    return {"SPARK_LLM_HOME": str(base(tmp_path)), "INDEX_WITH_SCALES": INDEX_WITH_SCALES, **(env or {})}


def answer_ref(m: Machine, tmp_path: Path, head: str | None) -> None:
    rev_parse = ["git", "-C", str(recipe(tmp_path)), "rev-parse", "HEAD"]
    m.commands.answer(rev_parse, "" if head is None else f"{head}\n", returncode=128 if head is None else 0)


def answer_label(m: Machine, label: str | None) -> None:
    """vf_image_ok's query: the image's qwen38.base label (None: no such image)."""
    argv = ["docker", "image", "inspect", "-f", LABEL_FORMAT, IMAGE]
    m.commands.answer(argv, "[]\n" if label is None else f"{label}\n", returncode=1 if label is None else 0)


def label_env(label: str | None) -> dict[str, str]:
    return {"HAVE_IMAGE": "0"} if label is None else {"LABEL": label}


def test_the_engine_is_found_by_its_folder() -> None:
    assert app.engine_class(SPEC) is VllmFlash
    assert (BUILD.model, BUILD.engine) == ("flashnext-abl", "vllm-flash")


# ---------------------------------------------------------------- the image, the folders, the settings


def test_image_tag_from_recipe_commit(tmp_path: Path) -> None:
    # VF_IMAGE="qwen38-flash-dgx:v0.33-${VF_REF:0:8}": the image built here is named after the recipe's commit, so
    # another commit is another image (Task 5: <images.built_prefix>-<the first 8 of pins.recipe_ref>).
    m = home_machine(tmp_path)
    other = "fedcba9876543210fedcba9876543210fedcba98"
    line = next(line for line in settings_block().splitlines() if line.startswith("VF_IMAGE="))
    [(status, oracle_other)] = oracle_calls([f'VF_REF={other}; {line}; printf %s "$VF_IMAGE"'])
    moved = SPEC.model_copy(update={"pins": {**SPEC.pins, "recipe_ref": other}})

    assert engine(m).image() == IMAGE == f"qwen38-flash-dgx:v0.33-{REF[:8]}"
    assert status == 0 and VllmFlash(m.ctx, moved).image() == oracle_other == "qwen38-flash-dgx:v0.33-fedcba98"
    # cleanup removes the built image, never the base it starts from (1847)
    assert engine(m).images() == {IMAGE: "built", BASE_IMAGE: "base"}
    assert VllmFlash(m.ctx, moved).images() == {oracle_other: "built", BASE_IMAGE: "base"}


def test_the_cache_layout_folders_are_the_oracles(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    found = engine(m)
    [(_, cache), (_, snapshot), (_, hybrid), (_, repo)] = oracle_calls(
        [call(function, BUILD.model) for function in ("vf_cache_dir", "vf_snap", "vf_hyb", "vf_repo")],
        oracle_env(tmp_path),
    )

    assert (str(found.cache_dir(BUILD)), str(found.snapshot(BUILD)), str(found.hybrid(BUILD))) == (
        cache, snapshot, hybrid
    )  # fmt: skip
    assert repo == BUILD.repo
    assert found.owned_dirs() == [recipe(tmp_path), base(tmp_path) / "blazux-hf"]  # status's du (1641)
    assert found.weight_dirs() == [base(tmp_path) / "blazux-hf"]  # cleanup weights (1850)


@pytest.mark.parametrize("kv", [None, "", "auto", "fp8_e4m3"], ids=["unset", "empty", "auto", "fp8"])
def test_serve_settings_are_vf_settings(kv: str | None, tmp_path: Path) -> None:
    env = {} if kv is None else {"VF_KV_DTYPE": kv}
    m = home_machine(tmp_path, env)
    oracle = oracle_variables(["VF_SETTINGS", "VF_MODE"], env)

    assert engine(m).serve_settings() == oracle["VF_SETTINGS"].split(" ")
    assert MODE == oracle["VF_MODE"] == "hybrid"


@pytest.mark.parametrize("ctx", ["262144", "131072", "0", "262145", "1048577", "abc", "", "1e5", "٣"])
def test_context_is_the_oracles_check(ctx: str, tmp_path: Path) -> None:
    m = home_machine(tmp_path, {"CTX": ctx})
    [(status, oracle)] = oracle_calls(
        ['[[ "$CTX" =~ ^[0-9]+$ ]] && [ "$CTX" -le "$VF_MAX_CTX" ] || '
         'die "CTX=$CTX: vllm-flash serves at most the model'"'"'s native $VF_MAX_CTX tokens"'],
        {"CTX": ctx},
    )  # fmt: skip
    assert 'die "CTX=$CTX: vllm-flash serves at most the model\'s native $VF_MAX_CTX tokens"' in oracle_function(
        "start_model"
    )

    if status == 0:
        assert engine(m).context(BUILD) == m.ctx.settings.ctx
    else:
        with pytest.raises(SparkLlmError) as raised:
            engine(m).context(BUILD)
        assert f"error: {raised.value}" == oracle


# ---------------------------------------------------------------- missing


@pytest.mark.parametrize("prepared", [True, False], ids=["prepared", "unprepared"])
@pytest.mark.parametrize("layout", [True, False], ids=["layout", "no-layout"])
@pytest.mark.parametrize("label", ["v0.33", "v0.32", None], ids=["built", "other-label", "no-image"])
@pytest.mark.parametrize("head", [REF, "0" * 40, None], ids=["at-ref", "other-ref", "no-checkout"])
@pytest.mark.parametrize("weights", [True, False], ids=["weights", "no-weights"])
def test_missing_is_missing_for(
    weights: bool, head: str | None, label: str | None, layout: bool, prepared: bool, tmp_path: Path
) -> None:
    m = home_machine(tmp_path)
    if weights:
        put(m, model_dir(tmp_path) / "config.json", "{}")
    if layout:
        put(m, snap(tmp_path) / "config.json", "{}")
    if prepared:
        put(m, hyb(tmp_path) / ".prepared")
    answer_ref(m, tmp_path, head)
    answer_label(m, label)
    [(status, oracle)] = oracle_calls(
        [call("missing_for", BUILD.model, "vllm-flash")],
        oracle_env(tmp_path, {"HEAD": head or "", **label_env(label)}),
        prelude=PRELUDE,
    )

    assert status == 0
    assert engine(m).missing(BUILD) == ([] if oracle == "" else as_package(oracle, tmp_path).split("\n"))
    assert m.commands.unused() == []


# ---------------------------------------------------------------- install, as a dry run prints it

INSTALL_STATES = {
    "fresh": {},
    "cloned-elsewhere": {"git": True, "head": "0" * 40},
    "recipe": {"git": True, "head": REF},
    "built": {"git": True, "head": REF, "label": "v0.33"},
    "laid-out": {"git": True, "head": REF, "label": "v0.33", "layout": True},
    "prepared": {"git": True, "head": REF, "label": "v0.33", "layout": True, "prepared": True},
    "prepared-not-built": {"git": True, "head": REF, "layout": True, "prepared": True},
}


@pytest.mark.parametrize("state", list(INSTALL_STATES))
def test_dry_run_install_is_the_oracles(state: str, tmp_path: Path) -> None:
    # vf_install under --dry-run (1105-1133): the checkout's say and `+ git ...` lines, no Dockerfile check (1113),
    # `+ docker build ... > <log>` (1116), vf_snapshot's `+ rm -rf`, `+ mkdir -p` and its description (1097), the
    # conversion's say line and `+ docker run --rm ... > <log>` (1128), and nothing after it.
    facts = INSTALL_STATES[state]
    m = home_machine(tmp_path, dry_run=True)
    if facts.get("git"):
        git_folder(m, tmp_path)
    install_weights(m, tmp_path)
    if facts.get("layout"):
        install_layout(m, tmp_path, prepared=bool(facts.get("prepared")))
    head, label = facts.get("head"), facts.get("label")
    answer_ref(m, tmp_path, head if isinstance(head, str) else None)
    answer_label(m, label if isinstance(label, str) else None)

    engine(m).install(BUILD)
    [(status, oracle)] = oracle_calls(
        [f"DRY=1; {call('vf_install', BUILD.model)}"],
        oracle_env(tmp_path, {"HEAD": head or "", **label_env(label if isinstance(label, str) else None)}),
        prelude=PRELUDE,
    )

    assert status == 0
    assert rendered(m.console.lines) == as_package(oracle, tmp_path)
    assert m.commands.runs == [] and m.commands.unused() == []


# ---------------------------------------------------------------- install, a real run


def tree(path: Path) -> dict[str, str]:
    """What is under `path` on disk: each entry's kind and contents (a link's target), by its relative path."""
    found = {}
    for entry in sorted(path.rglob("*")):
        key = str(entry.relative_to(path))
        if entry.is_symlink():
            found[key] = f"link {os.readlink(entry)}"
        elif entry.is_dir():
            found[key] = "dir"
        else:
            found[key] = f"file {entry.read_bytes()!r}"
    return found


def memory_tree(m: Machine, path: Path) -> dict[str, str]:
    """The same, from the package's fake files."""
    found: dict[str, str] = {}
    for entry in m.files.iterdir(path):
        key = str(entry.relative_to(path))
        if m.files.is_symlink(entry):
            found[key] = f"link {m.files.readlink(entry)}"
        elif m.files.is_dir(entry):
            found[key] = "dir"
            found |= {f"{key}/{name}": kind for name, kind in memory_tree(m, entry).items()}
        else:
            found[key] = f"file {m.files.read_bytes(entry)!r}"
    return dict(sorted(found.items()))


def act_as_file_tools(m: Machine, tmp_path: Path, *, convert: str | None = "scales") -> None:
    """The file programs a real install runs, doing in the fakes what they do: vf_snapshot's `rm -rf` and `mkdir -p`
    of both snapshots and each `cp` of a small file, and the converter writing the hybrid snapshot's index."""
    for snapshot in (snap(tmp_path), hyb(tmp_path)):
        refs = cache_dir(tmp_path) / "refs"
        m.commands.run_returns(["rm", "-rf", str(snapshot)], 0, effect=lambda s=snapshot: m.files.delete_tree(s))
        m.commands.run_returns(
            ["mkdir", "-p", str(snapshot), str(refs)], 0,
            effect=lambda s=snapshot, r=refs: (m.files.mkdir(s), m.files.mkdir(r)),
        )  # fmt: skip
        for name in ("config.json", "tokenizer.json"):
            m.commands.run_returns(
                ["cp", str(model_dir(tmp_path) / name), f"{snapshot}/"], 0,
                effect=lambda s=snapshot, n=name: m.files.add_file(s / n, MODEL_FILES[n]),
            )  # fmt: skip
    conv = convert_argv(tmp_path)
    if convert == "scales":
        index = hyb(tmp_path) / "model.safetensors.index.json"
        m.commands.run_returns(conv, 0, effect=lambda: m.files.add_file(index, INDEX_WITH_SCALES))
    elif convert == "none":
        index = hyb(tmp_path) / "model.safetensors.index.json"
        m.commands.run_returns(conv, 0, effect=lambda: m.files.add_file(index, '{"weight_map": {"a.weight": "x"}}'))
    elif convert == "fails":
        m.commands.run_returns(conv, 1, stdout="Traceback: out of memory\n")


def convert_argv(tmp_path: Path) -> list[str]:
    return [
        "docker", "run", "--rm", "--name", "spark-llm-fp8convert", "-v", f"{model_dir(tmp_path)}:/src:ro",
        "-v", f"{hyb(tmp_path)}:/dst", "-v", f"{recipe(tmp_path)}/tools:/tools:ro", "--entrypoint", "python3", IMAGE,
        "/tools/fp8_convert.py", "/dst",
    ]  # fmt: skip


BUILD_ARGV = ["docker", "build", "-t", IMAGE]


def test_a_real_install_builds_lays_out_and_converts_as_the_oracle_does(tmp_path: Path) -> None:
    # The recipe at its commit, the image not built: the Dockerfile check, the build to its log, both snapshots (the
    # small files copied, each shard a link to /src/<name>, refs/main naming "local"), the conversion to its log, the
    # index check and the .prepared marker. The two trees come out the same.
    m = home_machine(tmp_path)
    install_weights(m, tmp_path)
    install_recipe(m, tmp_path)
    answer_ref(m, tmp_path, REF)
    answer_label(m, "")
    m.commands.answer(["grep", "-qF", f"FROM {BASE_IMAGE}", str(recipe(tmp_path) / "Dockerfile")])
    act_as_file_tools(m, tmp_path)
    logs = base(tmp_path) / "logs"

    engine(m).install(BUILD)
    package_tree = memory_tree(m, base(tmp_path) / "blazux-hf")
    [(status, oracle)] = oracle_calls(
        [call("vf_install", BUILD.model)], oracle_env(tmp_path, {"HEAD": REF, "LABEL": ""}), prelude=PRELUDE
    )

    assert status == 0
    assert rendered(m.console.lines) == as_package(oracle, tmp_path)
    assert package_tree == tree(base(tmp_path) / "blazux-hf")
    assert package_tree[f"hub/models--{BUILD.repo.replace('/', '--')}/refs/main"] == "file b'local\\n'"
    runs = [(call.argv, call.log, call.env) for call in m.commands.runs]
    assert ([*BUILD_ARGV, str(recipe(tmp_path))], logs / "vllm-flash-build.log", None) in runs
    assert (convert_argv(tmp_path), logs / "vllm-flash-fp8convert.log", None) in runs
    assert m.files.exists(hyb(tmp_path) / ".prepared")
    assert m.commands.unused() == []


def test_a_real_install_with_everything_in_place_changes_nothing(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    install_weights(m, tmp_path)
    install_recipe(m, tmp_path)
    install_layout(m, tmp_path)
    answer_ref(m, tmp_path, REF)
    answer_label(m, "v0.33")
    m.commands.answer(["grep", "-qF", f"FROM {BASE_IMAGE}", str(recipe(tmp_path) / "Dockerfile")])

    engine(m).install(BUILD)

    assert m.console.texts("say") == [
        f"blazux's recipe already at {REF}",
        f"Image {IMAGE} already built",
        f"The recipe's cache layout is in place ({snap(tmp_path)})",
        f"fp8 side layers already prepared ({hyb(tmp_path)})",
    ]
    assert m.commands.runs == []


def test_the_install_runs_nothing_in_the_bash_tools_checkout(tmp_path: Path) -> None:
    # R31-11: the package lives beside the Bash tool on one state folder. Its checkout of the recipe is its own, so the
    # Bash tool's (at its own commit, blazux/) is never fetched, checked out, read or built from, and stays as it is
    m = home_machine(tmp_path)
    install_weights(m, tmp_path)
    install_layout(m, tmp_path)
    theirs, ours = oracle_recipe(tmp_path), recipe(tmp_path)
    m.files.add_dir(theirs / ".git")
    m.files.add_file(theirs / "Dockerfile", f"FROM {BASE_IMAGE}\n", mtime_ns=7)
    answer_ref(m, tmp_path, None)  # no checkout of the package's yet

    def cloned() -> None:
        m.files.add_dir(ours / ".git")
        m.files.add_file(ours / "Dockerfile", f"FROM {BASE_IMAGE}\n")

    m.commands.run_returns(["git", "clone", "-q", REPO, str(ours)], 0, effect=cloned)
    m.commands.run_returns(["git", "-C", str(ours), "fetch", "-q", "origin"], 0)
    checkout = ["git", "-C", str(ours), "-c", "advice.detachedHead=false", "checkout", "-q", "--force", REF]
    m.commands.run_returns(checkout, 0)
    m.commands.answer(["grep", "-qF", f"FROM {BASE_IMAGE}", str(ours / "Dockerfile")])
    answer_label(m, "")
    m.commands.run_returns([*BUILD_ARGV, str(ours)], 0)

    engine(m).install(BUILD)

    assert m.commands.unused() == []
    words = [word for call in m.commands.calls for word in getattr(call, "argv", [])]
    assert [word for word in words if word == str(theirs) or word.startswith(f"{theirs}/")] == []
    assert (m.files.read_text(theirs / "Dockerfile"), m.files.mtime_ns(theirs / "Dockerfile")) == (
        f"FROM {BASE_IMAGE}\n",
        7,
    )
    assert sorted(m.files.iterdir(theirs)) == [theirs / ".git", theirs / "Dockerfile"]


# The recipe_ref at which blazux-hf/, which both tools use, was checked to hold a layout both read (review of fix round
# 2, M6), against the Bash tool's 01731a1: `git diff 01731a1 26370b8 -- tools scripts profiles` is empty, so the fp8
# converter (tools/fp8_convert.py) and scripts/serve.sh, which reads the cache's snapshots, are the same; the
# Dockerfile's patches touch neither.
CACHE_CHECKED_AT = "26370b82b603ef12f5714393d551de0b223ed6e6"


def test_the_shared_cache_layout_was_checked_at_this_recipe_ref() -> None:
    # Moving recipe_ref: diff tools/, scripts/ and profiles/ with the Bash tool's 01731a1, record what was found in
    # differences.toml (vllm-flash-recipe-checkout) and here, and only then move CACHE_CHECKED_AT
    assert SPEC.pins["recipe_ref"] == CACHE_CHECKED_AT, "recipe_ref moved: recheck that blazux-hf/ stays valid (M6)"


FAILURES = {
    "dockerfile": "the recipe's Dockerfile does not start FROM {base}",
    "build": "the image build failed (see {logs}/vllm-flash-build.log)",
    "convert": "the fp8 conversion failed (see {logs}/vllm-flash-fp8convert.log)",
    "no-scales": "the converted index names no fp8 weight scales: the conversion did not take",
}


@pytest.mark.parametrize("failure", list(FAILURES))
def test_a_failing_install_step_is_the_oracles(failure: str, tmp_path: Path) -> None:
    # 1113: a Dockerfile that is not the pinned one's; 1119: the build's last 20 log lines, then the error; 1129: the
    # conversion's last 15; 1130: an index that names no fp8 scales (no .prepared then)
    m = home_machine(tmp_path)
    install_weights(m, tmp_path)
    install_recipe(m, tmp_path, base_image="vllm/vllm-openai:latest" if failure == "dockerfile" else BASE_IMAGE)
    answer_ref(m, tmp_path, REF)
    answer_label(m, "")
    dockerfile = str(recipe(tmp_path) / "Dockerfile")
    m.commands.answer(["grep", "-qF", f"FROM {BASE_IMAGE}", dockerfile], returncode=1 if failure == "dockerfile" else 0)
    logs = base(tmp_path) / "logs"
    build = [*BUILD_ARGV, str(recipe(tmp_path))]
    if failure == "build":
        m.commands.run_returns(build, 1, stdout="Step 1/9 : FROM vllm\n")
        m.commands.answer(["tail", "-20", str(logs / "vllm-flash-build.log")], "Step 1/9 : FROM vllm\n")
    else:
        m.commands.run_returns(build, 0, stdout="Step 1/9 : FROM vllm\n")
    act_as_file_tools(m, tmp_path, convert={"convert": "fails", "no-scales": "none"}.get(failure, "scales"))
    if failure == "convert":
        m.commands.answer(["tail", "-15", str(logs / "vllm-flash-fp8convert.log")], "Traceback: out of memory\n")

    with pytest.raises(SparkLlmError) as raised:
        engine(m).install(BUILD)
    facts = {"HEAD": REF, "LABEL": "", "BUILD_FAILS": str(int(failure == "build")),
             "CONVERT": {"convert": "fails", "no-scales": "none"}.get(failure, "scales")}  # fmt: skip
    [(status, oracle)] = oracle_calls([call("vf_install", BUILD.model)], oracle_env(tmp_path, facts), prelude=PRELUDE)

    assert str(raised.value) == FAILURES[failure].format(base=BASE_IMAGE, logs=logs)
    assert status == 1
    said = "\n".join(filter(None, [rendered(m.console.lines), f"error: {raised.value}"]))
    assert said == as_package(oracle, tmp_path)
    assert not m.files.exists(hyb(tmp_path) / ".prepared")


@pytest.mark.parametrize("index", ["{not json", '["a"]', '{"weight_map": [1]}', None], ids=["text", "list", "ints",
                                                                                           "absent"])  # fmt: skip
def test_an_index_the_check_cannot_read_is_one_without_scales(index: str | None, tmp_path: Path) -> None:
    # the oracle's python3 -c fails (with its traceback on stderr: differences.toml, fp8-index-unreadable), and the
    # install dies with the same message as for an index without scales
    m = home_machine(tmp_path)
    install_weights(m, tmp_path)
    install_recipe(m, tmp_path)
    install_layout(m, tmp_path, prepared=False)
    answer_ref(m, tmp_path, REF)
    answer_label(m, "v0.33")
    m.commands.answer(["grep", "-qF", f"FROM {BASE_IMAGE}", str(recipe(tmp_path) / "Dockerfile")])
    act_as_file_tools(m, tmp_path, convert=None)
    if index is not None:
        path = hyb(tmp_path) / "model.safetensors.index.json"
        m.commands.run_returns(convert_argv(tmp_path), 0, effect=lambda: m.files.add_file(path, index))

    with pytest.raises(SparkLlmError, match=r"^the converted index names no fp8 weight scales: the conversion did not"):
        engine(m).install(BUILD)
    assert not m.files.exists(hyb(tmp_path) / ".prepared")


# ---------------------------------------------------------------- the start, as a dry run prints it

START_ENVS = {
    "default": {},
    "ctx": {"CTX": "131072"},
    "kv-auto": {"VF_KV_DTYPE": "auto"},
    "bind-port": {"BIND": "127.0.0.1", "PORT": "8100"},
    "credentials": {"HF_TOKEN": "canary-hf", "CC": "canary-cc"},
}


@pytest.mark.parametrize("env", list(START_ENVS.values()), ids=list(START_ENVS))
@pytest.mark.parametrize("installed", [True, False], ids=["installed", "empty"])
def test_dry_run_start_is_the_oracles(installed: bool, env: dict[str, str], tmp_path: Path) -> None:
    # The whole dry run of a start (1521-1562): the missing verdict, stop_all's lines, then vf_start, which has no
    # dry-run branch but the key's (1154, 1156): the image's PYTHONPATH, the say line and `+ env -C <recipe> ...
    # scripts/serve.sh`, the argv joined by spaces (two of its words hold spaces).
    m = home_machine(tmp_path, env, dry_run=True)
    if installed:
        put(m, model_dir(tmp_path) / "config.json", "{}")
        install_layout(m, tmp_path)
    answer_ref(m, tmp_path, REF if installed else None)
    answer_label(m, "v0.33" if installed else None)
    m.commands.answer(["docker", "info"])
    m.commands.answer(PS_ALL)
    m.commands.answer(PS_LABELED)
    inspect_env = ["docker", "image", "inspect", "-f", ENV_FORMAT, IMAGE]
    m.commands.answer(inspect_env, ENVLINES if installed else "[]\n", returncode=0 if installed else 1)

    app.lifecycle(m.ctx).start(BUILD.model, "vllm-flash")
    facts = {"HEAD": REF if installed else "", **label_env("v0.33" if installed else None), "ENVLINES": ENVLINES}
    [(status, oracle)] = oracle_calls(
        [f"DRY=1 && start_model {BUILD.model} vllm-flash"], oracle_env(tmp_path, {**env, **facts}), prelude=PRELUDE
    )

    assert status == 0
    assert rendered(m.console.lines) == as_package(oracle, tmp_path)
    assert "+ env -C " in oracle and "scripts/serve.sh" in oracle
    assert not m.files.exists(base(tmp_path) / ".api_key")  # a dry run never reads (or makes) the key
    assert not m.files.exists(base(tmp_path) / "vllm-auth")
    assert m.commands.runs == [] and m.commands.unused() == []


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_a_home_with_white_space_is_refused_after_stop_all(dry_run: bool, tmp_path: Path) -> None:
    # 1146, in vf_start, in both modes: after stop_all and the image's PYTHONPATH, before the say line (serve.sh splits
    # DOCKER_EXTRA on white space). The serving model is stopped first, as in the oracle (G14).
    home = tmp_path / "spark llm"
    m = machine({"SPARK_LLM_HOME": str(home), "PATH": "/usr/bin", "BIND": "127.0.0.1"}, dry_run=dry_run,
                which={"docker": "/usr/bin/docker", "git": "/usr/bin/git"})  # fmt: skip
    folder = home / "models" / BUILD.folder
    m.files.add_file(folder / "config.json", "{}")
    cache = home / "blazux-hf" / cache_dir(tmp_path).relative_to(base(tmp_path) / "blazux-hf")
    m.files.add_file(cache / "snapshots" / "local" / "config.json", "{}")
    m.files.add_file(cache / "snapshots" / "local-fp8hybrid" / ".prepared")
    m.files.add_file(home / ".api_key", f"sk-local-{secrets.token_hex(16)}\n", mode=0o600)
    m.commands.answer(["git", "-C", str(home / SPEC.paths["recipe"]), "rev-parse", "HEAD"], f"{REF}\n")
    answer_label(m, "v0.33")
    m.commands.answer(["docker", "info"])
    m.commands.answer(PS_ALL, "llm-old\n")
    m.commands.answer(PS_LABELED, "llm-old\n")
    m.commands.answer(["docker", "image", "inspect", "-f", ENV_FORMAT, IMAGE], ENVLINES)

    with pytest.raises(SparkLlmError) as raised:
        app.lifecycle(m.ctx).start(BUILD.model, "vllm-flash")

    assert str(raised.value) == (
        "vllm-flash: SPARK_LLM_HOME must not contain whitespace (serve.sh splits its Docker flags on it)"
    )
    assert m.console.texts("say") == ["Stopping llm-old"]
    stopped = ["docker", "rm", "-f", "llm-old"]
    assert [call.argv for call in m.commands.runs] == ([] if dry_run else [stopped])
    assert m.commands.unused() == []


@pytest.mark.parametrize("locale", ["en_US.UTF-8", "C"])
@pytest.mark.parametrize("char", ["\u3000", "\u2003", "\u2028", "\u1680"], ids=lambda c: f"U+{ord(c):04X}")
def test_a_unicode_space_in_the_home_is_refused_as_the_oracle_does(char: str, locale: str, tmp_path: Path) -> None:
    # 1146 reads bash's [[:space:]] in the run's locale (R17-9): a Unicode space is white space under a UTF-8 locale
    # only. Checked against vf_start's dry run on the Mac's bash, which agrees with the Spark's glibc class on these
    # (it also counts the no-break spaces, which the Spark's does not: tests/unit/test_recipes.py has the Spark's)
    home = tmp_path / f"spark{char}llm"
    m = machine({"SPARK_LLM_HOME": str(home), "PATH": "/usr/bin", "LC_ALL": locale}, dry_run=True,
                which={"docker": "/usr/bin/docker", "git": "/usr/bin/git"})  # fmt: skip
    m.commands.answer(["docker", "image", "inspect", "-f", ENV_FORMAT, IMAGE], ENVLINES)
    raised: SparkLlmError | None = None

    try:
        engine(m).launch(BUILD, Prepared("262144", []))
    except SparkLlmError as error:
        raised = error
    [(status, oracle)] = oracle_calls(
        [f"DRY=1; {call('vf_start', BUILD.model, NAME)}"],
        {"SPARK_LLM_HOME": str(home), "LC_ALL": locale, "ENVLINES": ENVLINES},
        prelude=PRELUDE,
    )

    assert (raised is not None) == (locale == "en_US.UTF-8") and status == int(raised is not None)
    error = [] if raised is None else [f"error: {raised}"]
    moved = Moved(str(home / "blazux"), str(home / SPEC.paths["recipe"]))
    assert "\n".join(filter(None, [rendered(m.console.lines), *error])) == moved.forward(oracle)
    assert m.commands.unused() == []


# ---------------------------------------------------------------- a real start


def real_start_machine(tmp_path: Path, env: dict[str, str] | None = None) -> tuple[Machine, str]:
    """A machine where the build is installed, a container of ours (llm-old) runs, and the new server answers with the
    key on BIND:PORT; with the key."""
    m = home_machine(tmp_path, {"BIND": "127.0.0.1", **(env or {})})
    put(m, model_dir(tmp_path) / "config.json", "{}")
    install_layout(m, tmp_path)
    key = f"sk-local-{secrets.token_hex(16)}"
    m.files.add_file(base(tmp_path) / ".api_key", f"{key}\n", mode=0o600)
    m.commands.answer(["docker", "info"])
    answer_ref(m, tmp_path, REF)
    answer_label(m, "v0.33")
    m.commands.answer(PS_ALL, "llm-old\n")
    m.commands.answer(PS_LABELED, "llm-old\n")
    m.commands.answer(["docker", "image", "inspect", "-f", ENV_FORMAT, IMAGE], ENVLINES)
    m.commands.answer(STATE, "running 0\n")
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:feed\n")
    answer_ref(m, tmp_path, REF)
    port = (env or {}).get("PORT", "8000")
    url = f"http://127.0.0.1:{port}"
    m.http.answer("GET", f"{url}/v1/models", 200, '{"data": []}', key=key)
    m.http.answer("POST", f"{url}/v1/chat/completions", 200, "{}", key=key)
    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for sent in (None, serving.WRONG_KEY):
            m.http.answer("POST", f"{url}{route}", 401, key=sent)
    m.http.answer("GET", f"{url}/version", 200, '{"version":"0.33.0"}\n', key=key)
    return m, key


def serve_argv(tmp_path: Path, *, ctx: str = "262144", kv: str = "fp8_e4m3", port: str = "8000") -> list[str]:
    docker_extra = (
        f"--label spark-llm=1 -v {model_dir(tmp_path)}:/src:ro -v {base(tmp_path)}/vllm-auth:/opt/spark-llm-auth:ro "
        "-e VLLM_API_KEY -e PYTHONPATH=/opt/spark-llm-auth:/workspace/lib"
    )
    return [
        "env", "-C", str(recipe(tmp_path)), f"IMAGE={IMAGE}", f"NAME={NAME}", f"MODEL={BUILD.repo}",
        f"HF_CACHE={base(tmp_path)}/blazux-hf", "MODE=hybrid", f"PORT=127.0.0.1:{port}", f"CTX={ctx}", "YARN=0",
        "EFFORT_ALIAS=0", f"SERVED_MODEL_NAME={BUILD.served}", "EXTRA=--middleware spark_llm_auth.RequireApiKey",
        f"DOCKER_EXTRA={docker_extra}", "SEQS=16", "MAMBA_SSM_DTYPE=bfloat16", f"KV_DTYPE={kv}",
        "KV_CACHE_MEM=13958643712", "MTP=3", "DRAFT_VOCAB=0", "MTP_DRAFT_QUANT=nvfp4", "BATCH_TOKENS=16384",
        "scripts/serve.sh",
    ]  # fmt: skip


@pytest.mark.parametrize(
    "env", [{}, {"CTX": "131072", "VF_KV_DTYPE": "auto", "PORT": "8100"}], ids=["default", "ctx-kv-port"]
)
def test_the_build_from_the_model_file_drives_a_real_start(env: dict[str, str], tmp_path: Path) -> None:
    # The whole real start through the Lifecycle, on the build the model file declares: the middleware written before
    # stop_all (1546), serve.sh after it (G14), the wait with /invocations among the routes that must refuse (1404),
    # then write_active's vllm-flash keys (1592-1595).
    m, _ = real_start_machine(tmp_path, env)
    at_sweep: list[bool] = []
    auth = base(tmp_path) / "vllm-auth" / "spark_llm_auth.py"
    m.commands.run_returns(["docker", "rm", "-f", "llm-old"], 0, effect=lambda: at_sweep.append(m.files.exists(auth)))

    app.lifecycle(m.ctx).start(BUILD.model, "vllm-flash")

    expected = serve_argv(tmp_path, ctx=env.get("CTX", "262144"), kv=env.get("VF_KV_DTYPE", "fp8_e4m3"),
                          port=env.get("PORT", "8000"))  # fmt: skip
    assert [call.argv for call in m.commands.runs] == [["docker", "rm", "-f", "llm-old"], expected]
    assert at_sweep == [True] and m.files.read_text(auth) == vllm.MODULE
    assert m.console.texts("say") == [
        "Stopping llm-old",
        f"Starting {BUILD.title} on vLLM v0.33 (blazux's recipe, MODE=hybrid, {env.get('CTX', '262144')} ctx)",
        serving.WAITING,
        "Auth check passed: requests without a valid key are refused (/v1/chat/completions /invocations and other "
        "inference paths)",
        f"Ready: http://127.0.0.1:{env.get('PORT', '8000')}/v1  (model: {BUILD.served}, engine: vllm-flash)",
    ]
    meta = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    assert (meta["engine"], meta["image"], meta["recipe_head"], meta["vllm_version"]) == (
        "vllm-flash", IMAGE, REF, "0.33.0"
    )  # fmt: skip
    assert m.http.unused() == [] and m.commands.unused() == []


KEPT_AND_DROPPED = {
    "LANG": "en_US.UTF-8", "LC_ALL": "C", "LC_CTYPE": "C.UTF-8", "TERM": "xterm", "TZ": "UTC", "TMPDIR": "/tmp/x",
    "USER": "ada", "LOGNAME": "ada", "SHELL": "/bin/bash", "LANGUAGE": "en", "DOCKER_HOST": "unix:///run/d.sock",
    "DOCKER_CONFIG": "/home/ada/.docker", "HF_TOKEN": "canary-hf", "OPENAI_API_KEY": "canary-openai", "CC": "canary-cc",
    "PYTHONPATH": "/x", "LD_LIBRARY_PATH": "/y", "CUDA_VISIBLE_DEVICES": "0", "VLLM_API_KEY": "canary-old-key",
    "SPARK_LLM_LOCK_HELD": "4242", "XDG_RUNTIME_DIR": "/run/user/1", "MODE": "canary-mode", "IMAGE": "canary-image",
}  # fmt: skip


def test_serve_sh_gets_recipe_env_only(tmp_path: Path) -> None:
    # vf_start's subshell (1153-1157): every exported variable vf_env_keep does not keep is unset (credentials, CC,
    # which serve.sh would take for vLLM's compile config, a stale VLLM_API_KEY, the lock's holder), then the key is
    # exported as VLLM_API_KEY; serve.sh's own settings come as env's assignments on its command line. The key is in
    # no argv: `-e VLLM_API_KEY` inside DOCKER_EXTRA copies it from serve.sh's environment into the container.
    m, key = real_start_machine(tmp_path, KEPT_AND_DROPPED)
    keep = [name for name in sorted(m.ctx.settings.env) if name.isidentifier()]
    [(status, oracle)] = oracle_calls(
        [f'for v in {" ".join(keep)}; do vf_env_keep "$v" && echo "$v"; done; true'], prelude=""
    )

    app.lifecycle(m.ctx).start(BUILD.model, "vllm-flash")

    serve = m.commands.runs[-1]
    assert status == 0 and serve.argv == serve_argv(tmp_path)
    assert serve.env is not None
    assert serve.env.names() == sorted({*oracle.split("\n"), "VLLM_API_KEY"})
    given = serve.env.as_dict()
    got, want = HiddenKey(given.pop("VLLM_API_KEY")), HiddenKey(key)
    assert got == want  # the key, not the caller's VLLM_API_KEY
    assert given == {name: m.ctx.settings.env[name] for name in oracle.split("\n")}
    as_recipe_env = serve.env == recipe_env(m.ctx.settings.env, VLLM_API_KEY=key)
    assert as_recipe_env
    assert HELD_VARIABLE not in given and "HF_TOKEN" not in given and "CC" not in given
    assert not any(key in word for word in serve.argv)


def test_serve_sh_never_gets_the_lock_holder_while_the_run_holds_the_lock(tmp_path: Path) -> None:
    # A start through the CLI holds the benchmark lock: the programs that get the run's own environment get
    # SPARK_LLM_LOCK_HELD (docker rm here), serve.sh's allow-listed environment never does (differences.toml,
    # lock-held-env, which tolerates the name only where the run's own environment reaches).
    m, _ = real_start_machine(tmp_path)
    env = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(base(tmp_path)), "BIND": "127.0.0.1", "PATH": "/usr/bin"}

    def ports(settings: Settings) -> cli.Ports:
        return cli.Ports(m.commands, m.files, m.http, m.clock, m.console, m.processes)

    assert cli.main(["start", BUILD.model, "--engine", "vllm-flash"], env=env, ports=ports) == 0
    rm, serve = m.commands.runs
    assert rm.argv == ["docker", "rm", "-f", "llm-old"]
    assert rm.env is not None and rm.env.as_dict()[HELD_VARIABLE] == str(os.getpid())
    assert serve.argv[-1] == "scripts/serve.sh"
    assert serve.env is not None and HELD_VARIABLE not in serve.env.names()


# ---------------------------------------------------------------- liveness


@pytest.mark.parametrize(
    ("state", "alive"),
    [("running 0", True), ("restarting 2", True), ("restarting 3", False), ("running 3", False), ("exited 1", False)],
)
def test_check_alive_allows_two_restarts_then_removes_the_container(state: str, alive: bool, tmp_path: Path) -> None:
    # 1437: vf_alive, else `docker logs --tail 60`, `docker rm -f` (silent: its restart policy would start it again),
    # `container <c> exited (removed)`
    m = home_machine(tmp_path)
    m.commands.answer(STATE, f"{state}\n")
    m.commands.answer(["docker", "logs", "--tail", "60", NAME], "loading\n", stderr="CUDA error")
    flash = engine(m)

    if alive:
        flash.check_alive(BUILD, Launch(NAME))
        return
    with pytest.raises(EngineExited) as raised:
        flash.check_alive(BUILD, Launch(NAME))
    assert raised.value.message == f"container {NAME} exited (removed)"
    assert raised.value.show_tail is not None and raised.value.cleanup is not None
    raised.value.show_tail()
    raised.value.cleanup()
    assert m.console.lines == [ConsoleLine("out", "loading\nCUDA error")]
    assert [(call.argv, call.check) for call in m.commands.runs] == [(["docker", "rm", "-f", NAME], False)]


# ---------------------------------------------------------------- the run configuration


@pytest.mark.parametrize("version", ['{"version":"0.33.0"}', "", "not json"], ids=["json", "none", "text"])
@pytest.mark.parametrize(
    ("env", "head"),
    [({}, REF), ({"VF_KV_DTYPE": "auto", "CTX": "131072"}, REF), ({}, None)],
    ids=["default", "kv-ctx", "no-head"],
)
def test_active_json_is_write_actives(env: dict[str, str], head: str | None, version: str, tmp_path: Path) -> None:
    m = home_machine(tmp_path, env)
    key = f"sk-local-{secrets.token_hex(16)}"
    m.files.add_file(base(tmp_path) / ".api_key", f"{key}\n", mode=0o600)
    (base(tmp_path) / ".api_key").parent.mkdir(parents=True, exist_ok=True)
    (base(tmp_path) / ".api_key").write_text(f"{key}\n")
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:feed\n")
    answer_ref(m, tmp_path, head)
    m.http.answer("GET", "http://127.0.0.1:8000/version", 200 if version else 0, version, key=key)
    flash = engine(m)
    prepared = Prepared(m.ctx.settings.ctx, [])
    oracle_state = tmp_path / "oracle-state"

    ActiveState(m.ctx).write(BUILD, prepared.context, lambda: flash.run_config(BUILD, prepared, Launch(NAME)))
    [(status, _)] = oracle_calls(
        [f"ACTIVE={oracle_state}/a; ACTIVE_META={oracle_state}/a.json; mkdir -p {oracle_state}; "
         f"write_active {BUILD.model} vllm-flash {NAME}"],
        oracle_env(tmp_path, {**env, "VERSION_BODY": version, "HEAD": head or ""}),
        prelude=PRELUDE,
    )  # fmt: skip

    assert status == 0
    package = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    oracle = json.loads((oracle_state / "a.json").read_text())
    assert package == oracle | {"started": package["started"]}
    assert package["settings"] == ORACLE_VARS["VF_SETTINGS"].replace("fp8_e4m3", env.get("VF_KV_DTYPE", "fp8_e4m3"))
    assert m.commands.unused() == []


def test_stop_and_status_leave_it_to_the_shared_container_sweep(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    flash = engine(m)

    flash.stop()

    assert (flash.status_lines(), flash.identities(), flash.container_name(BUILD)) == ([], [], NAME)
    assert m.commands.calls == [] and m.console.lines == []


def test_prepare_writes_the_middleware_and_returns_what_it_was_given(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    prepared = Prepared("262144", [])

    assert engine(m).prepare(BUILD, prepared) is prepared
    assert m.files.read_text(base(tmp_path) / "vllm-auth" / "spark_llm_auth.py") == vllm.MODULE
    assert engine(m).model_args(BUILD) == []
