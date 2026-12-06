"""The vllm-myllmbox engine: vLLM 0.32 as myllmbox's kit runs it, started by the kit's own run.sh (spark-llm.sh: VM_*
162-167, vm_link to vm_incomplete 1176-1178, vm_install 1180-1191, vm_recipe 1193-1221, vm_start 1223-1240,
missing_for 1343-1348, the CTX and BIND checks 1534-1537, the container name 1549, wait_ready 1438-1439, write_active
1596-1599; engine map 1.7), driven with the build the real model file declares and checked against the oracle's own
functions on the same tree. No test here runs Docker: the oracle's docker and git are shell functions, the package's
are the fakes."""

import json
import os
import secrets
import subprocess
from pathlib import Path

import pytest

from spark_llm import app, cli
from spark_llm.core import serving, vllm
from spark_llm.core.allowlists import recipe_env
from spark_llm.core.engine import Launch, Prepared
from spark_llm.core.lock import HELD_VARIABLE
from spark_llm.core.state import ActiveState
from spark_llm.engines.vllm_myllmbox.engine import RecipeError, VllmMyllmbox, readlink_f
from spark_llm.errors import CommandFailed, EngineExited, SparkLlmError
from spark_llm.settings import Settings
from tests.fakes import ConsoleLine, MemoryFiles
from tests.fakes.http import HiddenKey
from tests.unit.machine import Machine, machine, registry
from tests.unit.oracle_shell import call, oracle_calls, oracle_variables, run_oracle
from tests.unit.test_allowlists import oracle_function
from tests.unit.test_engine_llamacpp import rendered
from tests.unit.test_engine_vllm_flash import KEPT_AND_DROPPED, base, put

SPEC = registry().engines["vllm-myllmbox"]
BUILD = next(build for build in registry().builds() if build.engine == "vllm-myllmbox")
ORACLE_VARS = oracle_variables(["VM_IMAGE", "VM_REF", "VM_REPO", "VM_NAME", "VM_MAX_CTX"])
IMAGE, REF, REPO, NAME = (ORACLE_VARS[name] for name in ("VM_IMAGE", "VM_REF", "VM_REPO", "VM_NAME"))
ENV_FORMAT = "{{range .Config.Env}}{{println .}}{{end}}"
ENVLINES = "PATH=/usr/bin\nPYTHONPATH=/workspace/patches\n\n"  # the image's own PYTHONPATH, kept behind ours
PS_ALL = ["docker", "ps", "-a", "--format", "{{.Names}}"]
PS_LABELED = ["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"]
RUNNING = ["docker", "inspect", "--type", "container", "-f", "{{.State.Running}}", NAME]
LABEL_OF = ["docker", "inspect", "--type", "container", "-f", '{{index .Config.Labels "spark-llm"}}', NAME]
NULL = Path("/dev/null")
# The kit's recipe.yaml as its pinned commit has it, in short: every line vm_recipe replaces exactly once, the model it
# lists commented out, and lines it keeps.
RECIPE = """name: qwen38-flash-next
container:
  image: myllmbox/qwen38-flash-next-vllm:v5.4
  docker_args: --security-opt seccomp=unconfined --shm-size 16g
model:
  # model: myllmbox/Qwen3.8-Flash-Next-hibrid48-uncensored
  model: nvidia/Qwen3.8-Flash-Next-FP4-Local
  port: 8000
  models_dir: ~/models
  cache_dir: ~/.cache/qwen38
serve:
  served-model-name: qwen38-flash-next
  max-model-len: 409600
  hf-overrides: '{"rope_scaling": {"rope_type": "yarn", "factor": 1.5625}}'
  kv-cache-dtype: bfloat16 # 26 GB
"""

# The oracle's programs, replaced: docker answers from HAVE_IMAGE (the image is there), ENVLINES (its environment) and
# RUNNING (the container's state), and notes each `docker rm -f`; git answers rev-parse with HEAD (none: not a checkout)
# and does nothing else; `env -C <recipe> ./run.sh <cfg>` notes its arguments and environment's names, prints run.sh's
# output and fails when <BASE>/run-fails is there (BASE: a shell variable, which the reduced environment keeps).
PRELUDE = r"""
docker(){
  case "$1 $2" in
    "image inspect")
      if [ "${HAVE_IMAGE:-1}" != 1 ]; then [ "$3" = -f ] && echo "[]"; return 1; fi
      if [ "$3" = -f ]; then
        case "$4" in
          "{{.Id}}") echo "sha256:feed" ;;
          *) printf '%s' "${ENVLINES:-}" ;;
        esac
      fi
      return 0 ;;
    "ps -a") return 0 ;;
    "rm -f") echo "$3" >> "$BASE/docker-rm" ;;
    "inspect --type") echo "${RUNNING:-true}" ;;
  esac
}
git(){
  case "$*" in
    *"rev-parse HEAD") [ -n "${HEAD:-}" ] && echo "$HEAD"; [ -n "${HEAD:-}" ] ;;
  esac
}
env(){
  printf '%s\n' "$@" > "$BASE/env-args"; compgen -e | LC_ALL=C sort > "$BASE/env-names"
  printf 'pulling the image\nrun.sh: the server did not start\n'; [ ! -e "$BASE/run-fails" ]
}
need_docker(){ :; }
date(){ echo 2026-12-04T10:00:00+0000; }
curl(){ cat >/dev/null; printf '%s' "${VERSION_BODY:-}"; }
"""


def vm_dir(tmp_path: Path) -> Path:
    return base(tmp_path) / "myllmbox"


def model_dir(tmp_path: Path) -> Path:
    return base(tmp_path) / "models" / BUILD.folder


def model_link(tmp_path: Path) -> Path:
    return vm_dir(tmp_path) / "models" / BUILD.repo.rsplit("/", 1)[-1]


def recipe_copy(tmp_path: Path) -> Path:
    return vm_dir(tmp_path) / f"spark-llm-{BUILD.model}.yaml"


def run_log(tmp_path: Path) -> Path:
    return base(tmp_path) / "logs" / f"vllm-myllmbox-{BUILD.model}.log"


def home_machine(tmp_path: Path, env: dict[str, str] | None = None, *, dry_run: bool = False) -> Machine:
    """A machine whose state folder is `tmp_path`/spark-llm, the oracle's BASE here, with Docker and git."""
    m = machine({"SPARK_LLM_HOME": str(base(tmp_path)), "PATH": "/usr/bin", **(env or {})}, dry_run=dry_run,
                which={"docker": "/usr/bin/docker", "git": "/usr/bin/git"})  # fmt: skip
    mkdir(m, base(tmp_path) / "logs")
    return m


def mkdir(m: Machine, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    m.files.add_dir(path)


def symlink(m: Machine, link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, link)
    m.files.add_symlink(link, target)


def install_weights(m: Machine, tmp_path: Path) -> None:
    put(m, model_dir(tmp_path) / "model.safetensors.index.json", '{"weight_map": {}}')


def install_kit(m: Machine, tmp_path: Path, recipe: str = RECIPE) -> None:
    """The recipe checked out (its recipe.yaml), the link run.sh reads the model through and the kit's cache."""
    mkdir(m, vm_dir(tmp_path) / "recipe" / ".git")
    put(m, vm_dir(tmp_path) / "recipe" / "recipe.yaml", recipe)
    symlink(m, model_link(tmp_path), model_dir(tmp_path))
    mkdir(m, vm_dir(tmp_path) / "cache")


def engine(m: Machine) -> VllmMyllmbox:
    found = app.engine_class(SPEC)(m.ctx, SPEC)
    assert isinstance(found, VllmMyllmbox)
    return found


def oracle_env(tmp_path: Path, env: dict[str, str] | None = None) -> dict[str, str]:
    return {"SPARK_LLM_HOME": str(base(tmp_path)), "ENVLINES": ENVLINES, **(env or {})}


def answer_ref(m: Machine, tmp_path: Path, head: str | None) -> None:
    rev_parse = ["git", "-C", str(vm_dir(tmp_path) / "recipe"), "rev-parse", "HEAD"]
    m.commands.answer(rev_parse, "" if head is None else f"{head}\n", returncode=128 if head is None else 0)


def answer_image(m: Machine, present: bool) -> None:
    m.commands.answer(["docker", "image", "inspect", IMAGE], returncode=0 if present else 1)


def answer_image_env(m: Machine, present: bool = True) -> None:
    inspect = ["docker", "image", "inspect", "-f", ENV_FORMAT, IMAGE]
    m.commands.answer(inspect, ENVLINES if present else "[]\n", returncode=0 if present else 1)


def test_the_engine_is_found_by_its_folder() -> None:
    assert app.engine_class(SPEC) is VllmMyllmbox
    assert (BUILD.model, BUILD.engine) == ("flashnext-abl", "vllm-myllmbox")


def test_its_folders_image_and_container_are_the_oracles(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    found = engine(m)
    [(_, link), (_, folder)] = oracle_calls([call("vm_link", BUILD.model), 'printf %s "$VM_DIR"'], oracle_env(tmp_path))

    assert (str(found.link(BUILD)), str(found.folder)) == (link, folder) == (str(model_link(tmp_path)),
                                                                             str(vm_dir(tmp_path)))  # fmt: skip
    assert found.recipe_copy_path(BUILD) == recipe_copy(tmp_path) and found.log(BUILD) == run_log(tmp_path)
    assert found.container_name(BUILD) == NAME == "qwen38-flash-next"  # run.sh names its container itself (1549)
    assert found.owned_dirs() == [vm_dir(tmp_path)]  # status's du (1641)
    assert found.weight_dirs() == [vm_dir(tmp_path) / "models", vm_dir(tmp_path) / "cache"]  # cleanup weights (1850)
    assert found.images() == {IMAGE: "pulled"}  # cleanup containers (1847)
    assert (found.identities(), found.status_lines(), found.model_args(BUILD)) == ([], [], [])


# ---------------------------------------------------------------- the CTX and BIND checks (1534-1537)

CHECKS = (
    '[[ "$CTX" =~ ^[0-9]+$ ]] && [ "$CTX" -le "$VM_MAX_CTX" ] || '
    'die "CTX=$CTX: vllm-myllmbox serves at most the model\'s native $VM_MAX_CTX tokens here"\n'
    '[ "$BIND" = 0.0.0.0 ] || '
    'die "vllm-myllmbox: the kit\'s run.sh publishes its port on every interface, so it cannot honor BIND=$BIND"'
)


def check_like_the_oracle(env: dict[str, str], tmp_path: Path) -> None:
    m = home_machine(tmp_path, env)
    [(status, oracle)] = oracle_calls([CHECKS], env)
    assert all(line.strip() in oracle_function("start_model") for line in CHECKS.replace(" || ", " ||\n").split("\n"))

    if status == 0:
        assert engine(m).context(BUILD) == m.ctx.settings.ctx
    else:
        with pytest.raises(SparkLlmError) as raised:
            engine(m).context(BUILD)
        assert f"error: {raised.value}" == oracle


@pytest.mark.parametrize("ctx", ["262144", "131072", "0", "262145", "1048577", "abc", "", "1e5", "٣"])
def test_context_is_the_oracles_check(ctx: str, tmp_path: Path) -> None:
    check_like_the_oracle({"CTX": ctx}, tmp_path)


@pytest.mark.parametrize("bind", ["0.0.0.0", "127.0.0.1", "192.168.1.5"])
@pytest.mark.parametrize("ctx", ["262144", "abc"])
def test_bind_must_be_all_interfaces(bind: str, ctx: str, tmp_path: Path) -> None:
    # run.sh publishes the port on every interface: any other BIND is refused, after the CTX check (1536)
    check_like_the_oracle({"BIND": bind, "CTX": ctx}, tmp_path)


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_a_start_with_another_bind_is_refused_before_docker_is_asked(dry_run: bool, tmp_path: Path) -> None:
    m = home_machine(tmp_path, {"BIND": "127.0.0.1"}, dry_run=dry_run)

    with pytest.raises(SparkLlmError) as raised:
        app.lifecycle(m.ctx).start(BUILD.model, "vllm-myllmbox")

    assert str(raised.value) == (
        "vllm-myllmbox: the kit's run.sh publishes its port on every interface, so it cannot honor BIND=127.0.0.1"
    )
    assert m.commands.calls == [] and m.console.lines == []


# ---------------------------------------------------------------- missing

# GNU readlink -f (the Spark's coreutils 9.4) and macOS's differ on a path whose last part is missing (GNU prints it,
# macOS nothing) and on a dangling link (macOS prints part of its target): the states compared with the oracle here
# leave out the ones where the verdicts would differ. test_readlink_f_is_gnus has GNU's own answers.
WEIGHTS = ("complete", "partial", "none")  # the index; a folder without it; no models/ folder at all
LINKS = ("linked", "absent", "other", "no-models-dir", "dangling-deep")


def lay_out(m: Machine, tmp_path: Path, weights: str, link: str) -> None:
    if weights == "complete":
        install_weights(m, tmp_path)
    elif weights == "partial":
        put(m, model_dir(tmp_path) / "config.json", "{}")
    if link == "no-models-dir":
        return
    mkdir(m, vm_dir(tmp_path) / "models")
    if link == "linked":
        symlink(m, model_link(tmp_path), model_dir(tmp_path))
    elif link == "other":
        mkdir(m, base(tmp_path) / "elsewhere")
        symlink(m, model_link(tmp_path), base(tmp_path) / "elsewhere")
    elif link == "dangling-deep":
        symlink(m, model_link(tmp_path), base(tmp_path) / "gone" / "model")


def gnu_and_macos_agree(weights: str, link: str) -> bool:
    return not (weights == "none" and link in ("absent", "linked", "dangling-deep"))


@pytest.mark.parametrize(
    ("weights", "link"),
    [(w, link) for w in WEIGHTS for link in LINKS if gnu_and_macos_agree(w, link)],
)
def test_missing_is_missing_for(weights: str, link: str, tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    lay_out(m, tmp_path, weights, link)
    answer_ref(m, tmp_path, REF)
    answer_image(m, True)
    [(status, oracle)] = oracle_calls(
        [call("missing_for", BUILD.model, "vllm-myllmbox")], oracle_env(tmp_path, {"HEAD": REF}), prelude=PRELUDE
    )

    assert status == 0
    assert engine(m).missing(BUILD) == ([] if oracle == "" else oracle.split("\n"))
    assert m.commands.unused() == []


@pytest.mark.parametrize("image", [True, False], ids=["image", "no-image"])
@pytest.mark.parametrize("head", [REF, "0" * 40, None], ids=["at-ref", "other-ref", "no-checkout"])
def test_missing_names_the_recipe_and_the_image(head: str | None, image: bool, tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    lay_out(m, tmp_path, "complete", "linked")
    answer_ref(m, tmp_path, head)
    answer_image(m, image)
    facts = {"HEAD": head or "", "HAVE_IMAGE": str(int(image))}
    [(status, oracle)] = oracle_calls(
        [call("missing_for", BUILD.model, "vllm-myllmbox")], oracle_env(tmp_path, facts), prelude=PRELUDE
    )

    assert status == 0
    assert engine(m).missing(BUILD) == ([] if oracle == "" else oracle.split("\n"))
    assert m.commands.unused() == []


PARTIAL = {
    "none": [],
    "hf-download": [".cache/huggingface/download/model-00001-of-00012.safetensors.incomplete"],
    "hidden": [".cache/huggingface/download/.x.incomplete"],
    "a-folder": [".cache/huggingface/y.incomplete/"],
    "lock-only": [".cache/huggingface/download/model.lock"],
    "outside-cache": ["z.incomplete"],
    # <model>/.cache is a link to the folder that holds a partial file (`@` names the link's target, from the model's
    # folder): find does not follow it (Task 17 review, F1: the link led to another folder, so the state could not fail)
    "cache-is-a-link": ["@../partial/.cache", "../partial/.cache/a.incomplete"],
}


@pytest.mark.parametrize("state", list(PARTIAL))
def test_partial_download_reported(state: str, tmp_path: Path) -> None:
    # vm_incomplete (1178): a `*.incomplete` anywhere under <model>/.cache (a hidden name or a folder too, a link to a
    # folder never followed, find's default) means `hf download` stopped part way: run.sh would download the rest
    m = home_machine(tmp_path)
    lay_out(m, tmp_path, "complete", "linked")
    folder = model_dir(tmp_path)
    for entry in PARTIAL[state]:
        if entry.startswith("@"):  # .cache is a link to a folder, which the next entry puts a partial file in
            target = (folder / entry[1:]).resolve()
            mkdir(m, target)
            symlink(m, folder / ".cache", target)
        elif entry.endswith("/"):
            mkdir(m, folder / entry)
        else:
            put(m, (folder / entry).resolve() if entry.startswith("..") else folder / entry, b"part")
    answer_ref(m, tmp_path, REF)
    answer_image(m, True)
    [(status, oracle)] = oracle_calls(
        [call("missing_for", BUILD.model, "vllm-myllmbox")], oracle_env(tmp_path, {"HEAD": REF}), prelude=PRELUDE
    )

    reported = state in ("hf-download", "hidden", "a-folder")
    assert status == 0
    assert engine(m).missing(BUILD) == ([] if oracle == "" else oracle.split("\n"))
    assert oracle == (f"a complete download (partial files in {folder}/.cache)" if reported else "")


# GNU readlink -f as coreutils 9.4 answers on the Spark (checked there on a scratch tree, Task 17 report): every part
# but the last must be there, links followed, `.` and `..` as the kernel takes them; None where it prints nothing.
READLINK_F = {
    "a/b": "a/b",
    "a/missing": "a/missing",
    "a/missing/x": None,
    "a/missing/..": None,
    "a/missing/../b": None,
    "a/file/x": None,
    "a/file": "a/file",
    "good": "a/b",
    "dangling": "a/missing",
    "dangling-deep": None,
    "loop1": None,
    "abs/b": "a/b",
    "abs/missing": "a/missing",
    "abs/missing/y": None,
    "a/rel": "a/b",
    "a/./b": "a/b",
    "a//b": "a/b",
    "nope/x/..": None,
    "a/b/../file": "a/file",
    "good/../file": "a/file",  # `..` after the link is followed: physical
    "a/b/..": "a",
}


@pytest.mark.parametrize("path", list(READLINK_F))
def test_readlink_f_is_gnus(path: str) -> None:
    files, top = MemoryFiles(), Path("/t")
    files.add_dir(top / "a" / "b")
    files.add_file(top / "a" / "file")
    for link, target in {"good": "a/b", "dangling": "a/missing", "dangling-deep": "nowhere/x", "loop1": "loop2",
                         "loop2": "loop1", "abs": str(top / "a"), "a/rel": "b"}.items():  # fmt: skip
        files.add_symlink(top / link, Path(target))
    want = READLINK_F[path]

    assert readlink_f(files, Path(f"{top}/{path}")) == ("" if want is None else str(top / want))


def test_a_cache_folder_find_cannot_read_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # find reports a folder it cannot list on stderr (dropped) and goes on with the rest
    m = home_machine(tmp_path)
    lay_out(m, tmp_path, "complete", "linked")
    cache = model_dir(tmp_path) / ".cache"
    for folder, name in (("locked", "a.incomplete"), ("open", "b.lock")):
        put(m, cache / folder / name, b"part")
    (cache / "locked").chmod(0o000)
    unreadable = cache / "locked"
    listing = m.files.iterdir

    def iterdir(directory: Path) -> list[Path]:
        if directory == unreadable:
            raise PermissionError(13, "Permission denied", str(directory))
        return listing(directory)

    monkeypatch.setattr(m.files, "iterdir", iterdir)
    answer_ref(m, tmp_path, REF)
    answer_image(m, True)
    try:
        [(status, oracle)] = oracle_calls(
            [call("missing_for", BUILD.model, "vllm-myllmbox")], oracle_env(tmp_path, {"HEAD": REF}), prelude=PRELUDE
        )
    finally:
        (cache / "locked").chmod(0o755)

    assert (status, oracle) == (0, "")
    assert engine(m).missing(BUILD) == []


def test_a_link_that_grows_without_end_resolves_to_nothing() -> None:
    # `x -> x/y`: GNU readlink -f never returns there (it grows the path until it runs out of memory; seen on the
    # Spark); this stops after 40 links, as the kernel's own resolution does, and prints nothing
    files = MemoryFiles()
    files.add_symlink(Path("/t/x"), Path("x/y"))

    assert readlink_f(files, Path("/t/x")) == ""


# ---------------------------------------------------------------- install

INSTALL_STATES = {
    "fresh": {},
    "cloned-elsewhere": {"git": True, "head": "0" * 40},
    "recipe": {"git": True, "head": REF},
    "pulled": {"git": True, "head": REF, "image": True},
    "installed": {"git": True, "head": REF, "image": True, "kit": True},
}


def install_state(m: Machine, tmp_path: Path, facts: dict[str, object]) -> dict[str, str]:
    install_weights(m, tmp_path)
    if facts.get("git"):
        mkdir(m, vm_dir(tmp_path) / "recipe" / ".git")
    if facts.get("kit"):
        install_kit(m, tmp_path)
    head = facts.get("head")
    answer_ref(m, tmp_path, head if isinstance(head, str) else None)
    answer_image(m, bool(facts.get("image")))
    return {"HEAD": head if isinstance(head, str) else "", "HAVE_IMAGE": str(int(bool(facts.get("image"))))}


@pytest.mark.parametrize("state", list(INSTALL_STATES))
def test_dry_run_install_is_the_oracles(state: str, tmp_path: Path) -> None:
    # vm_install under --dry-run (1180-1191): the checkout's say and `+ git ...` lines, the image's say or `+ docker
    # pull`, then `+ mkdir -p` and `+ ln -sfn`
    m = home_machine(tmp_path, dry_run=True)
    facts = install_state(m, tmp_path, INSTALL_STATES[state])

    engine(m).install(BUILD)
    [(status, oracle)] = oracle_calls(
        [f"DRY=1; {call('vm_install', BUILD.model)}"], oracle_env(tmp_path, facts), prelude=PRELUDE
    )

    assert status == 0
    assert rendered(m.console.lines) == oracle
    assert m.commands.runs == [] and m.commands.unused() == []


@pytest.mark.parametrize("state", ["fresh", "installed"])
def test_a_real_install_is_the_oracles(state: str, tmp_path: Path) -> None:
    # The same steps run: the clone, fetch and checkout (a fresh home), the pull, the kit's folders and the model link
    # (`ln -sfn`, replacing one already there); the oracle's mkdir and ln run for real on its tree
    m = home_machine(tmp_path)
    facts = install_state(m, tmp_path, INSTALL_STATES[state])
    folder, link = model_dir(tmp_path), model_link(tmp_path)
    made = ["mkdir", "-p", str(vm_dir(tmp_path) / "models"), str(vm_dir(tmp_path) / "cache")]
    m.commands.run_returns(made, 0, effect=lambda: m.files.mkdir(vm_dir(tmp_path) / "models"))
    m.commands.run_returns(
        ["ln", "-sfn", str(folder), str(link)], 0, effect=lambda: (m.files.remove(link), m.files.symlink(folder, link))
    )

    engine(m).install(BUILD)
    [(status, oracle)] = oracle_calls([call("vm_install", BUILD.model)], oracle_env(tmp_path, facts), prelude=PRELUDE)

    assert status == 0
    assert rendered(m.console.lines) == oracle
    git = vm_dir(tmp_path) / "recipe"
    fetch = [
        ["git", "clone", "-q", REPO, str(git)], ["git", "-C", str(git), "fetch", "-q", "origin"],
        ["git", "-C", str(git), "-c", "advice.detachedHead=false", "checkout", "-q", "--force", REF],
        ["docker", "pull", IMAGE],
    ]  # fmt: skip
    linked = ["ln", "-sfn", str(folder), str(link)]
    assert [c.argv for c in m.commands.runs] == [*(fetch if state == "fresh" else []), made, linked]
    assert os.readlink(link) == str(folder) and m.files.readlink(link) == folder
    assert m.commands.unused() == []


# ---------------------------------------------------------------- the recipe copy (vm_recipe 1193-1221)

RECIPES = {
    "kit": RECIPE,
    "crlf": RECIPE.replace("\n", "\r\n"),  # python3's open() reads it with universal newlines
    "no-final-newline": RECIPE.rstrip("\n"),
    "unicode": RECIPE + "  # für die Küche: 26 GB\n",
    "two-model-lines": RECIPE.replace("model:\n", "model:\n  model: other/model\n"),  # only the pinned one changes
}


@pytest.mark.parametrize("envlines", [ENVLINES, "PATH=/usr/bin\n"], ids=["pythonpath", "no-pythonpath"])
@pytest.mark.parametrize("env", [{}, {"CTX": "131072", "PORT": "8100"}], ids=["default", "ctx-port"])
@pytest.mark.parametrize("recipe", list(RECIPES))
def test_the_recipe_copy_is_the_oracles(recipe: str, env: dict[str, str], envlines: str, tmp_path: Path) -> None:
    m = home_machine(tmp_path, env)
    install_kit(m, tmp_path, RECIPES[recipe])
    m.commands.answer(["docker", "image", "inspect", "-f", ENV_FORMAT, IMAGE], envlines)
    oracle_copy = tmp_path / "oracle.yaml"

    text = engine(m).recipe_copy(BUILD, m.ctx.settings.ctx)
    [(status, _)] = oracle_calls(
        [call("vm_recipe", BUILD.model, str(oracle_copy))], oracle_env(tmp_path, {**env, "ENVLINES": envlines}),
        prelude=PRELUDE,
    )  # fmt: skip

    assert status == 0
    assert text.encode() == oracle_copy.read_bytes()
    assert f"  middleware: {vllm.MIDDLEWARE}\n" in text and "hf-overrides" not in text
    assert m.commands.unused() == []


def test_the_recipe_model_line_is_the_builds_option() -> None:
    # vm_recipe's model line (1212) is the recipe's own line for the model the kit was made for, a fact of this build
    # (engine map 4.2: a build option), which the engine reads from it and so names no model
    line = BUILD.options["recipe_model_line"]
    assert f'sub(r"{line}", f"  model: {{repo}}", "model")' in oracle_function("vm_recipe")
    assert [(o.type, o.required) for o in SPEC.options if o.name == "recipe_model_line"] == [("str", True)]


def test_the_copy_replaces_the_line_its_build_names(tmp_path: Path) -> None:
    other = BUILD.model_copy(update={"options": {**BUILD.options, "recipe_model_line": "  model: example/Kit-Model"}})
    m = home_machine(tmp_path)
    install_kit(m, tmp_path, RECIPE.replace("nvidia/Qwen3.8-Flash-Next-FP4-Local", "example/Kit-Model"))
    answer_image_env(m)
    answer_image_env(m)

    text = engine(m).recipe_copy(other, "262144")

    assert f"  model: {BUILD.repo}\n" in text and "Kit-Model" not in text
    with pytest.raises(RecipeError, match=r"^recipe.yaml: expected one line for model, found 0$"):
        engine(m).recipe_copy(BUILD, "262144")


BROKEN = {
    "no-image": (RECIPE.replace("  image: myllmbox/qwen38-flash-next-vllm:v5.4\n", ""), "image, found 0"),
    "two-ports": (RECIPE.replace("  port: 8000\n", "  port: 8000\n  port: 8001\n"), "port, found 2"),
    "other-model": (RECIPE.replace("nvidia/Qwen3.8-Flash-Next-FP4-Local", "nvidia/Other-Model"), "model, found 0"),
    "no-yarn": (RECIPE.replace("  hf-overrides: ", "  # hf-overrides: "), "hf-overrides, found 0"),
}


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize("broken", list(BROKEN))
def test_a_recipe_without_one_line_for_a_key_ends_the_start_as_the_oracle_does(
    broken: str, dry_run: bool, tmp_path: Path
) -> None:
    # vm_recipe's python3 exits `recipe.yaml: expected one line for <key>, found <n>` (1205): a real start then dies
    # `could not write <cfg> from the recipe` (1232); a dry run's preview pipeline fails under set -e and pipefail,
    # status 1, with no error line (engine map G13). Nothing is written.
    recipe, found = BROKEN[broken]
    m = home_machine(tmp_path, dry_run=dry_run)
    install_kit(m, tmp_path, recipe)
    answer_image_env(m)
    prepared = Prepared(m.ctx.settings.ctx, [])

    with pytest.raises(SparkLlmError) as raised:
        (engine(m).preview if dry_run else engine(m).launch)(BUILD, prepared)
    oracle = run_oracle_start(tmp_path, dry_run=dry_run)

    assert oracle.returncode == 1
    assert m.console.texts("warn") == [f"recipe.yaml: expected one line for {found}"]
    assert rendered([line for line in m.console.lines if line.kind != "warn"]) == oracle.stdout.rstrip("\n")
    if dry_run:
        assert isinstance(raised.value, CommandFailed) and (raised.value.returncode, raised.value.shown) == (1, True)
        assert oracle.stderr == f"recipe.yaml: expected one line for {found}\n"
    else:
        assert oracle.stderr == f"recipe.yaml: expected one line for {found}\nerror: {raised.value}\n"
        assert str(raised.value) == f"could not write {recipe_copy(tmp_path)} from the recipe"
    assert not recipe_copy(tmp_path).exists() and not m.files.exists(recipe_copy(tmp_path))
    assert m.commands.runs == []


def run_oracle_start(tmp_path: Path, *, dry_run: bool = False) -> subprocess.CompletedProcess[str]:
    """The oracle's vm_start run at the top level (so set -e and pipefail end it as they end the oracle)."""
    return run_oracle(f"{PRELUDE}\nDRY={int(dry_run)}\n{call('vm_start', BUILD.model)}", oracle_env(tmp_path))


def test_a_recipe_it_cannot_read_ends_a_real_start_without_a_traceback(tmp_path: Path) -> None:
    # the oracle's python3 prints its traceback, whose last line this is, then the same error (listed:
    # differences.toml, myllmbox-recipe-unreadable)
    m = home_machine(tmp_path)
    install_kit(m, tmp_path)
    m.files.remove(vm_dir(tmp_path) / "recipe" / "recipe.yaml")
    m.files.add_file(vm_dir(tmp_path) / "recipe" / "recipe.yaml", b"model:\n  \xff\n")
    answer_image_env(m)

    with pytest.raises(SparkLlmError, match=r"^could not write .*spark-llm-flashnext-abl\.yaml from the recipe$"):
        engine(m).launch(BUILD, Prepared("262144", []))
    assert m.console.texts("warn") == [
        "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 9: invalid start byte"
    ]
    answer_image_env(m)
    with pytest.raises(RecipeError):
        engine(m).recipe_copy(BUILD, "262144")


def test_a_copy_it_cannot_write_ends_a_real_start_without_a_traceback(tmp_path: Path) -> None:
    # python3's open(<copy>, "w") fails (a folder in its place): its traceback's last line, then the same error
    m = home_machine(tmp_path)
    install_kit(m, tmp_path)
    m.files.add_dir(recipe_copy(tmp_path))
    answer_image_env(m)

    with pytest.raises(SparkLlmError, match=r"^could not write .*spark-llm-flashnext-abl\.yaml from the recipe$"):
        engine(m).launch(BUILD, Prepared("262144", []))
    assert m.console.texts("warn") == [f"IsADirectoryError: [Errno 21] Is a directory: '{recipe_copy(tmp_path)}'"]
    assert m.commands.runs == []


# ---------------------------------------------------------------- the start, as a dry run prints it

START_ENVS = {
    "default": {},
    "ctx-port": {"CTX": "131072", "PORT": "8100"},
    "credentials": {"HF_TOKEN": "canary-hf", "CC": "canary-cc"},
}


@pytest.mark.parametrize("env", list(START_ENVS.values()), ids=list(START_ENVS))
@pytest.mark.parametrize("installed", [True, False], ids=["installed", "empty"])
def test_dry_run_start_is_the_oracles(installed: bool, env: dict[str, str], tmp_path: Path) -> None:
    # The whole dry run of a start (1521-1562): the missing verdict, stop_all's lines, then vm_start's own dry branch
    # (1226-1231): the say line, and the recipe's changed lines (the image's PYTHONPATH read for them), or the
    # recipe's absence
    m = home_machine(tmp_path, env, dry_run=True)
    if installed:
        install_weights(m, tmp_path)
        install_kit(m, tmp_path)
        answer_image_env(m)
    answer_ref(m, tmp_path, REF if installed else None)
    answer_image(m, installed)
    m.commands.answer(["docker", "info"])
    m.commands.answer(PS_ALL)
    m.commands.answer(PS_LABELED)

    app.lifecycle(m.ctx).start(BUILD.model, "vllm-myllmbox")
    facts = {"HEAD": REF if installed else "", "HAVE_IMAGE": str(int(installed))}
    [(status, oracle)] = oracle_calls(
        [f"DRY=1 && start_model {BUILD.model} vllm-myllmbox"], oracle_env(tmp_path, {**env, **facts}), prelude=PRELUDE
    )

    assert status == 0
    assert rendered(m.console.lines) == oracle
    assert ("    image: " + IMAGE in oracle) == installed
    assert not m.files.exists(base(tmp_path) / ".api_key") and not m.files.exists(recipe_copy(tmp_path))
    assert m.commands.runs == [] and m.commands.unused() == []


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_a_home_with_white_space_is_refused_after_stop_all(dry_run: bool, tmp_path: Path) -> None:
    # 1225, first in vm_start, in both modes: after stop_all, before anything else (run.sh splits its Docker flags on
    # white space). The serving model is stopped first, as in the oracle (G14).
    home = tmp_path / "spark llm"
    m = machine({"SPARK_LLM_HOME": str(home), "PATH": "/usr/bin"}, dry_run=dry_run,
                which={"docker": "/usr/bin/docker", "git": "/usr/bin/git"})  # fmt: skip
    m.files.add_file(home / "models" / BUILD.folder / "model.safetensors.index.json", "{}")
    m.files.add_symlink(home / "myllmbox" / "models" / BUILD.repo.rsplit("/", 1)[-1], home / "models" / BUILD.folder)
    m.files.add_file(home / ".api_key", f"sk-local-{secrets.token_hex(16)}\n", mode=0o600)
    m.commands.answer(["git", "-C", str(home / "myllmbox" / "recipe"), "rev-parse", "HEAD"], f"{REF}\n")
    answer_image(m, True)
    m.commands.answer(["docker", "info"])
    m.commands.answer(PS_ALL, "llm-old\n")
    m.commands.answer(PS_LABELED, "llm-old\n")

    with pytest.raises(SparkLlmError) as raised:
        app.lifecycle(m.ctx).start(BUILD.model, "vllm-myllmbox")

    assert str(raised.value) == (
        "vllm-myllmbox: SPARK_LLM_HOME must not contain whitespace (run.sh splits its Docker flags on it)"
    )
    assert m.console.texts("say") == ["Stopping llm-old"]
    assert [call.argv for call in m.commands.runs] == ([] if dry_run else [["docker", "rm", "-f", "llm-old"]])
    assert m.commands.unused() == []


@pytest.mark.parametrize(("lang", "refused"), [("en_US.UTF-8", True), ("C", False)], ids=["utf8", "c"])
def test_a_unicode_space_in_the_home_is_refused_in_a_utf8_locale_only(lang: str, refused: bool) -> None:
    # bash's [[:space:]] under the run's locale (Task 16 review, F2; the Spark's class: test_recipes.py)
    m = machine({"SPARK_LLM_HOME": "/srv/spark　llm", "LANG": lang}, dry_run=True)
    found = engine(m)

    if refused:
        with pytest.raises(SparkLlmError, match="must not contain whitespace"):
            found.preview(BUILD, Prepared("262144", []))
    else:
        found.preview(BUILD, Prepared("262144", []))
        assert m.console.texts("say")[-1] == "(the recipe is not fetched yet: --install first)"


# ---------------------------------------------------------------- a real start


def real_start_machine(
    tmp_path: Path, env: dict[str, str] | None = None, *, key: str | None = None
) -> tuple[Machine, str]:
    """A machine where the build is installed, a container of ours (llm-old) runs, and the new server answers with the
    key (`key`, else a generated one) on BIND:PORT; with the key, on disk too (the oracle's api_key reads it)."""
    m = home_machine(tmp_path, env)
    install_weights(m, tmp_path)
    install_kit(m, tmp_path)
    key = key or f"sk-local-{secrets.token_hex(16)}"
    (base(tmp_path) / ".api_key").write_text(f"{key}\n")  # on disk for the oracle; mode 600 for the package
    m.files.add_file(base(tmp_path) / ".api_key", f"{key}\n", mode=0o600)
    m.commands.answer(["docker", "info"])
    answer_ref(m, tmp_path, REF)
    answer_image(m, True)
    m.commands.answer(PS_ALL, "llm-old\n")
    m.commands.answer(PS_LABELED, "llm-old\n")
    answer_image_env(m)
    m.commands.answer(RUNNING, "true\n")
    m.commands.answer(["hostname", "-I"], "192.0.2.10 \n")
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:feed\n")
    answer_ref(m, tmp_path, REF)
    url = f"http://127.0.0.1:{(env or {}).get('PORT', '8000')}"
    m.http.answer("GET", f"{url}/v1/models", 200, '{"data": []}', key=key)
    m.http.answer("POST", f"{url}/v1/chat/completions", 200, "{}", key=key)
    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for sent in (None, serving.WRONG_KEY):
            m.http.answer("POST", f"{url}{route}", 401, key=sent)
    m.http.answer("GET", f"{url}/version", 200, '{"version":"0.32.0"}\n', key=key)
    return m, key


def run_sh_argv(tmp_path: Path) -> list[str]:
    return ["env", "-C", str(vm_dir(tmp_path) / "recipe"), "./run.sh", str(recipe_copy(tmp_path))]


@pytest.mark.parametrize("env", [{}, {"CTX": "131072", "PORT": "8100"}], ids=["default", "ctx-port"])
def test_the_build_from_the_model_file_drives_a_real_start(env: dict[str, str], tmp_path: Path) -> None:
    # The whole real start through the Lifecycle, on the build the model file declares: the middleware written before
    # stop_all (1546), the recipe copy after it (1232, G14), run.sh to its log with /dev/null on its stdin (1238), the
    # wait on qwen38-flash-next with /invocations among the routes that must refuse (1404, 1438), then write_active's
    # vllm-myllmbox keys (1596-1599)
    m, _ = real_start_machine(tmp_path, env)
    at_sweep: list[tuple[bool, bool]] = []
    auth = base(tmp_path) / "vllm-auth" / "spark_llm_auth.py"
    m.commands.run_returns(
        ["docker", "rm", "-f", "llm-old"], 0,
        effect=lambda: at_sweep.append((m.files.exists(auth), m.files.exists(recipe_copy(tmp_path)))),
    )  # fmt: skip
    m.commands.run_returns(run_sh_argv(tmp_path), 0, stdout="started\n", input_file=NULL)

    app.lifecycle(m.ctx).start(BUILD.model, "vllm-myllmbox")

    ctx, port = env.get("CTX", "262144"), env.get("PORT", "8000")
    rm, run_sh = m.commands.runs
    assert rm.argv == ["docker", "rm", "-f", "llm-old"] and at_sweep == [(True, False)]
    assert (run_sh.argv, run_sh.log, run_sh.input_file, run_sh.check) == (run_sh_argv(tmp_path), run_log(tmp_path),
                                                                           NULL, False)  # fmt: skip
    assert m.files.read_text(run_log(tmp_path)) == "started\n"
    copy = m.files.read_text(recipe_copy(tmp_path))
    assert f"  max-model-len: {ctx}\n" in copy and f"  port: {port}\n" in copy
    assert m.console.texts("say") == [
        "Stopping llm-old",
        f"Starting {BUILD.title} with myllmbox's run.sh ({ctx} ctx; its output: {run_log(tmp_path)}; a first boot "
        "also builds the table map, ~15 min)",
        serving.WAITING,
        "Auth check passed: requests without a valid key are refused (/v1/chat/completions /invocations and other "
        "inference paths)",
        f"Ready: http://192.0.2.10:{port}/v1  (model: {BUILD.served}, engine: vllm-myllmbox)",
    ]
    meta = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    assert (meta["engine"], meta["image"], meta["recipe_used"], meta["vllm_version"]) == (
        "vllm-myllmbox", IMAGE, str(recipe_copy(tmp_path)), "0.32.0"
    )  # fmt: skip
    assert m.http.unused() == [] and m.commands.unused() == []


@pytest.mark.parametrize("fails", [False, True], ids=["started", "failed"])
def test_a_real_vm_start_is_the_oracles(fails: bool, tmp_path: Path) -> None:
    # vm_start in a real run, the oracle's and the package's on the same tree: the recipe copy, the say line, `env -C
    # <recipe> ./run.sh <cfg>` to the log in the reduced environment (vf_env_keep, then VLLM_API_KEY: credentials, CC,
    # a stale VLLM_API_KEY and the lock's holder dropped); a failing run.sh: its log's last 30 lines, the container
    # removed (silently), `myllmbox's run.sh failed (see <log>)`
    m, key = real_start_machine(tmp_path, KEPT_AND_DROPPED)
    output = "pulling the image\nrun.sh: the server did not start\n"
    m.commands.run_returns(run_sh_argv(tmp_path), int(fails), stdout=output, input_file=NULL)
    m.commands.answer(["tail", "-30", str(run_log(tmp_path))], output)
    if fails:
        (base(tmp_path) / "run-fails").write_text("")
        m.commands.answer(LABEL_OF, "1\n")  # ours: the recipe copy gives it the label (test_a_failed_run_sh_...)
    package_copy = tmp_path / "package.yaml"

    raised: SparkLlmError | None = None
    try:
        engine(m).launch(BUILD, Prepared(m.ctx.settings.ctx, []))
    except SparkLlmError as error:
        raised = error
    package_copy.write_bytes(m.files.read_bytes(recipe_copy(tmp_path)))
    [(status, oracle)] = oracle_calls([call("vm_start", BUILD.model)], oracle_env(tmp_path, KEPT_AND_DROPPED),
                                      prelude=PRELUDE)  # fmt: skip

    assert status == int(fails) and (raised is None) == (not fails)
    error = [] if raised is None else [f"error: {raised}"]
    assert "\n".join([rendered(m.console.lines), *error]) == oracle
    assert package_copy.read_bytes() == recipe_copy(tmp_path).read_bytes()  # the oracle's, written on disk
    run_sh = m.commands.runs[0]
    assert run_sh.argv[1:] == (base(tmp_path) / "env-args").read_text().splitlines()
    kept = (base(tmp_path) / "env-names").read_text().split()
    assert run_sh.env is not None
    assert sorted(run_sh.env.names()) == sorted(name for name in kept if name in m.ctx.settings.env or
                                                name == vllm.KEY_VARIABLE)  # fmt: skip
    as_recipe_env = run_sh.env == recipe_env(m.ctx.settings.env, VLLM_API_KEY=key)
    assert as_recipe_env
    given = run_sh.env.as_dict()
    got, want = HiddenKey(given.pop(vllm.KEY_VARIABLE)), HiddenKey(key)
    assert got == want  # the key, not the caller's VLLM_API_KEY
    assert not {HELD_VARIABLE, "HF_TOKEN", "CC", "OPENAI_API_KEY"} & set(given)
    assert not any(key in word for word in run_sh.argv)
    removed = [call.argv for call in m.commands.runs[1:]]
    assert removed == ([["docker", "rm", "-f", NAME]] if fails else [])
    assert ((base(tmp_path) / "docker-rm").read_text() if fails else "") == (f"{NAME}\n" if fails else "")


@pytest.mark.parametrize(
    ("label", "returncode", "removed"),
    [("1\n", 0, True), ("\n", 0, False), ("0\n", 0, False), ("", 1, False)],
    ids=["ours", "no label", "another value", "no such container"],
)
def test_a_failed_run_sh_removes_the_kits_container_only_when_it_carries_our_label(
    label: str, returncode: int, removed: bool, tmp_path: Path
) -> None:
    # Checkpoint 4, F10: the container is named by the kit (qwen38-flash-next), so one the owner started by hand with
    # the kit's own run.sh has that name too; run.sh may have failed on exactly that conflict. The oracle removes it by
    # name (vm_start 1239); the package only when `docker inspect` finds our label on it, as the recipe copy sets it
    # (listed: differences.toml, myllmbox-container-label). The log's tail and the error are the same either way.
    m, _ = real_start_machine(tmp_path)
    output = "docker: Error response from daemon: Conflict. The container name is already in use\n"
    m.commands.run_returns(run_sh_argv(tmp_path), 125, stdout=output, input_file=NULL)
    m.commands.answer(["tail", "-30", str(run_log(tmp_path))], output)
    m.commands.answer(LABEL_OF, label, returncode=returncode)

    with pytest.raises(SparkLlmError) as raised:
        engine(m).launch(BUILD, Prepared(m.ctx.settings.ctx, []))

    assert str(raised.value) == f"myllmbox's run.sh failed (see {run_log(tmp_path)})"
    assert [run.argv for run in m.commands.runs[1:]] == ([["docker", "rm", "-f", NAME]] if removed else [])
    assert [query.argv for query in m.commands.queries][-2:] == [["tail", "-30", str(run_log(tmp_path))], LABEL_OF]


def test_run_sh_never_gets_the_lock_holder_while_the_run_holds_the_lock(tmp_path: Path) -> None:
    # A start through the CLI holds the benchmark lock: the programs that get the run's own environment get
    # SPARK_LLM_LOCK_HELD (docker rm here), run.sh's allow-listed environment never does (differences.toml,
    # lock-held-env, which tolerates the name only where the run's own environment reaches)
    m, _ = real_start_machine(tmp_path)
    m.commands.run_returns(run_sh_argv(tmp_path), 0, input_file=NULL)
    env = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(base(tmp_path)), "PATH": "/usr/bin"}

    def ports(settings: Settings) -> cli.Ports:
        return cli.Ports(m.commands, m.files, m.http, m.clock, m.console, m.processes)

    assert cli.main(["start", BUILD.model, "--engine", "vllm-myllmbox"], env=env, ports=ports) == 0
    rm, run_sh = m.commands.runs
    assert rm.argv == ["docker", "rm", "-f", "llm-old"]
    assert rm.env is not None and rm.env.as_dict()[HELD_VARIABLE] == str(os.getpid())
    assert run_sh.argv == run_sh_argv(tmp_path)
    assert run_sh.env is not None and HELD_VARIABLE not in run_sh.env.names()


def test_a_short_key_inside_the_recipe_copys_path_ends_the_start_with_status_0(tmp_path: Path) -> None:
    # The review's failing input (checkpoint 4, F2): a hand-made key file holding `test` and a state folder whose path
    # holds it too, so recipe_used holds the key's text. The oracle writes both files and exits 0; so does the package,
    # which scans values for a key of fewer than 16 characters only as a whole field (listed: differences.toml,
    # active-json-key-check).
    m, key = real_start_machine(tmp_path, key="test")
    m.commands.run_returns(run_sh_argv(tmp_path), 0, input_file=NULL)
    env = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(base(tmp_path)), "PATH": "/usr/bin"}

    def ports(settings: Settings) -> cli.Ports:
        return cli.Ports(m.commands, m.files, m.http, m.clock, m.console, m.processes)

    in_path = key in str(recipe_copy(tmp_path))  # the review's case: recipe_used holds the key's text
    assert in_path
    assert cli.main(["start", BUILD.model, "--engine", "vllm-myllmbox"], env=env, ports=ports) == 0
    meta = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    assert meta["recipe_used"] == str(recipe_copy(tmp_path))
    assert m.files.read_text(base(tmp_path) / ".active") == f"{BUILD.model} vllm-myllmbox 0.0.0.0\n"


# ---------------------------------------------------------------- liveness, the run configuration, the rest


@pytest.mark.parametrize("state", ["true", "false", ""], ids=["running", "exited", "gone"])
def test_check_alive_removes_a_container_that_is_gone(state: str, tmp_path: Path) -> None:
    # 1438-1439: running, else `docker logs --tail 60`, `docker rm -f` (silent), `container <c> exited (removed)`
    m = home_machine(tmp_path)
    m.commands.answer(RUNNING, f"{state}\n" if state else "", returncode=0 if state else 1)
    m.commands.answer(["docker", "logs", "--tail", "60", NAME], "loading\n", stderr="CUDA error")
    found = engine(m)

    if state == "true":
        found.check_alive(BUILD, Launch(NAME))
        return
    with pytest.raises(EngineExited) as raised:
        found.check_alive(BUILD, Launch(NAME))
    assert raised.value.message == f"container {NAME} exited (removed)"
    assert raised.value.show_tail is not None and raised.value.cleanup is not None
    raised.value.show_tail()
    raised.value.cleanup()
    assert m.console.lines == [ConsoleLine("out", "loading\nCUDA error")]
    assert [(call.argv, call.check) for call in m.commands.runs] == [(["docker", "rm", "-f", NAME], False)]


@pytest.mark.parametrize("version", ['{"version":"0.32.0"}', "", "not json"], ids=["json", "none", "text"])
@pytest.mark.parametrize("head", [REF, None], ids=["at-ref", "no-head"])
def test_active_json_is_write_actives(head: str | None, version: str, tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    key = f"sk-local-{secrets.token_hex(16)}"
    put(m, base(tmp_path) / ".api_key", f"{key}\n")
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:feed\n")
    answer_ref(m, tmp_path, head)
    m.http.answer("GET", "http://127.0.0.1:8000/version", 200 if version else 0, version, key=key)
    found = engine(m)
    prepared = Prepared(m.ctx.settings.ctx, [])
    oracle_state = tmp_path / "oracle-state"
    keys: list[str] = []

    def run_config() -> dict[str, str]:
        config = found.run_config(BUILD, prepared, Launch(NAME))
        keys.extend(config)
        return config

    ActiveState(m.ctx).write(BUILD, prepared.context, run_config)
    [(status, _)] = oracle_calls(
        [f"ACTIVE={oracle_state}/a; ACTIVE_META={oracle_state}/a.json; mkdir -p {oracle_state}; "
         f"write_active {BUILD.model} vllm-myllmbox {NAME}"],
        oracle_env(tmp_path, {"VERSION_BODY": version, "HEAD": head or ""}),
        prelude=PRELUDE,
    )  # fmt: skip

    assert status == 0
    package = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    oracle = json.loads((oracle_state / "a.json").read_text())
    assert package == oracle | {"started": package["started"]}
    assert keys == ["image", "image_id", "recipe", "recipe_ref", "recipe_head", "recipe_used", "vllm_version"]


def test_stop_leaves_it_to_the_shared_container_sweep(tmp_path: Path) -> None:
    m = home_machine(tmp_path)

    engine(m).stop()

    assert m.commands.calls == [] and m.console.lines == []


def test_prepare_writes_the_middleware_and_returns_what_it_was_given(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    prepared = Prepared("262144", [])

    assert engine(m).prepare(BUILD, prepared) is prepared
    assert m.files.read_text(base(tmp_path) / "vllm-auth" / "spark_llm_auth.py") == vllm.MODULE
    assert not m.files.exists(recipe_copy(tmp_path))  # written after stop_all, by the launch (G14)
