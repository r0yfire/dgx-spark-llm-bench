"""The world: what every stubbed command and the model server answer in one case, compiled for the stubs.

The answers come from three places, applied in this order (a later rule for the same key replaces an earlier one):
the machine's standing facts (`date`, `df`, `free`, `ss`, the host's address...), the scenario's facts (its images,
containers, free disk, whether pin checks pass) turned into exact argv answers, and the scenario's own `answers`.
A recorded scenario (scenario.load_recorded) has no synthetic machine facts: what the machine is (its disk, memory,
ports, address, Docker's images and containers) is answered from its recording only, so a query step A did not record
is a harness error; the answers to what a tool does (a download, a container run or removal, a build, an engine's own
program) and the questions about what a run itself made (the container a start ran, the harness's dummies) stay the
world's own.
Answers that change the tree (an `hf download`, a `git clone`, a `tar -xzf`) carry effects: kits or entries that
stubs/helpers.py materializes, the same way on both sides.

The oracle's own names (images, repositories, pins, paths) are read out of the oracle by running its constants block
with the case's environment and SPARK_LLM_HOME={BASE}, so a path comes out with its placeholders.

Compiled form, per side (the stub reads it, stubs/stub.sh):
  world/world.sh          P_W (answers), P_R (real, unrecorded), P_RR (recorded, then real), P_H (HTTP) as bash
                          associative arrays: key -> answer id
  world/a/<id>/n, <i>.out, <i>.err, <i>.status, <i>.fx    an answer's responses (effects as JSON)
  world/h/<id>/n, <i>.status, <i>.body                    an HTTP answer's responses

Every argv, folder and stdin in a rule is written as the stub sees it: normalized (trace.Tokens: the side's folders,
the world's instant as {TS}, the host's address as {HOSTIP}); a response's text and effects use real values.

A key is the argv (normalized, elements joined by \\x1f), then \\x1e and `=` (exact) or `*` (a prefix), then
\\x1d, the working folder or `*`, \\x1d, and stdin or `*` (`none`, `terminal`, `pipe` (for a real program: any
pipe), `data:<text>`, `file:<path>`).
"""

import functools
import json
import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from spark_llm.registry import ImagePin, Registry
from tests.parity import materialize
from tests.parity import scenario as scenarios

if TYPE_CHECKING:
    from tests.parity.cases import Case

ORACLE = materialize.ORACLE_DIR / "spark-llm.sh"
ARGS_MARKER = "\n# ---------------------------------------------------------------- args\n"
SYSTEM_PATH = "/usr/local/bin:/usr/bin:/bin"

# The names of the oracle's variables and functions the world is built from.
_FACT_VARIABLES = (
    "PORT",
    "BIND",
    "CTX",
    "VLLM_IMAGE",
    "LLAMA_IMAGE",
    "CYBENCH_IMAGE",
    "CYBENCH_DIR",
    "VLLM_SPEC",
    "PS_REPO",
    "PS_REF",
    "PS_DIR",
    "PS_DATA",
    "PS_STORE",
    "PS_CUDA_WHEELS",
    "PS_DRAFTER_SET",
    "PS_DRAFTER",
    "PS_PROJECTION_FILE",
    "ST_REPO",
    "ST_TAG",
    "ST_REF",
    "ST_ENGINE_VERSION",
    "ST_PKG",
    "ST_PKG_SHA256",
    "ST_DIR",
    "ST_SRC",
    "TF_VERSION",
    "TF_DIR",
    "TF_SHA256",
    "VG_VERSION",
    "VG_DIR",
    "VG_TARBALL",
    "VG_SHA256",
    "VG_PORT",
    "VF_REPO",
    "VF_REF",
    "VF_BASE",
    "VF_IMAGE",
    "VF_DIR",
    "VF_HF",
    "VM_REPO",
    "VM_REF",
    "VM_IMAGE",
    "VM_DIR",
    "VM_NAME",
    "SG_IMAGE",
    "SG_PORT",
    "DRAFTER_27B_REPO",
    "KEYFILE",
    "ST_ENGRAM",
)
_FACT_CALLS = {
    "tf_bin": "tf_bin",
    "vg_bin": "vg_bin",
    "st_exe": "st_exe",
    "st_py": "st_py",
    "ps_py": "ps_py",
    "st_shared": "st_shared",
    "drafter_27b": "drafter_27b",
    "files_deepseek41": "st_files deepseek41",
    "files_deepseek41-abl": "st_files deepseek41-abl",
    "files_shared": "st_files shared",
    "models": 'printf "%s\\n" "${MODELS[@]}"',
}
DEFAULT_HEAD = "1111111111111111111111111111111111111111"  # a fresh clone's head, before the pinned checkout
# The image ID of each image pinned by digest, by the pinned reference: a recorded machine whose tag has this ID holds
# the pinned image (_pinned_images). Task 24 read them on the Spark (2026-12-06: `docker image inspect` of the tag
# showed the ID, and the pinned digest in its RepoDigests); Task 31's bumps were read from the registry (2026-12-21:
# the config digest of the linux/arm64 manifest the pinned list names, which is the image ID once pulled), to confirm
# on the Spark. A pin bumped to another digest needs its new ID here.
PINNED_IMAGE_IDS = {
    "ghcr.io/aeon-7/aeon-vllm-ultimate@sha256:b6fefb133ea668ced7fdd276c5950cb0da07722870d95e53a2941d1540a9b95e": (
        "sha256:5faa3addad04459a19698fbf3d5c87f1a8fcf99575858fe3b3a65c7cc7b50dda"
    ),
    "ghcr.io/ggml-org/llama.cpp@sha256:f4b9556dc65799acd91910861741a37d40edc8bff6a386fd5805f5a814f9a772": (
        "sha256:aead7ed1533a674571df698f32b696bb5ce23407c0815ac776337d982a2a83ab"
    ),
}
# The pins bumped after the Spark was recorded (Task 31), by the new reference: the image ID the recorded tag holds,
# the one the pin was bumped from (Task 24's reading). A recorded machine answers the bumped reference as that tag:
# the package's machine is the oracle's at the package's pins (bumps.py), as the oracle keeps the tag. An entry goes
# when the Spark is recorded again with the tag on the pinned image.
BUMPED_IMAGE_IDS = {
    "ghcr.io/aeon-7/aeon-vllm-ultimate@sha256:b6fefb133ea668ced7fdd276c5950cb0da07722870d95e53a2941d1540a9b95e": (
        "sha256:b29f305f229f36b78c5462b13dd1fdaa6fcd75f361a2f8638156005817c9f2ee"
    ),
    "ghcr.io/ggml-org/llama.cpp@sha256:f4b9556dc65799acd91910861741a37d40edc8bff6a386fd5805f5a814f9a772": (
        "sha256:653a34fc18745504a7a08c3fd204cef385aa4965127f785bc3bf30963a8c7993"
    ),
}


@functools.cache
def _definitions() -> str:
    text = ORACLE.read_text()
    return text[: text.index(ARGS_MARKER)]


@functools.cache
def _facts(settings: tuple[tuple[str, str], ...]) -> dict[str, str]:
    script = [_definitions()]
    for name in _FACT_VARIABLES:
        script.append(f'printf "%s\\0%s\\0" {name} "${{{name}}}"')
    for name, call in _FACT_CALLS.items():
        script.append(f'printf "%s\\0%s\\0" {name} "$({call})"')
    env = {"PATH": SYSTEM_PATH, "HOME": "{HOME}", "SPARK_LLM_HOME": "{BASE}", "LC_ALL": "C", **dict(settings)}
    # From a file: the definitions are longer than one argument may be (MAX_ARG_STRLEN), and they read BASH_SOURCE.
    with tempfile.TemporaryDirectory(prefix="spark-llm-facts-") as folder:
        path = Path(folder) / "facts.sh"
        path.write_text("\n".join(script) + "\n")
        done = subprocess.run(["bash", str(path)], env=env, capture_output=True, timeout=60, cwd=folder)
    if done.returncode != 0:
        raise RuntimeError(f"could not read the oracle's facts: {done.stderr.decode(errors='replace')}")
    parts = done.stdout.decode().split("\0")
    return {parts[i]: parts[i + 1] for i in range(0, len(parts) - 1, 2)}


AIDER = materialize.ORACLE_DIR / "aider-polyglot.sh"
AIDER_PARSER = '\ncase "${1:-}" in\n'
_AIDER_VARIABLES = (
    "AIDER_REPO",
    "AIDER_REF",
    "POLYGLOT_REPO",
    "POLYGLOT_REF",
    "WORK",
    "AIDER_DIR",
    "EXERCISES",
    "IMAGE",
)


@functools.cache
def aider_facts() -> dict[str, str]:
    """aider-polyglot.sh's constants, its paths with {BASE}."""
    text = AIDER.read_text()
    script = [text[: text.rindex(AIDER_PARSER)]]
    script += [f'printf "%s\\0%s\\0" {name} "${{{name}}}"' for name in _AIDER_VARIABLES]
    env = {"PATH": SYSTEM_PATH, "HOME": "{HOME}", "SPARK_LLM_HOME": "{BASE}", "LC_ALL": "C"}
    with tempfile.TemporaryDirectory(prefix="spark-llm-facts-") as folder:
        path = Path(folder) / "facts.sh"
        path.write_text("\n".join(script) + "\n")
        done = subprocess.run(["bash", str(path)], env=env, capture_output=True, timeout=60, cwd=folder)
    if done.returncode != 0:
        raise RuntimeError(f"could not read aider-polyglot.sh's facts: {done.stderr.decode(errors='replace')}")
    parts = done.stdout.decode().split("\0")
    return {parts[i]: parts[i + 1] for i in range(0, len(parts) - 1, 2)}


def oracle_facts(env: Mapping[str, str]) -> dict[str, str]:
    """The oracle's constants under `env` (the case's settings), its paths written with {BASE} and {HOME}."""
    keep = tuple(sorted((k, v) for k, v in env.items() if k not in ("PATH", "HOME", "SPARK_LLM_HOME", "LANG")))
    return _facts(keep)


@dataclass(frozen=True)
class Build:
    model: str
    engine: str
    title: str
    repo: str
    revision: str
    include: str
    folder: str
    served: str


def builds(facts: Mapping[str, str]) -> list[Build]:
    found = []
    for row in facts["models"].splitlines():
        model, engine, title, spec, include, folder, served = row.split("|")
        repo, _, revision = spec.partition("@")
        found.append(Build(model, engine, title, repo, revision, include, folder, served))
    return found


def first_gguf(build: Build) -> str:
    """first_gguf of the build's weights kit: its first GGUF, never a draft model or an image projector."""
    paths = sorted(
        str(entry["path"])
        for entry in kit_entries(f"weights-{build.folder}")
        if str(entry["path"]).endswith(".gguf")
        and "mtp-draft" not in str(entry["path"]).lower()
        and not str(entry["path"]).rsplit("/", 1)[-1].lower().startswith("mmproj")
    )
    return paths[0]


def pinned_files(facts: Mapping[str, str], which: str) -> list[tuple[str, int, str]]:
    """st_files: (SHA-256, size, name) of a DeepSeek set or of the shared files."""
    return [
        (sha, int(size), name)
        for sha, size, name in (line.split(" ", 2) for line in facts[f"files_{which}"].splitlines())
    ]


# ---------------------------------------------------------------- rules


@dataclass
class Response:
    stdout: str = ""
    stderr: str = ""
    status: int = 0
    create: list[dict[str, object]] = field(default_factory=list)
    remove: list[str] = field(default_factory=list)


@dataclass
class Rule:
    table: str  # W: answered, R: real and unrecorded, RR: recorded, then real
    argv: tuple[str, ...]
    exact: bool
    cwd: str | None
    stdin: str | None
    responses: list[Response]

    def key(self) -> str:
        return (
            "\x1f".join(self.argv)
            + ("\x1e=" if self.exact else "\x1e*")
            + "\x1d"
            + (self.cwd or "*")
            + "\x1d"
            + (self.stdin or "*")
        )


def hash_text(text: str) -> int:
    """A stable number for a text (Python's hash() changes from run to run)."""
    return int.from_bytes(text.encode()[:32].ljust(32, b"0"), "big")


def kit_entries(*names: str) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for name in names:
        found += [entry.model_dump(exclude_none=True) for entry in scenarios.kits()[name].tree]
    return found


class World:
    def __init__(self) -> None:
        self.rules: dict[tuple[str, str], Rule] = {}
        self.http: dict[str, list[tuple[int, str]]] = {}

    def add(
        self,
        argv: Sequence[str] | None = None,
        *,
        prefix: Sequence[str] | None = None,
        cwd: str | None = None,
        stdin: str | None = None,
        responses: Sequence[Response] | None = None,
        table: str = "W",
        **one: object,
    ) -> None:
        """An answer for `argv` (exact) or `prefix`; `one` are the fields of a single Response."""
        if (argv is None) == (prefix is None):
            raise ValueError("an answer has an argv or a prefix")
        found = list(responses) if responses is not None else [Response(**one)]  # type: ignore[arg-type]
        rule = Rule(table, tuple(argv if argv is not None else prefix or ()), argv is not None, cwd, stdin, found)
        self.rules[(table, rule.key())] = rule

    def real(
        self,
        argv: Sequence[str] | None = None,
        *,
        prefix: Sequence[str] | None = None,
        stdin: str | None = None,
        recorded: bool = False,
    ) -> None:
        self.add(argv, prefix=prefix, stdin=stdin, table="RR" if recorded else "R", responses=[Response()])

    def answer_http(self, method: str, url: str, auth: str, responses: Sequence[tuple[int, str]]) -> None:
        self.http[f"{method} {url} {auth}"] = list(responses)


# ---------------------------------------------------------------- the world of one case


def _local(world: World, case: Case, facts: Mapping[str, str], scenario: scenarios.Scenario) -> None:
    """What every case answers the same: deterministic local programs, the world's clock, the harness's dummies."""
    world.real(prefix=["python3", "-"])
    world.real(prefix=["python3", "-c"])
    world.real(["sha256sum"], stdin="pipe")
    world.real(["sha256sum"], stdin="file:{REPO}/auth-proxy.py")
    world.real(prefix=["env"], recorded=True)
    world.real(prefix=["timeout"], recorded=True)
    world.add(["date", "+%Y-%m-%dT%H:%M:%S%z"], stdout=f"{scenarios.NOW}\n")
    world.add(["date", "+%Y%m%d-%H%M%S"], stdout=f"{scenarios.NOW_STAMP}\n")
    world.add(["date", "+%s"], stdout="1796292000\n")
    world.add(prefix=["pgrep", "-s"], status=1)
    world.add(prefix=["pkill"], status=0)


SYNTHETIC_HOST_NAME = "parity-host"  # a synthetic machine's name (only step A asks it, test_capture.py)


def _standing(world: World, case: Case, facts: Mapping[str, str], scenario: scenarios.Scenario) -> None:
    """What a synthetic machine is: its name and address, the disk, the memory, the ports."""
    world.add(["hostname"], stdout=f"{SYNTHETIC_HOST_NAME}\n")
    world.add(["hostname", "-I"], stdout=f"{scenarios.HOSTIP} 172.17.0.1 \n")
    world.add(
        ["ip", "-4", "route", "get", "1.1.1.1"],
        stdout=f"1.1.1.1 via 192.0.2.1 dev enP7s7 src {scenarios.HOSTIP} uid 1000 \n    cache \n",
    )
    world.add(prefix=["df", "-BG", "--output=avail"], stdout=f"Avail\n {scenario.free_gb}G\n")
    world.add(
        ["free", "-g"],
        stdout="               total        used        free      shared  buff/cache   available\n"
        "Mem:             119          12          80           0          28         107\n"
        "Swap:              0           0           0\n",
    )
    world.add(prefix=["ss", "-ltn"], stdout="State  Recv-Q Send-Q Local Address:Port Peer Address:Port Process\n")


def _docker(world: World, case: Case, facts: Mapping[str, str], scenario: scenarios.Scenario) -> None:
    """What a synthetic machine's Docker has: its images and containers."""
    if not scenario.docker:
        return
    images = scenarios.images(scenario)
    world.add(["docker", "info"], stdout="Server Version: 28.5.1\n")
    known = {facts[n] for n in ("VLLM_IMAGE", "LLAMA_IMAGE", "CYBENCH_IMAGE", "VF_IMAGE", "VM_IMAGE", "SG_IMAGE")}
    # The package names an image the oracle names by tag by its pinned digest (Task 24): Docker answers that reference
    # as it answers the tag when the image carries that digest (a kit lists the image under both names), and as a
    # missing image otherwise
    pinned = {pin.reference: pin.tag for pin in image_pins()}
    known |= {reference for reference, tag in pinned.items() if tag in known}
    for name in sorted(known | set(images)):
        image = images.get(name)
        inspect = ["docker", "image", "inspect"]
        if image is None:
            gone = Response(stdout="[]\n", stderr=f"Error response from daemon: No such image: {name}\n", status=1)
            world.add([*inspect, name], responses=[gone])
            for form in (
                "{{.Id}}",
                "{{range .Config.Env}}{{println .}}{{end}}",
                '{{index .Config.Labels "qwen38.base"}}',
            ):
                world.add([*inspect, "-f", form, name], responses=[gone])
            continue
        tag = pinned.get(name, name) if pinned.get(name) in images else name  # an image Docker knows by both names
        world.add([*inspect, name], stdout=f'[{{"Id": "{image.id}", "RepoTags": ["{tag}"]}}]\n')
        world.add([*inspect, "-f", "{{.Id}}", name], stdout=f"{image.id}\n")
        world.add(
            [*inspect, "-f", "{{range .Config.Env}}{{println .}}{{end}}", name],
            stdout="".join(f"{line}\n" for line in image.env) + "\n",
        )
        label = image.labels.get("qwen38.base", "<no value>")
        world.add([*inspect, "-f", '{{index .Config.Labels "qwen38.base"}}', name], stdout=f"{label}\n")
    world.add(prefix=["docker", "image", "inspect"], stderr="Error response from daemon: No such image\n", status=1)
    names = [c.name for c in scenario.containers]
    labeled = [c.name for c in scenario.containers if c.labels.get("spark-llm") == "1"]
    world.add(["docker", "ps", "-a", "--format", "{{.Names}}"], stdout="".join(f"{n}\n" for n in names))
    world.add(
        ["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"],
        stdout="".join(f"{n}\n" for n in labeled),
    )
    for container in scenario.containers:
        world.add(
            [
                "docker",
                "ps",
                "-a",
                "--filter",
                f"name=^/?{container.name}$",
                "--format",
                "  {{.Names}}  {{.Status}}  {{.Image}}",
            ],
            stdout=f"  {container.name}  {container.status}  {container.image}\n",
        )
    ids = [f"{abs(hash_text(c.name)):064x}"[:64] for c in scenario.containers]
    world.add(["docker", "ps", "-aq", "--no-trunc"], stdout="".join(f"{i}\n" for i in ids))


def _docker_effects(world: World, case: Case, facts: Mapping[str, str], scenario: scenarios.Scenario) -> None:
    """What Docker answers to what a tool does (removals, pulls, builds, runs) and about the containers a run made."""
    if not scenario.docker:
        return
    world.add(prefix=["docker", "inspect", "-f", '{{index .Config.Labels "spark-llm"}}'], stdout="\n")
    world.add(prefix=["docker", "rm", "-f"], status=0)
    world.add(prefix=["docker", "rmi"], status=0)
    world.add(prefix=["docker", "pull"], stdout="Status: Downloaded newer image\n")
    world.add(prefix=["docker", "build"], stdout="Successfully built\n")
    world.add(
        prefix=["docker", "network", "rm"],
        stderr="Error response from daemon: network shared_net not found\n",
        status=1,
    )
    world.add(prefix=["docker", "run"], stdout="c0ffee" * 10 + "c0ffee\n")
    world.add(prefix=["docker", "logs"], stdout="")
    world.add(prefix=["docker", "inspect", "--type", "container", "-f", "{{.State.Running}}"], stdout="true\n")
    world.add(
        prefix=["docker", "inspect", "--type", "container", "-f", "{{.State.Status}} {{.RestartCount}}"],
        stdout="running 0\n",
    )
    # the recipe's fp8 converter (vf_install), run once: it writes the hybrid snapshot's converted files
    world.add(
        prefix=["docker", "run", "--rm", "--name", "spark-llm-fp8convert"],
        stdout="converted\n",
        create=kit_entries("vf-converted"),
    )


def _clone(world: World, url: str, folder: str, head: str, *kits: str, args: Sequence[str] = ("-q",)) -> None:
    """`git clone` of `url` into `folder`: the checkout's files (its kits), at `head`."""
    entries = [e for e in kit_entries(*kits) if e["path"] != f"{folder}/.git/HEAD"]
    world.add(
        ["git", "clone", *args, url, folder], create=[*entries, {"path": f"{folder}/.git/HEAD", "content": f"{head}\n"}]
    )


def _checkout(world: World, argv: Sequence[str], folder: str, ref: str) -> None:
    world.add(list(argv), create=[{"path": f"{folder}/.git/HEAD", "content": f"{ref}\n"}])


@functools.cache
def cybench_commit() -> str:
    """The commit the package pins Cybench's checkout to (benchmarks/cybench/benchmark.toml)."""
    return Registry.load().benchmarks["cybench"].pins["commit"]


def _git(world: World, case: Case, facts: Mapping[str, str], scenario: scenarios.Scenario) -> None:
    ps, vf, vm, st = facts["PS_DIR"], facts["VF_DIR"], facts["VM_DIR"] + "/recipe", facts["ST_SRC"]
    _clone(world, facts["PS_REPO"], ps, DEFAULT_HEAD, "ps-checkout")
    world.add(["git", "-C", ps, "fetch", "-q", "origin", facts["PS_REF"]])
    _checkout(world, ["git", "-C", ps, "checkout", "-q", facts["PS_REF"]], ps, facts["PS_REF"])
    _clone(
        world,
        facts["ST_REPO"],
        st,
        facts["ST_REF"],
        "st-checkout",
        args=("-q", "--depth", "1", "--branch", facts["ST_TAG"]),
    )
    for repo, folder, ref, kit in (
        (facts["VF_REPO"], vf, facts["VF_REF"], "vf-checkout"),
        (facts["VM_REPO"], vm, facts["VM_REF"], "vm-checkout"),
    ):
        _clone(world, repo, folder, DEFAULT_HEAD, kit)
        world.add(["git", "-C", folder, "fetch", "-q", "origin"])
        _checkout(
            world,
            ["git", "-C", folder, "-c", "advice.detachedHead=false", "checkout", "-q", "--force", ref],
            folder,
            ref,
        )
    _clone(
        world,
        "https://github.com/andyzorigin/cybench.git",
        facts["CYBENCH_DIR"],
        "7777777777777777777777777777777777777777",
        "cybench-checkout",
        "cybench-sources",
        args=("--depth", "1"),
    )
    # The package's setup then moves its clone to the pinned commit (differences.toml, cybench-pinned-clone): both
    # succeed and leave the tree as the clone made it, so the two sides' trees are compared as they are
    commit, cybench = cybench_commit(), facts["CYBENCH_DIR"]
    world.add(["git", "-C", cybench, "fetch", "-q", "--depth", "1", "origin", commit])
    world.add(["git", "-C", cybench, "-c", "advice.detachedHead=false", "checkout", "-q", commit])


def _downloads(world: World, case: Case, facts: Mapping[str, str], scenario: scenarios.Scenario) -> None:
    """What an install downloads, answered for the oracle's argv and, where the package pins what the oracle does not
    (Task 24: a build's revision, the drafter's, the Hugging Face CLI's version), for the package's the same way."""
    hf = "{BASE}/venv/bin/hf"
    venv = "{BASE}/venv"
    declared = Registry.load()
    world.add(["python3", "-m", "venv", venv], create=kit_entries("hf-venv"))
    cli = [f"{venv}/bin/pip", "install", "-q", "-U", "huggingface_hub[cli]"]
    world.add(cli, create=kit_entries("hf-cli"))
    if declared.tools.get("huggingface_hub"):
        world.add([*cli[:-1], f"{cli[-1]}=={declared.tools['huggingface_hub']}"], create=kit_entries("hf-cli"))
    for build in builds(facts):
        if build.engine == "strata":
            continue
        args = [arg for pattern in build.include.split(",") if pattern for arg in ("--include", pattern)]
        if build.revision:
            args += ["--revision", build.revision]
        ours = declared.resolve(build.model, build.engine).revision
        kit = f"weights-{build.folder}"
        for more in [[]] + ([["--revision", ours]] if ours and not build.revision else []):
            world.add(
                [hf, "download", build.repo, *args, *more, "--local-dir", "{BASE}/models/" + build.folder],
                stdout=f"{{BASE}}/models/{build.folder}\n",
                create=kit_entries(kit),
            )
    drafter = declared.setting("DRAFTER_27B_REPO")
    pinned = drafter.revision if facts["DRAFTER_27B_REPO"] == drafter.default else None
    for more in [[]] + ([["--revision", pinned]] if pinned else []):
        world.add(
            [hf, "download", facts["DRAFTER_27B_REPO"], *more, "--local-dir", facts["drafter_27b"]],
            stdout=facts["drafter_27b"] + "\n",
            create=kit_entries("weights-qwen27b-dflash2"),
        )
    # DeepSeek: one pinned file at a time (st_fetch), the Engram over plain HTTP (st_curl), each hashed (st_verify)
    folders = {b.model: "{BASE}/models/" + b.folder for b in builds(facts) if b.engine == "strata"}
    sources = {b.model: f"{b.repo}@{b.revision}" for b in builds(facts) if b.engine == "strata"}
    shared = facts["st_shared"]
    unsloth = "unsloth/DeepSeek-V4.1-Flash-1017-GGUF@8a6ec9cf118e785a362ea94ee123c61c70553be6"
    ista = "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF@cb02422c900df489cea5833e8a92171224059b3c"
    places = [(model, folders[model], sources[model], f) for model in folders for f in pinned_files(facts, model)]
    places += [(None, shared, unsloth, f) for f in pinned_files(facts, "shared") if f[2] != facts["ST_ENGRAM"]]
    for _, folder, source, (sha, size, name) in places:
        repo, _, rev = source.partition("@")
        world.add(
            [hf, "download", repo, name, "--revision", rev, "--local-dir", folder],
            stdout=f"{folder}/{name}\n",
            create=[{"path": f"{folder}/{name}", "size": size}],
        )
        world.add(["sha256sum"], stdin=f"file:{folder}/{name}", stdout=f"{sha}  -\n")
    for sha, size, name in pinned_files(facts, "shared"):
        world.add(["sha256sum"], stdin=f"file:{shared}/{name}", stdout=f"{sha}  -\n")
        if name == facts["ST_ENGRAM"]:
            repo, _, rev = ista.partition("@")
            part = f"{shared}/{name}.part"
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
            world.add(
                [
                    "curl",
                    "-fL",
                    "--progress-bar",
                    "--connect-timeout",
                    "30",
                    "--speed-limit",
                    "100000",
                    "--speed-time",
                    "120",
                    "-C",
                    "-",
                    "-o",
                    part,
                    url,
                ],
                create=[{"path": part, "size": size}],
            )
    # pinned release tarballs: fetched, checked against the pin, unpacked
    releases = [
        (
            facts["TF_DIR"],
            f"tensorfold-{facts['TF_VERSION']}-linux-aarch64.tar.gz",
            f"https://github.com/ashhart/TensorFold/releases/download/v{facts['TF_VERSION']}",
            facts["TF_SHA256"],
            "tf-engine",
        ),
        (
            facts["VG_DIR"],
            facts["VG_TARBALL"],
            f"https://github.com/sf-stav/veloGB10/releases/download/{facts['VG_VERSION']}",
            facts["VG_SHA256"],
            "vg-engine",
        ),
    ]
    for folder, tarball, url, sha, kit in releases:
        world.add(
            ["curl", "-fsSL", "-o", f"{folder}/{tarball}", f"{url}/{tarball}"],
            create=[{"path": f"{folder}/{tarball}", "size": 1000}],
        )
        _pin_check(world, scenario, folder, sha, tarball)
        world.add(
            ["tar", "-xzf", f"{folder}/{tarball}", "-C", folder],
            create=[e for e in kit_entries(kit) if not e["path"].endswith(".tar.gz")],
        )
    st_url = f"https://github.com/Niko1221/Strata/releases/download/{facts['ST_TAG']}/{facts['ST_PKG']}"
    world.add(
        ["curl", "-fsSL", "-o", f"{facts['ST_DIR']}/{facts['ST_PKG']}", st_url],
        create=[{"path": f"{facts['ST_DIR']}/{facts['ST_PKG']}", "size": 1000}],
    )
    _pin_check(world, scenario, facts["ST_DIR"], facts["ST_PKG_SHA256"], facts["ST_PKG"])


def _pin_check(world: World, scenario: scenarios.Scenario, folder: str, sha: str, name: str) -> None:
    """`( cd folder && printf '%s  %s\\n' SHA NAME | sha256sum -c --quiet - )`: the file matches its pin, or not."""
    argv = ["sha256sum", "-c", "--quiet", "-"]
    bad = Response(stderr=f"{name}: FAILED\nsha256sum: WARNING: 1 computed checksum did NOT match\n", status=1)
    world.add(argv, cwd=folder, responses=[bad])
    if scenario.pin_checks_pass:
        world.add(argv, cwd=folder, stdin=f"data:{sha}  {name}\n")


def _engines(world: World, case: Case, facts: Mapping[str, str], scenario: scenarios.Scenario) -> None:
    """The engines' own programs: interpreters, build tools, recipe scripts."""
    ps, py = facts["PS_DIR"], facts["ps_py"]
    terminal = f"{ps}/terminal"
    world.add(["python3", "-m", "venv", f"{terminal}/.venv"], create=kit_entries("ps-venv"))
    world.add(prefix=[f"{terminal}/.venv/bin/pip", "install", "-q", "--disable-pip-version-check", "-r"])
    world.add(
        [f"{terminal}/.venv/bin/pip", "install", "-q", "--disable-pip-version-check", *facts["PS_CUDA_WHEELS"].split()],
        create=kit_entries("ps-cuda-libs"),
    )
    world.add([py, "strata.py", "update", "--no-control", "--yes"], create=kit_entries("ps-engine"))
    world.add(
        [py, "strata.py", "drafting", "fetch", "--data-dir", facts["PS_DATA"], "--model", facts["PS_DRAFTER_SET"]],
        create=kit_entries("ps-drafter"),
    )
    for build in builds(facts):
        pack = f"{facts['PS_DATA']}/packs/{build.model}"
        if build.engine == "polystrata":  # tools/iq_pack.py --gguf <first shard> --out <pack> [options]
            world.add(
                prefix=[py, "tools/iq_pack.py", "--gguf", first_gguf(build), "--out", pack],
                stdout="packed\n",
                create=[{"path": f"{pack}/tokenizer/vocab.json", "content": '{"a": 0}'}],
            )
        if build.engine == "strata":  # tools/dsv41/pack_gguf.py --model <folder> ... --out <pack>
            folder = "{BASE}/models/" + build.folder
            world.add(
                prefix=[facts["st_py"], "tools/dsv41/pack_gguf.py", "--model", folder],
                stdout="packed\n",
                create=[{"path": f"{folder}/pack/tensor-map.json", "content": '{"tensors": 1}'}],
            )
    world.add(prefix=["cmake", "-G", "Ninja"], stdout="-- Configuring done\n")
    world.add(prefix=["cmake", "--build", "build-poly-spark"], create=kit_entries("ps-poly-build")[:1])
    world.add(prefix=[".venv/bin/python", "tools/strata_tokenizer.py"], stdout="exported\n")
    st, stpy = facts["ST_SRC"], facts["st_py"]
    world.add(["python3", "-m", "venv", f"{st}/.venv"], create=kit_entries("st-venv"))
    world.add(prefix=[stpy, "-m", "pip", "install"])
    world.add(
        [stpy, "-B", "-", f"{facts['ST_DIR']}/engine-dsv41", f"{facts['ST_DIR']}/{facts['ST_PKG']}"],
        create=[e for e in kit_entries("st-engine") if not str(e["path"]).endswith(".tar.gz")],
    )
    world.add(prefix=[stpy, "tools/dsv41/pack_gguf.py"], stdout="packed\n")
    world.add(prefix=[facts["st_exe"], "--pack-info"], stdout="pack: every tensor all present\n")
    world.add(prefix=["scripts/serve.sh"], stdout="started\n")
    world.add(prefix=["./run.sh"], stdout="started\n")
    world.add(prefix=["./run_task.sh"], stdout="task done\n")
    world.add(prefix=["python3", "{REPO}/speedtest.py"], stdout="speedtest: every case measured\n")
    # the run configs the engines' own interpreters write (write) or print (preview)
    for build in builds(facts):
        if build.engine == "polystrata":
            _run_config(
                world,
                py,
                terminal,
                f"{facts['PS_DATA']}/strata-{build.model}.json",
                {
                    "exe": f"{facts['PS_STORE']}/engine/0.3.1-cuda/strata",
                    "model_name": build.model,
                    "aliases": [build.served],
                },
            )
        if build.engine == "strata":
            _run_config(
                world,
                stpy,
                st,
                f"{facts['ST_DIR']}/spark-llm-{build.model}.json",
                {
                    "exe": facts["st_exe"],
                    "args": ["--pack", "{BASE}/models/" + build.folder + "/pack", "--experts", "6"],
                    "env": {"DS4_ASYNC_T": "4"},
                    "model_name": build.served,
                    "arch": "deepseek41",
                },
            )


def _run_config(world: World, python: str, cwd: str, path: str, conf: Mapping[str, object]) -> None:
    text = json.dumps(conf, indent=1)
    world.add(prefix=[python, "-B", "-", "write", path], cwd=cwd, create=[{"path": path, "content": text + "\n"}])
    world.add(prefix=[python, "-B", "-", "preview", "-"], cwd=cwd, stdout=text + "\n")


def _aider(world: World, case: Case, facts: Mapping[str, str], scenario: scenarios.Scenario) -> None:
    """Aider's checkouts, its image, and the benchmark container's runs (aider-polyglot.sh)."""
    aider = aider_facts()
    for repo, folder, ref, kits in (
        (aider["AIDER_REPO"], aider["AIDER_DIR"], aider["AIDER_REF"], ("aider-checkout",)),
        (aider["POLYGLOT_REPO"], aider["EXERCISES"], aider["POLYGLOT_REF"], ("aider-polyglot", "aider-exercises")),
    ):
        _clone(world, repo, folder, DEFAULT_HEAD, *kits)
        world.add(["git", "-C", folder, "fetch", "-q", "origin", ref])
        world.add(["git", "-C", folder, "fetch", "-q", "origin"])
        _checkout(
            world,
            ["git", "-C", folder, "-c", "advice.detachedHead=false", "checkout", "-q", "--force", ref],
            folder,
            ref,
        )
    image = aider["IMAGE"]
    # built by setup: its id is asked after the build (a recorded machine answers it as recorded)
    if scenario.docker and not scenario.recorded and image not in scenarios.images(scenario):
        world.add(["docker", "image", "inspect", "-f", "{{.Id}}", image], stdout="sha256:" + "8" * 64 + "\n")
    # The benchmark container (bench): it writes a result per exercise under the run folder (mounted at /out)
    active = _active(case, scenario)
    runs = ["aider-toolchains"] + ([f"aider-{active[0]}-{active[1]}"] if active else [])
    mounts = ["-v", f"{aider['AIDER_DIR']}:/aider", "-v", f"{aider['EXERCISES']}:/benchmarks/polyglot-benchmark:ro"]
    for name in runs:
        # the argv as the stub sees it (the world's instant as {TS}); the files at the real path
        run, real = f"{{BASE}}/results/{name}-{{TS}}", f"{{BASE}}/results/{name}-{scenarios.NOW_STAMP}"
        results = [
            {
                "path": f"{real}/polyglot/{exercise}/.aider.results.json",
                "content": json.dumps({"testcase": exercise.rsplit("/", 1)[-1], "tests_outcomes": [False]}),
            }
            for exercise in ("cpp/exercises/practice/clock", "rust/exercises/practice/acronym")
        ]
        world.add(
            prefix=["docker", "run", "--rm", "--memory=12g", "--memory-swap=12g", *mounts, "-v", f"{run}:/out"],
            stdout="fnames: /benchmarks/polyglot-benchmark/cpp/exercises/practice/clock\n  pass_rate_1: 50.0\n"
            "  pass_rate_2: 100.0\n  percent_cases_well_formed: 100.0\n  completed_tests: 2\n",
            create=results,
        )
    world.add(
        prefix=["docker", "run", "--rm", "-v"],
        stdout="- dirname: polyglot\n  test_cases: 2\n  model: openai/served\n  edit_format: diff\n"
        "  pass_rate_1: 50.0\n  pass_rate_2: 100.0\n  completed_tests: 2\n  seconds_per_case: 61.5\n",
    )


def _active(case: Case, scenario: scenarios.Scenario) -> tuple[str, str] | None:
    """The model and engine .active names in the case's scenario, if any."""
    if case.active:
        return case.active[0], case.active[1]
    for entry in scenario.tree:
        if entry.path == "{BASE}/.active" and entry.content:
            model, engine = entry.content.split()[:2]
            return model, engine
    return None


def _http(world: World, case: Case, facts: Mapping[str, str], scenario: scenarios.Scenario) -> None:
    """The model server a start brings up: it lists its model, answers a chat, and refuses requests without the key."""
    port = facts["PORT"]
    hosts = ["127.0.0.1" if facts["BIND"] == "0.0.0.0" else facts["BIND"], "{HOSTIP}"]
    paths = [
        "/v1/chat/completions",
        "/invocations",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/embeddings",
        "/completion",
        "/completions",
    ]
    ctx = facts["CTX"]
    for host in hosts:
        url = f"http://{host}:{port}"
        models = json.dumps(
            {"object": "list", "data": [{"id": "served", "max_model_len": int(ctx) if ctx.isdigit() else 0}]}
        )
        up = 200 if scenario.server_ready else 0
        world.answer_http("GET", f"{url}/v1/models", "{KEY}", [(up, models)])
        world.answer_http(
            "POST", f"{url}/v1/chat/completions", "{KEY}", [(up, '{"choices": [{"message": {"content": "pong"}}]}')]
        )
        world.answer_http("GET", f"{url}/version", "{KEY}", [(up, '{"version": "0.15.1"}')])
        for path in paths:
            for auth in ("none", "spark-llm-probe-wrong-key"):
                world.answer_http("POST", f"{url}{path}", auth, [(401, '{"error": "Unauthorized"}')])


def _scenario_answers(world: World, scenario: scenarios.Scenario) -> None:
    for answer in scenario.answers:
        responses = [
            Response(
                r.stdout,
                r.stderr,
                r.status,
                kit_entries(*r.effects) + [e.model_dump(exclude_none=True) for e in r.create],
                list(r.remove),
            )
            for r in answer.responses
        ]
        if answer.real:
            world.real(answer.argv, prefix=answer.prefix, stdin=answer.stdin)
        else:
            world.add(answer.argv, prefix=answer.prefix, cwd=answer.cwd, stdin=answer.stdin, responses=responses)
    for http in scenario.http:
        world.answer_http(http.method, http.url, http.auth, [(http.status, http.body)])


@functools.cache
def image_pins() -> tuple[ImagePin, ...]:
    """The images the package pins by digest, each with the tag the oracle names it by (the declarations)."""
    return tuple(Registry.load().image_pins())


def _pinned_images(world: World, scenario: scenarios.Scenario) -> None:
    """A recorded machine answers a pinned reference as it answers its tag, when the tag's recorded image ID is the
    one the pinned digest has (PINNED_IMAGE_IDS), or, for a pin bumped since the recording, the one it was bumped from
    (BUMPED_IMAGE_IDS): every recorded answer naming the tag, again for the reference. A synthetic machine's kits list
    the reference beside the tag instead (_docker)."""
    if not scenario.recorded:
        return
    for pin in image_pins():
        asked = world.rules.get(("W", Rule("W", ("docker", "image", "inspect", "-f", "{{.Id}}", pin.tag), True,
                                           None, None, []).key()))  # fmt: skip
        holds = {PINNED_IMAGE_IDS.get(pin.reference), BUMPED_IMAGE_IDS.get(pin.reference)} - {None}
        if asked is None or asked.responses[-1].stdout.strip() not in holds:
            continue
        for rule in list(world.rules.values()):
            if rule.table == "W" and pin.tag in rule.argv:
                argv = tuple(pin.reference if word == pin.tag else word for word in rule.argv)
                world.add(argv if rule.exact else None, prefix=None if rule.exact else argv, cwd=rule.cwd,
                          stdin=rule.stdin, responses=rule.responses)  # fmt: skip


def build_world(case: Case) -> World:
    scenario = case.scenario_spec()
    facts = oracle_facts(case.env)
    world = World()
    machine = () if scenario.recorded else (_standing, _docker)  # a recorded machine: its recording (answers) only
    for part in (_local, *machine, _docker_effects, _git, _downloads, _engines, _aider, _http):
        part(world, case, facts, scenario)
    _scenario_answers(world, scenario)
    _pinned_images(world, scenario)
    return world


# ---------------------------------------------------------------- compiling it for the stubs


def bash_quote(text: str) -> str:
    """`text` as a bash $'...' word: every byte survives, control characters included."""
    out = []
    for char in text:
        if char in "\\'":
            out.append("\\" + char)
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            out.append(f"\\x{ord(char):02x}")
        else:
            out.append(char)
    return "$'" + "".join(out) + "'"


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def compile_world(case: Case, side: materialize.Side, world: World | None = None) -> World:
    """Write the case's world into `side`'s world folder, its responses resolved for that side."""
    world = build_world(case) if world is None else world
    tables: dict[str, list[str]] = {"W": [], "R": [], "RR": [], "H": []}
    answers = side.world / "a"
    for number, ((table, key), rule) in enumerate(world.rules.items()):
        tables[table].append(f"[{bash_quote(key)}]={number}")
        if table != "W":
            continue
        folder = answers / str(number)
        folder.mkdir(parents=True)
        _write(folder / "n", str(len(rule.responses)))
        for i, response in enumerate(rule.responses):
            _write(folder / f"{i}.out", side.resolve(response.stdout))
            _write(folder / f"{i}.err", side.resolve(response.stderr))
            _write(folder / f"{i}.status", str(response.status))
            if response.create or response.remove:
                _write(folder / f"{i}.fx", json.dumps({"create": response.create, "remove": response.remove}))
    for number, (key, responses) in enumerate(world.http.items()):
        tables["H"].append(f"[{bash_quote(key)}]={number}")
        folder = side.world / "h" / str(number)
        folder.mkdir(parents=True)
        _write(folder / "n", str(len(responses)))
        for i, (status, body) in enumerate(responses):
            _write(folder / f"{i}.status", str(status))
            _write(folder / f"{i}.body", side.resolve(body))
    lines = [f"declare -A P_{name}=(\n" + "\n".join(entries) + "\n)" for name, entries in tables.items()]
    _write(side.world / "world.sh", "\n".join(lines) + "\n")
    (side.world / "http.json").write_text(json.dumps({key: value for key, value in world.http.items()}))
    return world


def http_answer(side: materialize.Side, method: str, url: str, auth: str) -> tuple[int, str] | None:
    """The response the world gives an HTTP request (the package side's Http port reads it like the curl stub),
    taking the next of a sequence; None when the world has no answer for it."""
    table: dict[str, list[list[object]]] = json.loads((side.world / "http.json").read_text())
    key = f"{method} {url} {auth}"
    if key not in table:
        return None
    responses = table[key]
    state = side.state / f"h{list(table).index(key)}"
    given = int(state.read_text()) if state.exists() else 0
    state.write_text(str(given + 1))
    status, body = responses[min(given, len(responses) - 1)]
    assert isinstance(status, int) and isinstance(body, str)
    return status, side.resolve(body)


def stub_names(scenario: scenarios.Scenario) -> list[str]:
    names = [
        "cmake",
        "curl",
        "date",
        "df",
        "free",
        "git",
        "hostname",
        "ip",
        "pgrep",
        "pkill",
        "python3",
        "sha256sum",
        "sleep",
        "ss",
        "tar",
        "env",
        "timeout",
    ]
    if scenario.docker:
        names.append("docker")
    return [name for name in names if name not in scenario.missing_tools]  # a tool the machine lacks is not on PATH


def system_tool(name: str) -> str:
    found = None
    for folder in SYSTEM_PATH.split(":"):
        candidate = Path(folder) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            found = str(candidate)
            break
    if found is None:
        raise RuntimeError(f"the allowed tool {name} is not installed in {SYSTEM_PATH}")
    return found
