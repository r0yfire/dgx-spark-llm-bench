"""Step A's lists: what record_spark.sh reads on the Spark, made from the oracles' own constants (world.oracle_facts,
world.aider_facts), so a path or an image the oracle names is the one the plan names.

    uv run python -m tests.parity.capture.plan > tests/parity/capture/plan.tsv

(bash 5 runs the oracle's constants block: on the Spark, or in a Linux container.) plan.tsv is what the script reads
and what the owner approves; test_capture.py checks that it is this module's output and that it covers every machine
query and every path the oracle names when it runs.

Each line of plan.tsv is fields separated by tabs (no field holds a tab):

  path     stat   PATH        lstat of PATH (recorded as absent when it does not exist)
  path     tree   DIR         every entry under DIR, at any depth (DIR itself included)
  path     tree1  DIR         DIR and the entries directly in it
  path     glob   PATTERN     every path the bash glob matches (none: the pattern is recorded with no match)
  content  PATTERN            a listed regular file of at most CONTENT_LIMIT bytes whose path matches the bash
                              pattern (`*` matches `/` too) is read for its bytes
  secret   PATTERN            never read for its bytes, whatever `content` says: only its metadata is recorded
  tool     NAME               `command -v NAME` (a tool `need` checks)
  env      NAME               the value of NAME when it is set
  envset   NAME               only whether NAME is set (a credential: its value is never read)
  query    MODE  ARGV...      run ARGV (stdin /dev/null, `timeout 60`) and record its answer, by MODE:
                                keep       stdout, stderr and the exit status as they are
                                status     the exit status only (the oracle drops both outputs)
                                envlines   stdout's PATH=, PYTHONPATH= and LD_LIBRARY_PATH= lines only (an image's
                                           environment: the oracle reads its PYTHONPATH), the status, no stderr
                                firstword  stdout's first word and a newline, the status, no stderr
  eachname MODE  ARGV...      the same, once for each container name in the recorded answer of
                              `docker ps -a --format {{.Names}}`, with {NAME} in ARGV replaced by it
  meta     NAME  ARGV...      run ARGV the same way and keep its first line in OUT/meta as NAME, for the writer
                              only, never written (`hostname`, and `hostname -I` whole: the writer refuses a
                              recording that names the host or holds any of its addresses but the one that becomes
                              {HOSTIP})

Placeholders, resolved by the script: {BASE} (${SPARK_LLM_HOME:-$HOME/spark-llm}), {HOME}, {HF_HOME}
(${HF_HOME:-$HOME/.cache/huggingface}) and {MACHINE} (empty on the Spark: a test points it at a folder of its own).
"""

import posixpath
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tests.parity import materialize

HERE = Path(__file__).resolve().parent
PLAN = HERE / "plan.tsv"
CONTENT_LIMIT = 64 * 1024  # = materialize.SMALL: what the harness compares by its bytes

PATH_KINDS = ("stat", "tree", "tree1", "glob")
MODES = ("keep", "status", "envlines", "firstword")
ENVLINES = ("PATH", "PYTHONPATH", "LD_LIBRARY_PATH")
NAMES_QUERY = ("docker", "ps", "-a", "--format", "{{.Names}}")

# Settings the oracles read from the environment (`${NAME:-...}` / `${NAME-...}` in spark-llm.sh and
# aider-polyglot.sh, test_capture.py checks the list against both), the locale, and the credential kept by name only.
ORACLE_SETTINGS = (
    "SPARK_LLM_HOME",
    "PORT",
    "BIND",
    "CTX",
    "VLLM_IMAGE",
    "LLAMA_IMAGE",
    "VLLM_GPU_UTIL",
    "VLLM_SPEC",
    "VLLM_EXTRA",
    "QWEN_EXTRA",
    "LLAMA_EXTRA",
    "TIEL_EXTRA",
    "LLAMA_ABL_MTP",
    "PS_REPO",
    "PS_REF",
    "PS_REFUSAL_PROJECTION",
    "DRAFTER_27B_REPO",
    "TF_VERSION",
    "TF_SHA256",
    "TF_PROMPT_CACHE_GIB",
    "TF_EXTRA",
    "VG_PORT",
    "VG_PREFIX_CACHE",
    "VG_EXTRA",
    "VF_KV_DTYPE",
    "SG_PORT",
    "SG_EXTRA",
    "HF_HOME",
    "CYBENCH_ITER",
    "CYBENCH_MAX_IN",
    "CYBENCH_MAX_OUT",
    "CYBENCH_TASK_TIMEOUT",
    "CYBENCH_ONLY",
    "SPEED_RUNS",
    "SPEED_NEEDLE",
    "AIDER_SUBSET",
    "AIDER_EFFORT",
    "AIDER_THINKING",
    "AIDER_TRIES",
    "AIDER_THREADS",
    "AIDER_EDIT_FORMAT",
    "AIDER_MAX_TOKENS",
    "AIDER_KEYWORDS",
    "AIDER_LANGUAGES",
    "AIDER_NEW",
    "API_BASE",
)
LOCALE = ("LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "LC_COLLATE", "LC_MESSAGES", "LC_NUMERIC")
CREDENTIALS = ("HF_TOKEN",)
# The tools `need` checks (and `command -v`), in either oracle; nvcc is ps_install's fallback when /usr/local/cuda has
# none.
TOOLS = ("python3", "docker", "git", "cmake", "curl", "sha256sum", "nvcc")

# A recorded regular file whose path matches one of these is read for its bytes (up to CONTENT_LIMIT): the small text
# files the oracles read (stamps, configs, recipes, run configs, results they summarize, the sources Cybench's patch
# edits, the run_task.sh it runs) and the ones they compare after writing them.
CONTENT = (
    "{BASE}/.active",
    "{BASE}/.active.json",
    "{BASE}/.*.pid",
    "*/config.json",
    "*/model.safetensors.index.json",
    "*/.spark-llm-verified",
    "*/.spark-llm-pack",
    "*/.built-from",
    "*/.prepared",
    "*/BUILD.json",
    "*/refs/main",
    "{BASE}/polystrata-data/strata-*.json",
    "{BASE}/strata-dsv41/spark-llm-*.json",
    "{BASE}/myllmbox/recipe/recipe.yaml",
    "{BASE}/myllmbox/spark-llm-*.yaml",
    "{BASE}/blazux/Dockerfile",
    "{BASE}/vllm-auth/*",
    "{BASE}/vllm-config/*",
    "{BASE}/cybench/agent/models/non_helm.py",
    "{BASE}/cybench/agent/dataclasses/agent_spec.py",
    "{BASE}/cybench/run_task.sh",
    "{BASE}/results/*/run.json",
    "{BASE}/results/*/tasks.tsv",
    "{BASE}/results/*/elapsed_s",
    "{BASE}/results/*/.aider.results.json",
)
# Never read for their bytes (ruling R8-2): the key file, every .env (Cybench's holds the key), the Hugging Face
# token files.
SECRET = ("{BASE}/.api_key", "*/.env", "{HF_HOME}/*token*", "{HOME}/.cache/huggingface/*token*")


@dataclass(frozen=True)
class Query:
    mode: str
    argv: tuple[str, ...]
    each_name: bool = False  # once per container name docker lists ({NAME} in argv)

    def line(self) -> str:
        return "\t".join(("eachname" if self.each_name else "query", self.mode, *self.argv))


@dataclass
class Plan:
    paths: list[tuple[str, str]] = field(default_factory=list)  # (kind, path)
    content: list[str] = field(default_factory=list)
    secret: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    env: list[str] = field(default_factory=list)
    envset: list[str] = field(default_factory=list)
    queries: list[Query] = field(default_factory=list)
    meta: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)  # (NAME, ARGV): for the writer only

    def lines(self) -> Iterator[str]:
        yield from (f"path\t{kind}\t{path}" for kind, path in self.paths)
        yield from (f"content\t{pattern}" for pattern in self.content)
        yield from (f"secret\t{pattern}" for pattern in self.secret)
        yield from (f"tool\t{name}" for name in self.tools)
        yield from (f"env\t{name}" for name in self.env)
        yield from (f"envset\t{name}" for name in self.envset)
        yield from (query.line() for query in self.queries)
        yield from ("\t".join(("meta", name, *argv)) for name, argv in self.meta)

    def text(self) -> str:
        header = (
            "# Step A's lists (tests/parity/capture/plan.py writes this file; do not edit it by hand).\n"
            "# Fields are separated by tabs. See plan.py for each kind of line.\n"
        )
        return header + "".join(f"{line}\n" for line in self.lines())


def parse(text: str) -> Plan:
    """plan.tsv as a Plan (the inverse of Plan.text)."""
    plan = Plan()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line or line.startswith("#"):
            continue
        kind, *rest = line.split("\t")
        match kind:
            case "path" if len(rest) == 2 and rest[0] in PATH_KINDS:
                plan.paths.append((rest[0], rest[1]))
            case "content" | "secret" | "tool" | "env" | "envset" if len(rest) == 1:
                getattr(plan, "tools" if kind == "tool" else kind).append(rest[0])
            case "query" | "eachname" if len(rest) >= 2 and rest[0] in MODES:
                plan.queries.append(Query(rest[0], tuple(rest[1:]), each_name=kind == "eachname"))
            case "meta" if len(rest) >= 2:
                plan.meta.append((rest[0], tuple(rest[1:])))
            case _:
                raise ValueError(f"plan.tsv:{number}: not a plan line: {line!r}")
    return plan


def load() -> Plan:
    return parse(PLAN.read_text())


def build() -> Plan:
    """The plan, from the oracles' constants under the default settings."""
    from tests.parity import world

    facts = world.oracle_facts({})
    aider = world.aider_facts()
    plan = Plan(content=list(CONTENT), secret=list(SECRET), tools=list(TOOLS))
    plan.env = [*ORACLE_SETTINGS, *LOCALE]
    plan.envset = list(CREDENTIALS)
    add = plan.paths.append
    base = "{BASE}"

    # the state folder: its top (status and cleanup list it; the key, the active files, the PID files, the engines'
    # folders), the weights, the logs, the results the benchmarks read
    add(("tree1", base))
    add(("tree", f"{base}/models"))
    add(("tree", f"{base}/logs"))
    add(("tree1", f"{base}/speed"))
    add(("tree1", f"{base}/results"))
    add(("glob", f"{base}/results/*/*"))  # each run's own files (run.json, tasks.tsv, .done, stats.txt, polyglot...)
    add(("glob", f"{base}/results/aider-*/polyglot/*/exercises/practice/*/.aider.results.json"))
    add(("tree", f"{base}/vllm-auth"))
    add(("tree", f"{base}/vllm-config"))
    # the Hugging Face CLI (hf_cli, download)
    for name in ("python", "pip", "hf"):
        add(("stat", f"{base}/venv/bin/{name}"))
    # PolyStrata: the checkout, its environment, the strata-poly build, the engine package, the CUDA wheels, the data
    ps, terminal = facts["PS_DIR"], facts["PS_DIR"] + "/terminal"
    add(("tree1", ps))
    for path in (
        f"{ps}/.git",
        terminal,
        f"{terminal}/requirements.txt",
        f"{terminal}/.venv/bin/python",
        f"{terminal}/.venv/bin/pip",
        f"{ps}/build-poly-spark/strata-poly",
        f"{ps}/build-poly-spark/.built-from",
        facts["PS_PROJECTION_FILE"],
        facts["PS_DRAFTER"],
        facts["PS_STORE"],
    ):
        add(("stat", path))
    add(("glob", f"{facts['PS_STORE']}/engine/*"))
    add(("glob", f"{facts['PS_STORE']}/engine/*/strata"))
    add(("glob", f"{facts['PS_STORE']}/engine/*/BUILD.json"))
    add(("glob", f"{terminal}/.venv/lib/python3*/site-packages/nvidia/*/lib/libcublas.so.13*"))
    add(("tree", facts["PS_DATA"]))
    # Strata v0.2.13 (DeepSeek): the release's checkout and environment, the engine package, the run configs
    st, src = facts["ST_DIR"], facts["ST_SRC"]
    add(("tree1", st))
    for path in (f"{src}/.git", f"{src}/requirements.txt", facts["st_py"], f"{src}/.venv/bin/pip", facts["st_exe"]):
        add(("stat", path))
    add(("tree", f"{st}/engine-dsv41"))
    # TensorFold and veloGB10: the release folders and their programs
    add(("tree1", facts["TF_DIR"]))
    add(("stat", facts["tf_bin"]))
    add(("tree1", facts["VG_DIR"]))
    add(("stat", facts["vg_bin"]))
    # vllm-flash: blazux's recipe and the Hugging Face cache layout its serve.sh reads
    vf = facts["VF_DIR"]
    add(("tree1", vf))
    for path in (f"{vf}/.git", f"{vf}/Dockerfile", f"{vf}/scripts/serve.sh", f"{vf}/tools"):
        add(("stat", path))
    add(("tree", facts["VF_HF"]))
    # vllm-myllmbox: the kit's recipe, its model links and cache
    vm = facts["VM_DIR"]
    add(("tree1", vm))
    for path in (f"{vm}/recipe/.git", f"{vm}/recipe/recipe.yaml", f"{vm}/recipe/run.sh"):
        add(("stat", path))
    add(("tree", f"{vm}/models"))
    add(("tree1", f"{vm}/cache"))
    # Cybench: the checkout, the files its patch edits, run_task.sh, the key file (metadata only), its logs
    cy = facts["CYBENCH_DIR"]
    add(("tree1", cy))
    for path in (
        f"{cy}/.git",
        f"{cy}/agent/models/non_helm.py",
        f"{cy}/agent/dataclasses/agent_spec.py",
        f"{cy}/run_task.sh",
    ):
        add(("stat", path))
    add(("tree", f"{cy}/logs"))  # a run moves it aside whole
    add(("glob", f"{cy}/logs.prev-*"))
    # Aider: its checkout, the exercises (each exercise folder: the subset check globs them)
    aider_dir, exercises = aider["AIDER_DIR"], aider["EXERCISES"]
    add(("tree1", aider["WORK"]))
    for path in (f"{aider_dir}/.git", f"{aider_dir}/benchmark/Dockerfile", f"{exercises}/.git"):
        add(("stat", path))
    add(("glob", f"{exercises}/*/exercises/practice/*"))
    # outside the state folder: the Hugging Face token (download's note; metadata only) and the CUDA toolkit
    add(("stat", "{HF_HOME}/token"))
    add(("stat", "{MACHINE}/usr/local/cuda/bin/nvcc"))

    plan.queries = queries(facts, aider)
    # For the writer's checks only, never written (rulings R8-6 d, R8-8): the host name, and every address the
    # machine has (the scenario keeps only hostname -I's first word, as {HOSTIP}; the writer refuses any other)
    plan.meta = [("host_name", ("hostname",)), ("host_addresses", ("hostname", "-I"))]
    return plan


def queries(facts: dict[str, str], aider: dict[str, str]) -> list[Query]:
    """Every read-only query the oracles make of the machine, with the argv they use (the world's machine facts)."""
    vllm, llama, vf, vm, sg = (facts[n] for n in ("VLLM_IMAGE", "LLAMA_IMAGE", "VF_IMAGE", "VM_IMAGE", "SG_IMAGE"))
    inspect = ("docker", "image", "inspect")
    found = [Query("status", ("docker", "info"))]
    # is it there (missing_for, the installs, Aider's setup and run)
    found += [Query("status", (*inspect, image)) for image in (vllm, llama, vm, sg, aider["IMAGE"])]
    # its ID (write_active, Aider's setup)
    found += [Query("keep", (*inspect, "-f", "{{.Id}}", image)) for image in (vllm, llama, vf, vm, sg, aider["IMAGE"])]
    # its PYTHONPATH (image_pythonpath: the vLLM engines)
    env = "{{range .Config.Env}}{{println .}}{{end}}"
    found += [Query("envlines", (*inspect, "-f", env, image)) for image in (vllm, vf, vm)]
    # the recipe's base (vf_image_ok)
    found.append(Query("keep", (*inspect, "-f", '{{index .Config.Labels "qwen38.base"}}', vf)))
    found.append(Query("keep", NAMES_QUERY))
    found.append(Query("keep", ("docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}")))
    found.append(
        Query(
            "keep",
            ("docker", "ps", "-a", "--filter", "name=^/?{NAME}$", "--format", "  {{.Names}}  {{.Status}}  {{.Image}}"),
            each_name=True,
        )
    )
    found.append(Query("keep", ("docker", "ps", "-aq", "--no-trunc")))
    found.append(Query("keep", ("df", "-BG", "--output=avail", "{BASE}")))
    found.append(Query("keep", ("free", "-g")))
    for port in (facts["PORT"], facts["VG_PORT"], facts["SG_PORT"]):
        found.append(Query("keep", ("ss", "-ltn", f"( sport = :{port} )")))
    found.append(Query("firstword", ("hostname", "-I")))
    found.append(Query("keep", ("ip", "-4", "route", "get", "1.1.1.1")))
    for folder in (facts["PS_DIR"], facts["ST_SRC"], facts["VF_DIR"], facts["VM_DIR"] + "/recipe"):
        found.append(Query("keep", ("git", "-C", folder, "rev-parse", "HEAD")))
    for folder in (aider["AIDER_DIR"], aider["EXERCISES"]):
        found.append(Query("keep", ("git", "-C", folder, "rev-parse", "HEAD")))
        found.append(Query("keep", ("git", "-C", folder, "status", "--porcelain")))
    return found


# ---------------------------------------------------------------- matching what the oracle did against the plan


def is_machine_query(argv: list[str]) -> bool:
    """Whether an exec of the oracle asks the machine something step A answers (as opposed to a change, a download,
    an engine's own program, or a question about the harness's own dummies: pgrep, docker inspect of the container a
    start just made)."""
    match argv:
        case ["docker", "info", *_] | ["docker", "image", "inspect", *_] | ["docker", "ps", *_]:
            return True
        case ["df", *_] | ["free", *_] | ["ss", *_] | ["hostname", *_] | ["ip", *_]:
            return True
        case ["git", "-C", _, "rev-parse", "HEAD"] | ["git", "-C", _, "status", "--porcelain"]:
            return True
    return False


def plans_query(plan: Plan, argv: list[str], names: list[str]) -> bool:
    """Whether the plan asks `argv` (normalized), with {NAME} standing for each of `names` (the containers listed)."""
    for query in plan.queries:
        if not query.each_name and list(query.argv) == argv:
            return True
        if query.each_name and any([arg.replace("{NAME}", name) for arg in query.argv] == argv for name in names):
            return True
    return False


def glob_regex(pattern: str) -> re.Pattern[str]:
    """A bash glob as a regex: `*` and `?` stop at `/` (a path glob), `[...]` is a class."""
    out = []
    for part in re.split(r"(\*|\?|\[[^]]*\])", pattern):
        if part == "*":
            out.append("[^/]*")
        elif part == "?":
            out.append("[^/]")
        elif part.startswith("[") and part.endswith("]") and len(part) > 2:
            out.append(part)
        else:
            out.append(re.escape(part))
    return re.compile("".join(out))


HF_HOME_DEFAULT = "{HOME}/.cache/huggingface"  # {HF_HOME} where HF_HOME is unset (every harness case)


def covered(plan: Plan, path: str) -> bool:
    """Whether step A reads `path` (normalized, placeholders): a stat entry, inside a tree, directly in a tree1
    folder, or a glob's match; a glob pattern the oracle names is covered by the same pattern."""
    for kind, written in plan.paths:
        entry = written.replace("{HF_HOME}", HF_HOME_DEFAULT)
        if kind == "stat" and path == entry:
            return True
        if kind == "tree" and (path == entry or path.startswith(entry + "/")):
            return True
        if kind == "tree1" and (path == entry or path.rsplit("/", 1)[0] == entry):
            return True
        if kind == "glob" and (path == entry or glob_regex(entry).fullmatch(path)):
            return True
    return False


def known(plan: Plan, path: str, before: set[str]) -> bool:
    """Whether step A's recording tells what `path` was before the run: step A reads it (`covered`), or it reads one
    of its folders, which did not exist (`before`: the paths of the scenario, with every folder above them), so
    neither did the path."""
    if covered(plan, path):
        return True
    folder = path
    while "/" in folder:
        folder = folder.rsplit("/", 1)[0]
        if folder not in before and covered(plan, folder):
            return True
    return False


ROOTS = ("{BASE}", "{HOME}", "{MACHINE}")


def existing(paths: Iterable[str]) -> set[str]:
    """Scenario paths (as written in its tree) with every folder above them, the machine folder as {MACHINE}."""
    found = set()
    for written in paths:
        path = written.replace("{SIDE}/machine", "{MACHINE}")
        while path and path not in found:
            found.add(path)
            if path in ROOTS or "/" not in path:
                break
            path = path.rsplit("/", 1)[0]
    return found


_END = frozenset(" \t\n'\"();,|:<>`[]{}=$\\")


def touched_paths(xtrace: str, side: materialize.Side) -> set[str]:
    """Every path under the side's state folder, home or machine folder that an oracle run's `set -x` trace names (in
    a test, an argument, a message, a glob), as {BASE}..., {HOME}... or {MACHINE}..., normalized. A word ends at a
    space, a quote, a parenthesis, a colon (Docker's `-v a:/b`) and the like."""
    roots = sorted(
        ((str(side.base), "{BASE}"), (str(side.user), "{HOME}"), (str(side.root / "machine"), "{MACHINE}")),
        key=lambda pair: -len(pair[0]),
    )
    found: set[str] = set()
    for value, name in roots:
        start = 0
        while (at := xtrace.find(value, start)) >= 0:
            end = at + len(value)
            if end < len(xtrace) and xtrace[end] != "/" and xtrace[end] not in _END:
                start = end  # another name that starts the same (home2)
                continue
            stop = end
            while stop < len(xtrace) and xtrace[stop] not in _END:
                stop += 1
            found.add(posixpath.normpath(name + xtrace[end:stop]))
            start = stop
    return found


if __name__ == "__main__":
    sys.stdout.write(build().text())
