"""Every parity case: (scenario, variant, build, action, mode, locale), each owned by exactly one task.

A case's owner is the task whose landing makes it pass: the latest of the tasks whose pieces its path through the
oracle needs (see `owner`). Until its owner has landed (LANDED), a case is a strict expected failure that may fail
only with ParityMismatch (any other error, a harness error included, fails the run), and that fails the run if it
passes. A task that lands adds its number to LANDED; a strict XPASS of a case owned by a later task means that
case's owner is wrong here, and the landing task corrects it.

Variants change the environment (every documented setting at a non-default value, the *_EXTRA variables with quotes,
a glob and repeated spaces, one invalid value each, BIND=127.0.0.1, PORT=8100, CTX set) and run only with the builds
and actions they affect, so the suite stays fast enough for every gate.
"""

import dataclasses
import fnmatch
import functools
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

import pytest

from tests.parity import scenario as scenarios

# The tasks of the plan that own parity cases (the scope each owns, as the plan assigns it).
TASKS: dict[int, str] = {
    5: "the registry and list",
    9: "the API key, the key proxy, readiness and the key check",
    10: "containers and the shared vLLM pieces",
    11: "downloads, SHA-256 checks and pinned releases",
    12: "active state and the lock",
    13: "the engine contract, the lifecycle, llamacpp and velogb10",
    14: "vllm",
    15: "sglang",
    16: "vllm-flash",
    17: "vllm-myllmbox",
    18: "tensorfold",
    19: "polystrata",
    20: "strata",
    21: "speed and parity",
    22: "cybench and cleanup beyond stop",
    23: "aider",
    26: "the menu",
}
# add a task's number when it lands
LANDED: frozenset[int] = frozenset({5, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 26})

ENGINE_TASK = {
    "llamacpp": 13,
    "velogb10": 13,
    "vllm": 14,
    "sglang": 15,
    "vllm-flash": 16,
    "vllm-myllmbox": 17,
    "tensorfold": 18,
    "polystrata": 19,
    "strata": 20,
}
# status prints every native engine's line (PolyStrata, Strata, TensorFold, veloGB10, both key proxies) and the disk
# use of every engine's folders: it needs every engine
STATUS_ENGINES = tuple(ENGINE_TASK)
LOCALES = ("en_US.UTF-8", "C")


# The oracle's builds (its MODELS table), in its order.
BUILDS: tuple[tuple[str, str], ...] = (
    ("qwen27b-abl", "tensorfold"),
    ("qwen27b-abl", "vllm"),
    ("qwen27b", "tensorfold"),
    ("qwen27b", "vllm"),
    ("cybertiel", "polystrata"),
    ("cybertiel", "llamacpp"),
    ("cybertiel-q8", "polystrata"),
    ("cybertiel-q8", "llamacpp"),
    ("flashnext", "polystrata"),
    ("flashnext", "llamacpp"),
    ("flashnext-abl", "polystrata"),
    ("flashnext-abl", "llamacpp"),
    ("flashnext-abl", "tensorfold"),
    ("flashnext-abl", "velogb10"),
    ("flashnext-abl", "vllm-flash"),
    ("flashnext-abl", "vllm-myllmbox"),
    ("inkling2mini-heretic", "sglang"),
    ("deepseek41", "strata"),
    ("deepseek41-abl", "strata"),
)


def oracle_builds() -> tuple[tuple[str, str], ...]:
    return BUILDS


# Settings that a value can make invalid (one each per variant), with the engine whose check refuses it.
INVALID = {
    "PS_REFUSAL_PROJECTION": ("maybe", "polystrata"),
    "LLAMA_ABL_MTP": ("maybe", "llamacpp"),
    "VG_PREFIX_CACHE": ("maybe", "velogb10"),
    "VF_KV_DTYPE": ("fp16", "vllm-flash"),
    "TF_PROMPT_CACHE_GIB": ("8g", "tensorfold"),
    "VG_PORT": ("abc", "velogb10"),
    "SG_PORT": ("abc", "sglang"),
}


def is_invalid(name: str, value: str) -> bool:
    return name in INVALID and value == INVALID[name][0]


@dataclass(frozen=True)
class Case:
    scenario: str
    action: str  # list status stop start install cleanup menu ..., or eval (harness tests only: a Bash snippet)
    # model and engine (install, start), the level (cleanup; none: it asks), the lines typed (menu), the snippet (eval)
    args: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    variant: str = "default"
    locale: str = "en_US.UTF-8"
    dry_run: bool = False
    yes: bool = True
    input: str = ""
    home_name: str = "home"
    extra_owner: int = 0  # a task the variant needs beyond the action's own (an engine-specific check)
    images: tuple[str, ...] = ()  # Docker images the variant adds to the scenario (a custom VLLM_IMAGE, pulled)
    active: tuple[str, ...] = ()  # model, engine, bind: the server .active names instead of the scenario's own
    xtrace: bool = (
        False  # the oracle runs under `set -x` into <case folder>/xtrace (test_capture.py; not a parity case)
    )
    runs: tuple[str, ...] = ()  # a menu case: the actions its choices run (menu_case)

    def __hash__(self) -> int:
        return hash(self.id)

    def with_xtrace(self) -> Case:
        return dataclasses.replace(self, xtrace=True)

    @property
    def id(self) -> str:
        active = ["active", *self.active] if self.active else []
        args = [arg.rsplit("/", 1)[-1] for arg in self.args]  # a path argument by its last part
        parts = [self.scenario, self.variant, *active, self.action, *args]
        parts += ["dry" if self.dry_run else "real", "noyes" if not self.yes else "", self.locale]
        return "-".join(part for part in parts if part)

    def scenario_spec(self) -> scenarios.Scenario:
        scenario = scenarios.load(self.scenario)
        if self.images:
            added = {name: scenarios.Image(id="sha256:" + "9" * 64, env=["PATH=/usr/bin:/bin"]) for name in self.images}
            scenario = scenario.model_copy(update={"images": {**scenario.images, **added}})
        if self.active:
            scenario = scenario.model_copy(update={"tree": [*scenario.tree, *active_files(*self.active)]})
        return scenario

    @property
    def oracle(self) -> str:
        """Which oracle script runs the case: spark-llm.sh (its functions) or aider-polyglot.sh (the whole script)."""
        return "aider" if self.action.startswith("aider-") else "spark-llm"

    @property
    def actions(self) -> tuple[str, ...]:
        """The actions the case runs, which scope the intentional differences (compare.applies): its own, or a menu
        case's, those its choices run."""
        return self.runs if self.action == "menu" else (self.action,)

    def bash_call(self) -> list[str]:
        """The oracle function and its arguments (aider-polyglot.sh: the script's own command line)."""
        if self.oracle == "aider":
            return [f"--{self.action.removeprefix('aider-')}", *self.args]
        calls = {
            "list": ["list_models"],
            "status": ["status"],
            "stop": ["stop_all"],
            "start": ["start_model", *self.args],
            "install": ["install_model", *self.args],
            "cleanup": ["cleanup", *self.args],
            "speed": ["speed", "speed", *self.args],
            "parity": ["speed", "parity"],
            "cybench-setup": ["cybench_setup"],
            "cybench-run": ["cybench_run", *self.args],
            "cybench-summary": ["cybench_summary", *self.args],
            "menu": ["menu"],  # what it reads is the case's input
            "eval": ["eval", *self.args],
        }
        return calls[self.action]

    def package_argv(self) -> list[str]:
        """The package's command line for the action (the design's `spark-llm` commands; the global options first)."""
        yes = self.yes and self.action in ("cleanup", "menu")  # the runs that can ask to confirm (the menu: cleanup)
        flags = (["--dry-run"] if self.dry_run else []) + (["--yes"] if yes else [])
        match self.action:
            case "menu":  # no command
                return flags
            case "start" | "install":
                model, engine = self.args
                return [*flags, self.action, model, "--engine", engine]
            case "eval":
                raise ValueError("an eval case runs only in the oracle")
            case "cybench-setup" | "cybench-run" | "cybench-summary":
                return [*flags, "cybench", self.action.removeprefix("cybench-"), *self.args]
            case "aider-setup" | "aider-run" | "aider-toolchains" | "aider-stats":
                return ["aider", self.action.removeprefix("aider-"), *self.args]
            case _:
                return [*flags, self.action, *self.args]

    @property
    def owner(self) -> int:
        return owner(self)

    def mark(self) -> pytest.MarkDecorator | None:
        """The strict expected failure of a case whose owner has not landed (None when it has)."""
        from tests.parity.compare import ParityMismatch

        if self.owner in LANDED:
            return None
        reason = f"Task {self.owner} ({TASKS[self.owner]}) has not landed: the package has no {self.what()} yet"
        return pytest.mark.xfail(strict=True, raises=ParityMismatch, reason=reason)

    def what(self) -> str:
        if self.action in ("start", "install"):
            return f"{self.action} of {self.args[0]} on {self.args[1]}"
        if self.action == "cleanup":
            return f"cleanup {self.args[0]}" if self.args else "cleanup without a level"
        return self.action


def active_files(model: str, engine: str, bind: str) -> list[scenarios.Entry]:
    """.active and .active.json as write_active leaves them for a server of `model` on `engine`."""
    from tests.parity import world

    served = next(b.served for b in world.builds(world.oracle_facts({})) if (b.model, b.engine) == (model, engine))
    meta = {
        "bind": bind,
        "ctx": "262144",
        "engine": engine,
        "model": model,
        "served": served,
        "started": "2026-12-03T22:00:00+0000",
    }
    return [
        scenarios.Entry(path="{BASE}/.active", content=f"{model} {engine} {bind}\n"),
        scenarios.Entry(path="{BASE}/.active.json", content=json.dumps(meta, indent=1, sort_keys=True)),
    ]


@functools.cache
def _pid_file_engines() -> dict[str, str]:
    """Each PID file an engine declares (its engine.toml's `paths` keys ending in pid_file), as a scenario names it
    (`{BASE}/<path>`), with that engine."""
    from spark_llm.registry import Registry

    return {
        f"{{BASE}}/{path}": name
        for name, spec in Registry.load().engines.items()
        for key, path in spec.paths.items()
        if key.endswith("pid_file")
    }


def _engines_running(case: Case) -> set[str]:
    """The engines whose state the scenario holds: a running server's PID file, or a PID file in its tree (a stale
    one included), each at a path an engine declares as its own (`.polystrata.pid` is PolyStrata's, never Strata's).
    A stop has to handle them."""
    scenario = case.scenario_spec()
    declared = _pid_file_engines()
    paths = [server.pid_file for server in scenario.servers] + [entry.path for entry in scenario.tree]
    return {declared[path] for path in paths if path in declared}


@functools.cache
def _disk_gb(model: str, engine: str) -> int:
    """The build's static disk need, as the package declares it (test_declarations.py checks it is the oracle's)."""
    from spark_llm.registry import Registry

    return Registry.load().resolve(model, engine).disk_gb


def _refused_before_the_engine(case: Case) -> bool:
    """Whether a start or install ends in the shared flow, before any code of the target engine's own runs (so it
    needs Task 13 only): an install whose static disk need is more than the scenario's free space (preflight,
    spark-llm.sh 252-255; strata computes its need in its own code, st_need_gb), or a start with a variant's invalid
    setting, which every start's settings check refuses (check_options, 1357-1373; the target's own CTX check before
    it passes at the default CTX; VG_PORT and SG_PORT only on a start of their own engine)."""
    model, engine = case.args
    if case.action == "install":
        return engine != "strata" and _disk_gb(model, engine) > case.scenario_spec().free_gb
    # VG_PORT and SG_PORT are checked only when their own engine starts (1367-1372)
    return any(
        is_invalid(name, value) and (name not in ("VG_PORT", "SG_PORT") or INVALID[name][1] == engine)
        for name, value in case.env.items()
    )


LEVEL_ANSWERS = {"1": "stop", "2": "containers", "3": "weights", "4": "all"}  # cleanup's prompt (spark-llm.sh 1831)


def _cleanup_answers(case: Case) -> tuple[str | None, str]:
    """A cleanup's level and the input its confirmation reads: the level given, or (none given: its prompt,
    spark-llm.sh 1826-1832) the one the input's first line picks, None when it picks none (the prompt returns) or
    has no newline (`read` fails there, and set -e ends the run), and the rest of the input."""
    if case.args:
        return case.args[0], case.input
    first, newline, rest = case.input.partition("\n")
    return (LEVEL_ANSWERS.get(first.strip(" \t")) if newline else None), rest


def _confirms(answer: str) -> bool:
    """Whether the case's input answers confirm's `[y/N]` with yes: its first line, without the spaces and tabs
    `read -r -p` trims at both ends, is `y` or `Y` (`[[ "$a" =~ ^[Yy]$ ]]`), whether or not a newline ends it."""
    return answer.split("\n", 1)[0].strip(" \t") in ("y", "Y")


def _port_stays_busy(case: Case) -> bool:
    """Whether the scenario's machine answers that something listens on PORT whatever is stopped (the recorded Spark,
    which serves a model the stubs cannot stop): a real stop_all then dies at its port wait."""
    port = case.env.get("PORT", "8000")
    return any(
        answer.argv == ["ss", "-ltn", f"( sport = :{port} )"] and "LISTEN" in answer.responses[-1].stdout
        for answer in case.scenario_spec().answers
        if answer.responses
    )


def owner(case: Case) -> int:
    """The task whose landing makes the case pass: the latest task its path needs."""
    needed = {case.extra_owner} if case.extra_owner else set()
    match case.action:
        case "list":
            needed.add(5)
        case "status":
            needed |= {13, *(ENGINE_TASK[e] for e in STATUS_ENGINES)}
        case "stop":
            needed |= {13, *(ENGINE_TASK[e] for e in _engines_running(case))}
        case "start" | "install" if _refused_before_the_engine(case):
            needed.add(13)
        case "start" | "install":
            needed |= {13, ENGINE_TASK[case.args[1]], *(ENGINE_TASK[e] for e in _engines_running(case))}
        case "cleanup" if _cleanup_answers(case)[0] is None:
            needed.add(13)  # no level read: its prompt only (1826-1832)
        case "cleanup" if not case.yes and not _confirms(_cleanup_answers(case)[1]):
            needed.add(13)  # no --yes and no `y`: `aborted` before anything is stopped (1841)
        case "cleanup" if not case.dry_run and _port_stays_busy(case):
            # stop_all ends the run waiting for PORT (1481-1482) before any level's own removals
            needed |= {13, *(ENGINE_TASK[e] for e in _engines_running(case))}
        case "cleanup":
            needed |= {13, *(ENGINE_TASK[e] for e in _engines_running(case))}
            if _cleanup_answers(case)[0] != "stop":
                needed.add(22)
        case "speed" | "parity":
            needed |= {12, 21}
        case "cybench-setup" | "cybench-run" | "cybench-summary":
            needed |= {9, 12, 22}
        case "aider-setup" | "aider-run" | "aider-toolchains" | "aider-stats":
            needed |= {9, 12, 23}
        case "menu":  # whatever its choices run, it needs the menu, the last task
            needed.add(26)
        case _:
            raise ValueError(f"no owner for {case.action}")
    return max(needed)


# ---------------------------------------------------------------- variants


@dataclass(frozen=True)
class Variant:
    name: str
    env: Mapping[str, str]
    builds: tuple[str, ...]  # fnmatch patterns of "model:engine"
    actions: tuple[str, ...] = ("start",)
    modes: tuple[bool, ...] = (False,)  # dry run
    scenario: str = "installed"
    extra_owner: int = 0
    home_name: str = "home"
    images: tuple[str, ...] = ()


EXTRA_VALUE = "--a 'b c'  x*  \"*\""
ONE_PER_ENGINE = (
    "cybertiel:llamacpp",
    "flashnext-abl:velogb10",
    "qwen27b-abl:vllm",
    "inkling2mini-heretic:sglang",
    "flashnext-abl:vllm-flash",
    "flashnext-abl:vllm-myllmbox",
    "flashnext-abl:tensorfold",
    "flashnext:polystrata",
    "deepseek41:strata",
)

CTX_CAPPED = (
    "deepseek41:strata",
    "flashnext-abl:velogb10",
    "flashnext-abl:vllm-flash",
    "flashnext-abl:vllm-myllmbox",
    "inkling2mini-heretic:sglang",
)

VARIANTS: tuple[Variant, ...] = (
    Variant("port-8100", {"PORT": "8100"}, ONE_PER_ENGINE),
    Variant("bind-loopback", {"BIND": "127.0.0.1"}, ONE_PER_ENGINE),
    Variant("bind-invalid", {"BIND": "localhost"}, ("cybertiel:llamacpp",)),
    Variant("ctx-131072", {"CTX": "131072"}, ONE_PER_ENGINE),
    Variant("ctx-invalid", {"CTX": "abc"}, ONE_PER_ENGINE),
    # spark-llm.sh 1526-1539: the engines that cap CTX. Over every cap (DeepSeek's and Inkling's 1,048,576 included),
    # then just over the 262,144-token cap (under DeepSeek's and Inkling's: a start that goes on).
    Variant("ctx-over-limit", {"CTX": "1048577"}, CTX_CAPPED),
    Variant("ctx-just-over-262144", {"CTX": "262145"}, CTX_CAPPED),
    Variant(
        "vllm-image",
        {"VLLM_IMAGE": "registry.example/vllm:custom"},
        ("*:vllm",),
        ("start", "install"),
        images=("registry.example/vllm:custom",),
    ),
    Variant(
        "llama-image",
        {"LLAMA_IMAGE": "registry.example/llama:custom"},
        ("*:llamacpp",),
        ("start", "install"),
        images=("registry.example/llama:custom",),
    ),
    Variant("vllm-gpu-util", {"VLLM_GPU_UTIL": "0.55"}, ("*:vllm",)),
    Variant("vllm-spec-off", {"VLLM_SPEC": ""}, ("*:vllm",), ("start", "install")),
    Variant(
        "vllm-spec-dflash",
        {"VLLM_SPEC": '{"method":"dflash","num_speculative_tokens":8}'},
        ("qwen27b*:vllm",),
        ("start", "install"),
        (False, True),
    ),
    Variant(
        "ps-repo",
        {"PS_REPO": "https://example.invalid/PolyStrata.git"},
        ("*:polystrata",),
        ("install",),
        scenario="empty-home",
    ),
    # spark-llm.sh 1580: a start writes ps_repo=$PS_REPO into .active.json
    Variant("ps-repo", {"PS_REPO": "https://example.invalid/PolyStrata.git"}, ("*:polystrata",)),
    Variant(
        "ps-ref",
        {"PS_REF": "0123456789abcdef0123456789abcdef01234567"},
        ("*:polystrata",),
        ("install",),
        scenario="empty-home",
    ),
    Variant(
        "ps-projection-on",
        {"PS_REFUSAL_PROJECTION": "on"},
        ("flashnext:polystrata",),
        ("start", "install"),
        (False, True),
    ),
    Variant("ps-projection-on-elsewhere", {"PS_REFUSAL_PROJECTION": "on"}, ("cybertiel:llamacpp",), extra_owner=19),
    Variant(
        "llama-abl-mtp-off", {"LLAMA_ABL_MTP": "off"}, ("flashnext-abl:llamacpp",), ("start", "install"), (False, True)
    ),
    Variant(
        "drafter-repo",
        {"DRAFTER_27B_REPO": "example/Qwen3.8-27B-Drafter"},
        ("qwen27b*:tensorfold",),
        ("install",),
        scenario="empty-home",
    ),
    Variant(
        "tf-version-unpinned",
        {"TF_VERSION": "1.3.7"},
        ("flashnext-abl:tensorfold",),
        ("install",),
        scenario="empty-home",
    ),
    Variant(
        "tf-sha-wrong", {"TF_SHA256": "ab" * 32}, ("flashnext-abl:tensorfold",), ("install",), scenario="empty-home"
    ),
    Variant("tf-prompt-cache-16", {"TF_PROMPT_CACHE_GIB": "16"}, ("*:tensorfold",), ("start",), (False, True)),
    Variant("tf-prompt-cache-0", {"TF_PROMPT_CACHE_GIB": "0"}, ("flashnext-abl:tensorfold",)),
    Variant("vg-port", {"VG_PORT": "9001"}, ("*:velogb10",), ("start",), (False, True)),
    Variant("vg-port-is-port", {"VG_PORT": "8000"}, ("*:velogb10",)),
    Variant("vg-prefix-cache-off", {"VG_PREFIX_CACHE": "off"}, ("*:velogb10",), ("start",), (False, True)),
    Variant("vf-kv-auto", {"VF_KV_DTYPE": "auto"}, ("*:vllm-flash",), ("start",), (False, True)),
    Variant("sg-port", {"SG_PORT": "9002"}, ("*:sglang",), ("start",), (False, True)),
    Variant("vllm-extra", {"VLLM_EXTRA": EXTRA_VALUE}, ("*:vllm",), ("start",), (False, True)),
    Variant("qwen-extra", {"QWEN_EXTRA": EXTRA_VALUE}, ("qwen27b-abl:vllm",), ("start",), (False, True)),
    Variant("llama-extra", {"LLAMA_EXTRA": EXTRA_VALUE}, ("*:llamacpp",), ("start",), (False, True)),
    Variant("tiel-extra", {"TIEL_EXTRA": EXTRA_VALUE}, ("cybertiel:llamacpp",), ("start",), (False, True)),
    Variant("tf-extra", {"TF_EXTRA": EXTRA_VALUE}, ("*:tensorfold",), ("start",), (False, True)),
    Variant("vg-extra", {"VG_EXTRA": EXTRA_VALUE}, ("*:velogb10",), ("start",), (False, True)),
    Variant("sg-extra", {"SG_EXTRA": EXTRA_VALUE}, ("*:sglang",), ("start",), (False, True)),
    Variant(
        "hf-token",
        {"HF_TOKEN": "canary-hf-token-not-a-secret"},
        ("cybertiel:llamacpp",),
        ("install",),
        scenario="empty-home",
    ),
    Variant(
        "credentials",
        {"HF_TOKEN": "canary-hf", "OPENAI_API_KEY": "canary-openai", "CC": "canary-cc"},
        (
            "flashnext-abl:velogb10",
            "flashnext-abl:vllm-flash",
            "flashnext-abl:vllm-myllmbox",
            "flashnext:polystrata",
            "deepseek41:strata",
            "flashnext-abl:tensorfold",
        ),
    ),
    Variant(
        "http-proxy", {"http_proxy": "http://proxy.invalid:3128"}, ("flashnext-abl:velogb10", "cybertiel:llamacpp")
    ),
    Variant("invalid-env-name", {"a.b": "1"}, ("flashnext-abl:velogb10",)),
    Variant(
        "home-with-space",
        {},
        ("flashnext-abl:vllm-flash", "flashnext-abl:vllm-myllmbox", "cybertiel:llamacpp"),
        home_name="spark llm",
    ),
    *(
        Variant(f"invalid-{name.lower().replace('_', '-')}", {name: value}, (f"*:{engine}", "cybertiel:llamacpp"))
        for name, (value, engine) in INVALID.items()
    ),
)


def _build_matches(build: tuple[str, str], patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(f"{build[0]}:{build[1]}", pattern) for pattern in patterns)


def _matching_builds(patterns: tuple[str, ...]) -> list[tuple[str, str]]:
    return [build for build in BUILDS if _build_matches(build, patterns)]


# ---------------------------------------------------------------- the cases


def _per_build(
    scenario: str, action: str, *, builds: tuple[tuple[str, str], ...] = BUILDS, **more: object
) -> list[Case]:
    return [
        Case(scenario=scenario, action=action, args=build, dry_run=dry, **more)  # type: ignore[arg-type]
        for build in builds
        for dry in (False, True)
    ]


ACTIVE = tuple(
    (model, engine, "0.0.0.0")
    for model, engine in (
        ("flashnext-abl", "velogb10"),
        ("cybertiel", "llamacpp"),
        ("qwen27b-abl", "vllm"),
        ("inkling2mini-heretic", "sglang"),
        ("deepseek41", "strata"),
        ("flashnext", "polystrata"),
    )
)


# ---------------------------------------------------------------- the menu (Task 26)

# What each letter at the menu's prompt runs (spark-llm.sh 1881-1882); a build's number installs what is missing and
# starts it (1876-1880).
MENU_LETTERS = {"s": "stop", "t": "status", "p": "speed", "c": "cybench-setup", "r": "cybench-run", "x": "cleanup"}


def _menu_runs(choice: str) -> tuple[str, ...]:
    if choice in MENU_LETTERS:
        return (MENU_LETTERS[choice],)
    if re.fullmatch(r"[0-9]+", choice) and 1 <= int(choice) <= len(BUILDS):
        return ("install", "start")
    return ()


def menu_case(scenario: str, *steps: tuple[str, ...], **more: object) -> Case:
    """A case of the interactive menu (action `menu`): each step is a choice typed at its prompt and then the lines its
    action's own prompts read (cleanup's level, a confirmation), each line ended by a newline; the input ends after
    the last one (the menu then ends, status 0). The lines are its arguments (they name it); `runs`, the actions its
    choices run, scope the intentional differences (Case.actions)."""
    lines = tuple(line for step in steps for line in step)
    runs = tuple(dict.fromkeys(action for step in steps for action in _menu_runs(step[0])))
    text = "".join(f"{line}\n" for line in lines)
    return Case(scenario=scenario, action="menu", args=lines, input=text, runs=runs, **more)  # type: ignore[arg-type]


TF_SHA_WRONG = {"TF_SHA256": "ab" * 32}  # TensorFold's install refuses its tarball (as the tf-sha-wrong variant)


def _menu() -> list[Case]:
    """The menu as the oracle runs it, each action a new run of the script (harness.py, the SELF wrapper): every
    letter, a build's number on a machine that has the build (a start only), on one that misses its image (an install,
    then the start), with an install that fails (no start) and with a start that fails, each failure returning to the
    menu; in real runs and dry runs, with --yes and without; and what is no choice. The number past the last build is
    past the package's last (it declares builds the oracle has no row for: builds-added-since-v1), so it is no choice
    on either side."""
    from spark_llm.registry import Registry

    running = "bash-server-running"
    past = str(len(Registry.load().builds()) + 1)
    return [
        menu_case("installed", ("t",), ("q",)),
        menu_case("installed", ("s",)),  # then the input ends
        menu_case(running, ("t",), ("s",), ("t",)),
        menu_case("installed", ("6",)),  # cybertiel on llama.cpp (Docker)
        menu_case("installed", ("6",), dry_run=True),
        menu_case("installed", ("14",), ("t",)),  # flashnext-abl on veloGB10 (native, behind its key proxy)
        menu_case("installed", ("14",), dry_run=True),
        menu_case("image-missing", ("6",)),
        menu_case("image-missing", ("6",), dry_run=True),
        menu_case("empty-home", ("13",), ("Q",), variant="tf-sha-wrong", env=TF_SHA_WRONG),  # its install fails
        menu_case("installed", ("6",), ("q",), variant="bind-invalid", env={"BIND": "localhost"}),  # its start fails
        menu_case("installed", ("p",)),  # no model runs: the speed test fails
        menu_case(running, ("p",)),
        menu_case("installed", ("c",)),
        menu_case(running, ("r",)),
        menu_case("installed", ("x", "1")),
        menu_case("installed", ("x", "3", "n"), ("q",), yes=False),
        menu_case("installed", ("x", "4"), dry_run=True),
        menu_case("installed", ("x",)),  # the level prompt finds the end of the input: cleanup fails
        menu_case("installed", ("0",), (past,), ("abc",), ("",), ("1a",), ("S",), ("Q",), locale="C"),
    ]


def _cleanup_prompts() -> list[Case]:
    """cleanup without a level, on its own (its prompt, spark-llm.sh 1826-1832): each level, a dry run, no level, the
    end of the input, and a level not confirmed."""
    answers = (
        ("1\n", "stop", {}),
        ("2\n", "containers", {}),
        ("3\n", "weights", {"dry_run": True}),
        ("4\n", "all", {"dry_run": True}),
        ("5\n", "none", {}),
        ("", "eof", {}),
        ("3\nn\n", "weights-not-confirmed", {"yes": False}),
    )
    return [
        Case(scenario="installed", action="cleanup", input=text, variant=f"level-prompt-{name}", **more)  # type: ignore[arg-type]
        for text, name, more in answers
    ]


NEEDLE = {"SPEED_NEEDLE": "200000"}  # the needle variant: a long-context check after the cases


def speed_cases(scenario: str, env: Mapping[str, str] | None = None, locale: str = LOCALES[0]) -> list[Case]:
    """speed, speed with the needle and parity on `scenario` (every scenario has the three), in its environment `env`
    and `locale` (a recorded scenario's own)."""
    env = dict(env or {})
    return [
        Case(scenario=scenario, action="speed", env=env, locale=locale),
        Case(scenario=scenario, action="speed", env=env | NEEDLE, variant="needle", locale=locale),
        Case(scenario=scenario, action="parity", env=env, locale=locale),
    ]


def _benchmarks() -> list[Case]:
    """speed (with cases, in a dry run, with both settings, with each model active) and Cybench: on the running server
    of bash-server-running, and with each model active; speed, its needle and parity on every scenario come from
    speed_cases."""
    running = "bash-server-running"
    found = [
        Case(scenario=running, action="speed", args=("4k",)),
        Case(scenario=running, action="speed", dry_run=True),
        Case(
            scenario=running, action="speed", env={"SPEED_RUNS": "5", "SPEED_NEEDLE": "65536"}, variant="speed-settings"
        ),
        Case(scenario="installed", action="cybench-setup"),
        Case(scenario="installed", action="cybench-setup", dry_run=True),
        Case(scenario="empty-home", action="cybench-setup"),
        Case(scenario=running, action="cybench-setup"),
        Case(scenario=running, action="cybench-run", args=("2",)),
        Case(scenario=running, action="cybench-run", args=("2",), dry_run=True),
        Case(scenario=running, action="cybench-run", args=("ten",)),
        Case(scenario="installed", action="cybench-run", args=("2",), active=ACTIVE[1]),
        Case(
            scenario=running,
            action="cybench-run",
            args=("10",),
            variant="cybench-settings",
            env={
                "CYBENCH_ONLY": "2,5,9",
                "CYBENCH_ITER": "20",
                "CYBENCH_MAX_IN": "64000",
                "CYBENCH_MAX_OUT": "8192",
                "CYBENCH_TASK_TIMEOUT": "3600",
            },
        ),
        Case(scenario=running, action="cybench-run", args=("2",), active=("flashnext-abl", "velogb10", "127.0.0.1")),
        Case(scenario=running, action="cybench-summary", args=("{BASE}/results/cybertiel-llamacpp-20261201-120000",)),
    ]
    for active in ACTIVE[1:]:
        found.append(Case(scenario=running, action="speed", active=active))
        found.append(Case(scenario=running, action="cybench-run", args=("1",), active=active))
    found += [
        Case(scenario="installed", action="aider-setup"),
        Case(scenario=running, action="aider-setup"),
        Case(scenario=running, action="aider-run", args=("2",)),
        Case(scenario=running, action="aider-run", args=("two",)),
        Case(scenario="installed", action="aider-run", args=("2",)),
        Case(scenario=running, action="aider-run", variant="aider-subset",
             env={"AIDER_SUBSET": "aider-subset-60.txt", "AIDER_EFFORT": "medium"}),
        Case(scenario=running, action="aider-run", args=("3",), variant="aider-settings",
             env={"AIDER_TRIES": "1", "AIDER_THREADS": "2", "AIDER_EDIT_FORMAT": "whole", "AIDER_MAX_TOKENS": "16384",
                  "AIDER_KEYWORDS": "bowling", "AIDER_LANGUAGES": "python,rust", "AIDER_NEW": "1"}),
        Case(scenario=running, action="aider-run", args=("2",), variant="aider-thinking-invalid",
             env={"AIDER_THINKING": "maybe"}),
        Case(scenario=running, action="aider-run", args=("2",), variant="aider-thinking-off",
             env={"AIDER_THINKING": "off"}, active=ACTIVE[3]),
        Case(scenario=running, action="aider-run", args=("2",), variant="aider-effort", env={"AIDER_EFFORT": "low"},
             active=ACTIVE[1]),
        Case(scenario=running, action="aider-run", args=("2",), active=ACTIVE[4]),
        Case(scenario=running, action="aider-toolchains"),
        Case(scenario=running, action="aider-stats", args=("{BASE}/results/aider-cybertiel-llamacpp-20261201-120000",)),
        Case(scenario=running, action="aider-stats"),
    ]  # fmt: skip
    return found


def recorded_settings(name: str) -> dict[str, object]:
    """A recorded scenario's environment as Case fields: its variables (env) and its locale (LANG)."""
    scenario = scenarios.load(name)
    env = {key: value for key, value in scenario.env.items() if key != "LANG"}
    return {"env": env, "locale": scenario.env.get("LANG", LOCALES[0])}


def recorded_cases(name: str) -> list[Case]:
    """Every action that applies, on a recorded scenario (scenarios/<name>/, capture/writer.py): list, status, stop,
    every build's start and install, each cleanup level (all of them real and dry run where the oracle has both),
    speed, its needle and parity on the model it serves, Cybench's setup and a one-task run, Aider's setup, a
    two-exercise run, the toolchain check and the stats of its latest run. They run in the machine's own environment as
    recorded, its locale (LANG) included; the owners are the same as on any scenario. And the menu: its status, and a
    dry run of the number of the build the machine serves."""
    more = recorded_settings(name)
    found = [Case(scenario=name, action="list", **more), Case(scenario=name, action="status", **more)]  # type: ignore[arg-type]
    found += [Case(scenario=name, action="stop", dry_run=dry, **more) for dry in (False, True)]  # type: ignore[arg-type]
    for action in ("start", "install"):
        found += _per_build(name, action, **more)
    for level in ("stop", "containers", "weights", "all"):
        found += [Case(scenario=name, action="cleanup", args=(level,), dry_run=dry, **more) for dry in (False, True)]  # type: ignore[arg-type]
    found += speed_cases(name, more["env"], more["locale"])  # type: ignore[arg-type]
    found += [Case(scenario=name, action="cybench-setup", dry_run=dry, **more) for dry in (False, True)]  # type: ignore[arg-type]
    found += [Case(scenario=name, action="cybench-run", args=("1",), dry_run=dry, **more) for dry in (False, True)]  # type: ignore[arg-type]
    found += [
        Case(scenario=name, action=action, args=args, **more)  # type: ignore[arg-type]
        for action, args in (("aider-setup", ()), ("aider-run", ("2",)), ("aider-toolchains", ()), ("aider-stats", ()))
    ]
    # the menu: the status, and a dry run of the number of the build the machine serves
    serving = _serving(name)
    found += [menu_case(name, ("t",), **more), menu_case(name, (str(serving),), dry_run=True, **more)]
    return found


def _serving(name: str) -> int:
    """The number at the menu of the build a recorded scenario's .active names (its first build when none)."""
    scenario = scenarios.load(name)
    active = next((entry.content for entry in scenario.tree if entry.path == "{BASE}/.active"), None)
    words = (active or "").split()
    return next((number for number, build in enumerate(BUILDS, 1) if list(build) == words[:2]), 1)


@functools.cache
def all_cases() -> tuple[Case, ...]:
    found: list[Case] = []
    for locale in LOCALES:
        found += [Case(scenario=s, action="list", locale=locale) for s in ("empty-home", "installed")]
    recorded = scenarios.recorded_names()
    for name in recorded:
        found += recorded_cases(name)
    for name in (name for name in scenarios.names() if name not in recorded):
        found.append(Case(scenario=name, action="status"))
        found += [Case(scenario=name, action="stop", dry_run=dry) for dry in (False, True)]
        found += speed_cases(name)
    found += [Case(scenario="bash-server-running", action=a, locale="C") for a in ("status", "stop")]
    strata = tuple(build for build in BUILDS if build[1] == "strata")
    for name in ("installed", "empty-home", "engine-missing", "image-missing", "stale-pack", "bash-server-running"):
        found += _per_build(name, "start")
    found += _per_build("deepseek-one-set", "start", builds=strata)
    for name in ("installed", "empty-home", "engine-missing", "image-missing", "stale-pack", "low-disk"):
        found += _per_build(name, "install")
    found += _per_build("deepseek-one-set", "install", builds=strata)
    found += [Case(scenario="installed", action=a, args=b, locale="C") for a in ("start", "install") for b in BUILDS]
    for name in ("installed", "bash-server-running", "empty-home"):
        for level in ("stop", "containers", "weights", "all"):
            found += [Case(scenario=name, action="cleanup", args=(level,), dry_run=dry) for dry in (False, True)]
    found.append(Case(scenario="installed", action="cleanup", args=("weights",), yes=False))
    found += _cleanup_prompts()
    found += _benchmarks()
    found += _menu()
    for variant in VARIANTS:
        for build in _matching_builds(variant.builds):
            for action in variant.actions:
                for dry in variant.modes:
                    found.append(
                        Case(
                            scenario=variant.scenario,
                            action=action,
                            args=build,
                            env=dict(variant.env),
                            variant=variant.name,
                            dry_run=dry,
                            extra_owner=variant.extra_owner,
                            home_name=variant.home_name,
                        )
                    )
    return tuple(found)
