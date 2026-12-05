"""The Lifecycle: the shared start, install, stop, status and cleanup flows, in the oracle's order (spark-llm.sh
install_model 285-305, start_model 1521-1566, stop_all 1469-1483, status 1629-1645, cleanup 1827-1854).

The order tests run the oracle's own flow in bash with every step it calls replaced by one that records its name, and
the package's flow with spy engines and the shared steps replaced the same way: the two lists of steps must be the
same, for every build of the oracle and in both modes."""

import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core import lifecycle as lifecycle_module
from spark_llm.core.engine import Engine, ExtraDownload, Launch, Prepared, UnwiredEngine
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.schema import Build
from spark_llm.settings import Settings
from tests.fakes import ConsoleLine
from tests.unit.machine import HOME, USER, Machine, machine, registry
from tests.unit.oracle_shell import BASE as ORACLE_BASE
from tests.unit.oracle_shell import oracle_calls, oracle_rows, run_oracle

BUILDS = [(row[0], row[1]) for row in oracle_rows()]
START_FUNCTIONS = ("vllm_start", "llama_start", "ps_start", "st_start", "tf_start", "vg_start", "vf_start", "vm_start",
                   "sg_start")  # fmt: skip
INSTALL_FUNCTIONS = ("ps_install", "st_install", "tf_install", "vg_install", "vf_install", "vm_install", "sg_install")

# The oracle's steps, replaced: each records its name (the start functions as "start", the 1546 prepare functions
# as "prepare", vg_check_ctx as "after_ready"); `run` records a docker pull as "install" (vllm's and llamacpp's
# install is that one line) and a drafter download as "extra".
PRELUDE = "\n".join(
    [
        'rec(){ printf "%s\\n" "$*" >> "$EVENTS"; }',
        "check_bind(){ rec check_bind; }",
        "need_docker(){ rec need_docker; }",
        "check_options(){ rec check_options; }",
        'missing_for(){ rec missing_for; if [ -n "${MISSING:-}" ]; then printf "%s\\n" "$MISSING"; fi; }',
        "set_model_args(){ rec set_model_args; MODEL_ARGS=(); }",
        "make_dirs(){ rec make_dirs; }",
        "ensure_key(){ rec ensure_key; }",
        "ps_config(){ rec prepare; }",
        "st_config(){ rec prepare; }",
        "vllm_auth_module(){ rec prepare; }",
        "stop_all(){ rec stop_all; }",
        *(f"{name}(){{ rec start; }}" for name in START_FUNCTIONS),
        "wait_ready(){ rec wait_ready; }",
        "vg_check_ctx(){ rec after_ready; }",
        "write_active(){ rec write_active; }",
        "disk_gb(){ rec disk_gb; echo 1; }",
        "preflight(){ rec preflight; }",
        "hf_cli(){ rec hf_cli; }",
        "download(){ rec download; }",
        *(f"{name}(){{ rec install; }}" for name in INSTALL_FUNCTIONS),
        'run(){ case "$*" in "docker pull "*) rec install ;; *" download "*) rec extra ;; *) rec "run $*" ;; esac; }',
        "say(){ :; }",
    ]
)


def oracle_steps(call: str, tmp_path: Path, env: dict[str, str] | None = None) -> tuple[int, str, list[str]]:
    """`call` in the oracle with its steps replaced: its status, its output, and the steps in order."""
    events = tmp_path / "events"
    events.write_text("")
    [(status, output)] = oracle_calls([call], env={"EVENTS": str(events), **(env or {})}, prelude=PRELUDE)
    return status, output, events.read_text().splitlines()


def with_implicit_steps(steps: list[str]) -> list[str]:
    """The oracle's steps with the two places every engine's hook runs made explicit: the `case` after ensure_key
    (1546) is the prepare step (an engine without an arm prepares nothing), and the `if` after wait_ready (1564) the
    after-ready step (an engine other than velogb10 checks nothing)."""
    found: list[str] = []
    for index, step in enumerate(steps):
        found.append(step)
        following = steps[index + 1] if index + 1 < len(steps) else ""
        if step == "ensure_key" and following != "prepare":
            found.append("prepare")
        if step == "wait_ready" and following != "after_ready":
            found.append("after_ready")
    return found


class Spy(Engine):
    """An engine that records each hook the Lifecycle calls (a name per oracle step) and does nothing else."""

    def __init__(self, m: Machine, name: str, events: list[str], missing: tuple[str, ...] = ()) -> None:
        super().__init__(m.ctx, m.ctx.registry.engines[name])
        self.events = events
        self._missing = missing

    def check_settings(self, target: Build) -> None:
        self.events.append(f"check_options {self.name}")

    def context(self, build: Build) -> str:
        self.events.append("context")
        return "4096"

    def missing(self, build: Build) -> list[str]:
        self.events.append("missing_for")
        return list(self._missing)

    def model_args(self, build: Build) -> list[str]:
        self.events.append("set_model_args")
        return ["--flag"]

    def need_gb(self, build: Build) -> int:
        self.events.append("disk_gb")
        return 1

    def download(self, build: Build) -> None:
        if self.name != "strata":  # strata's download does nothing: its install fetches its pinned files (G9)
            self.events.append("download")

    def extra_downloads(self, build: Build) -> list[ExtraDownload]:
        drafter = build.options.get("drafter")
        if not isinstance(drafter, str) or (build.engine == "vllm" and "dflash" not in self.setting("VLLM_SPEC")):
            return []
        return [ExtraDownload("DFlash2 drafter", "z-lab/Qwen3.8-27B-DFlash2", None, HOME / "models" / drafter)]

    def install(self, build: Build) -> None:
        self.events.append("install")

    def prepare(self, build: Build, prepared: Prepared) -> Prepared:
        self.events.append("prepare")
        assert prepared == Prepared("4096", ["--flag"])
        return prepared

    def preview(self, build: Build, prepared: Prepared) -> None:
        self.events.append("start")

    def launch(self, build: Build, prepared: Prepared) -> Launch:
        self.events.append("start")
        return Launch("llm-x")

    def check_alive(self, build: Build, launch: Launch) -> None:
        self.events.append("check_alive")

    def after_ready(self, build: Build, prepared: Prepared) -> None:
        self.events.append("after_ready")

    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        self.events.append("run_config")
        return {}

    def stop(self) -> None:
        self.events.append(f"stop {self.name}")


class SpyLock:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def acquire(self) -> None:
        self.events.append("lock")


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """The package's shared steps, replaced by ones that record their oracle names."""
    events: list[str] = []

    class Containers:
        def __init__(self, ctx: object) -> None: ...

        def need_docker(self) -> None:
            events.append("need_docker")

    class ApiKey:
        def __init__(self, ctx: object) -> None: ...

        def ensure(self) -> None:
            events.append("ensure_key")

    class ActiveState:
        def __init__(self, ctx: object) -> None: ...

        def write(self, build: Build, context: str, run_config: Callable[[], object]) -> None:
            events.append("write_active")
            run_config()

    class Downloads:
        def __init__(self, ctx: object) -> None: ...

        def preflight(self, spec: object, need_gb: int) -> None:
            events.append("preflight")

        def ensure_hf_cli(self) -> None:
            events.append("hf_cli")

        def hf_fetch(self, repo: str, local_dir: Path, *, revision: str | None = None) -> None:
            events.append("extra")

    def wait_ready(ctx: object, **kwargs: object) -> None:
        events.append("wait_ready")

    monkeypatch.setattr(lifecycle_module, "Containers", Containers)
    monkeypatch.setattr(lifecycle_module, "ApiKey", ApiKey)
    monkeypatch.setattr(lifecycle_module, "ActiveState", ActiveState)
    monkeypatch.setattr(lifecycle_module, "Downloads", Downloads)
    monkeypatch.setattr(lifecycle_module, "wait_ready", wait_ready)
    monkeypatch.setattr(lifecycle_module, "make_dirs", lambda ctx: events.append("make_dirs"))
    monkeypatch.setattr(Lifecycle, "stop_all", lambda self: events.append("stop_all"))
    monkeypatch.setattr(Settings, "check_bind", lambda self: events.append("check_bind"))
    yield events


def spies(m: Machine, events: list[str], missing: tuple[str, ...] = ()) -> list[Engine]:
    return [Spy(m, name, events, missing) for name in m.ctx.registry.engines]


def package_steps(events: list[str]) -> list[str]:
    """The package's steps as the oracle names them: every engine's settings check is one check_options step (the
    oracle checks them all in one function, the package engine by engine, in registry order); the context step is
    left out (the oracle checks CTX inline, without a function: test_context_comes_before_need_docker), and so is
    the lock (new: test_start_takes_the_lock_once_the_state_folder_is_made)."""
    found: list[str] = []
    for event in events:
        name = "check_options" if event.startswith("check_options ") else event
        if name in ("context", "lock", "run_config", "check_alive") or (
            name == "check_options" and found[-1:] == [name]
        ):
            continue
        found.append(name)
    return found


# ---------------------------------------------------------------- start


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize(("model", "engine"), BUILDS)
def test_start_order_matches_oracle(model: str, engine: str, dry_run: bool, steps: list[str], tmp_path: Path) -> None:
    m = machine(dry_run=dry_run)
    events = steps

    Lifecycle(m.ctx, spies(m, events), lock=SpyLock(events)).start(model, engine)
    status, _, oracle = oracle_steps(f"DRY={int(dry_run)}; start_model {model} {engine}", tmp_path)

    assert status == 0
    assert package_steps(events) == with_implicit_steps(oracle)


def test_start_calls_every_engines_settings_check_in_registry_order(steps: list[str]) -> None:
    m = machine()

    Lifecycle(m.ctx, spies(m, steps), lock=SpyLock(steps)).start("cybertiel", "llamacpp")

    checks = [event.removeprefix("check_options ") for event in steps if event.startswith("check_options ")]
    assert checks == list(registry().engines)
    assert steps.index("context") < steps.index("need_docker") < steps.index("check_options polystrata")


def test_start_takes_the_lock_once_the_state_folder_is_made(steps: list[str]) -> None:
    # The oracle first makes the state folder at make_dirs (1543): the lock (which makes {BASE}/.bench.lock) comes
    # no earlier, so a start refused before it leaves no state folder behind.
    m = machine()

    Lifecycle(m.ctx, spies(m, steps), lock=SpyLock(steps)).start("flashnext-abl", "velogb10")

    assert steps[steps.index("make_dirs") + 1 : steps.index("make_dirs") + 3] == ["lock", "ensure_key"]


@pytest.mark.parametrize(("model", "engine"), [("cybertiel", "llamacpp"), ("flashnext-abl", "velogb10")])
def test_missing_fails_before_stop_all(model: str, engine: str, steps: list[str], tmp_path: Path) -> None:
    m = machine()
    missing = ("weights (/x)", "image y")

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, spies(m, steps, missing), lock=SpyLock(steps)).start(model, engine)
    status, output, oracle = oracle_steps(f"start_model {model} {engine}", tmp_path, {"MISSING": "\n".join(missing)})

    assert f"error: {raised.value}" == output
    assert str(raised.value) == f"cannot start {model} on {engine}, missing: weights (/x); image y (run --install " \
        f"{model} --engine {engine})"  # fmt: skip
    assert (status, package_steps(steps)) == (1, oracle)
    assert "stop_all" not in steps and "make_dirs" not in steps and "lock" not in steps


@pytest.mark.parametrize(("model", "engine"), [("cybertiel", "llamacpp"), ("flashnext-abl", "velogb10")])
def test_dry_run_missing_message(model: str, engine: str, steps: list[str], tmp_path: Path) -> None:
    m = machine(dry_run=True)
    missing = ("GGUF weights (/x)", "image y")

    Lifecycle(m.ctx, spies(m, steps, missing)).start(model, engine)
    status, output, oracle = oracle_steps(
        f"DRY=1; say(){{ printf '%s\\n' \"$*\"; }}; start_model {model} {engine}",
        tmp_path,
        {"MISSING": "\n".join(missing)},
    )

    assert m.console.lines == [ConsoleLine("say", output)]
    assert output == f"(dry run: {model} on {engine} is not installed yet; missing: GGUF weights (/x); image y)"
    assert (status, package_steps(steps)) == (0, oracle)


def test_start_passes_context_and_model_args_to_the_run_config_and_active_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = machine()
    seen: dict[str, object] = {}

    class ActiveState:
        def __init__(self, ctx: object) -> None: ...

        def write(self, build: Build, context: str, run_config: Callable[[], dict[str, str]]) -> None:
            seen.update(build=build, context=context, config=run_config())

    def wait_ready(ctx: object, **kwargs: object) -> None:
        seen.update(kwargs)

    class Engine(Spy):
        def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
            return {"context": prepared.context, "args": " ".join(prepared.model_args), "c": str(launch.container)}

    monkeypatch.setattr(lifecycle_module, "ActiveState", ActiveState)
    monkeypatch.setattr(lifecycle_module, "wait_ready", wait_ready)
    monkeypatch.setattr(Lifecycle, "stop_all", lambda self: None)
    events: list[str] = []
    m.files.add_file(HOME / ".api_key", "sk-local-x\n", mode=0o600)

    Lifecycle(m.ctx, [Engine(m, name, events) for name in registry().engines]).start("flashnext-abl", "velogb10")

    assert seen["context"] == "4096"
    assert seen["config"] == {"context": "4096", "args": "--flag", "c": "llm-x"}
    assert (seen["model"], seen["served"], seen["engine_name"]) == ("flashnext-abl", "Qwen3.8-Flash-Next-Uncensored",
                                                                    "velogb10")  # fmt: skip
    assert seen["must_refuse"] == registry().engines["velogb10"].must_refuse_extra


def test_an_unwired_engine_says_what_the_oracle_says(steps: list[str]) -> None:
    m = machine()
    engines = [UnwiredEngine(m.ctx, spec) for spec in registry().engines.values()]

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, engines).start("inkling2mini-heretic", "sglang")

    assert str(raised.value) == (
        "cannot start inkling2mini-heretic on sglang, missing: engine 'sglang' (not wired into this script) (run "
        "--install inkling2mini-heretic --engine sglang)"
    )
    with pytest.raises(SparkLlmError, match=r"^engine 'sglang' is not wired into install_model$"):
        engines[7].install(registry().resolve("inkling2mini-heretic"))


# ---------------------------------------------------------------- install


@pytest.mark.parametrize("variant", [{}, {"VLLM_SPEC": '{"method":"dflash","num_speculative_tokens":8}'}],
                         ids=["default", "dflash"])  # fmt: skip
@pytest.mark.parametrize(("model", "engine"), BUILDS)
def test_install_order_matches_oracle(
    model: str, engine: str, variant: dict[str, str], steps: list[str], tmp_path: Path
) -> None:
    m = machine(variant)

    Lifecycle(m.ctx, spies(m, steps), lock=SpyLock(steps)).install(model, engine)
    status, _, oracle = oracle_steps(f"install_model {model} {engine}", tmp_path, variant)

    assert status == 0
    lock = steps.index("lock")
    assert steps[lock - 1] == "preflight"  # the oracle made the state folder in preflight's make_dirs
    assert [step for step in steps if step != "lock"] == oracle
    assert m.console.texts("say")[-1] == f"Installed {model} ({engine})"


def test_install_says_each_extra_download(steps: list[str]) -> None:
    m = machine({"VLLM_SPEC": "dflash"})

    Lifecycle(m.ctx, spies(m, steps)).install("qwen27b", "vllm")

    assert m.console.texts("say") == [
        "Downloading the DFlash2 drafter (z-lab/Qwen3.8-27B-DFlash2)",
        "Installed qwen27b (vllm)",
    ]


# ---------------------------------------------------------------- stop_all


def test_stop_all_sweeps_containers_once_then_stops_every_engine_in_registry_order() -> None:
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "llm-qwen\npg-dev\nllm-cybertiel\n")
    m.commands.answer(
        ["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"], "llm-cybertiel\n"
    )
    busy = [True, False]
    m.processes.port_listening = lambda port: port == "8000" and busy.pop(0)  # type: ignore[method-assign]
    m.files.add_file(HOME / ".active", "cybertiel llamacpp 0.0.0.0\n")
    m.files.add_file(HOME / ".active.json", "{}")
    events: list[str] = []

    Lifecycle(m.ctx, spies(m, events)).stop_all()

    assert m.console.texts("say") == ["Stopping llm-cybertiel", "Stopping llm-qwen"]
    assert [" ".join(run.argv) for run in m.commands.runs] == ["docker rm -f llm-cybertiel", "docker rm -f llm-qwen"]
    assert events == [f"stop {name}" for name in registry().engines]
    assert not m.files.exists(HOME / ".active") and not m.files.exists(HOME / ".active.json")
    assert m.clock.sleeps == [1]


def test_stop_all_without_docker_skips_the_sweep_and_dies_when_the_port_stays_busy() -> None:
    m = machine({"PORT": "8100"})
    m.processes.listening.add("8100")

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, spies(m, [])).stop_all()

    assert str(raised.value) == "port 8100 is still in use after stopping everything (ss -ltnp to see by what)"
    assert m.clock.sleeps == [1] * 60
    assert [call.name for call in m.commands.calls] == ["docker"]  # `command -v docker` only: no sweep


def test_stop_all_under_dry_run_keeps_the_active_files_and_skips_the_port_wait() -> None:
    m = machine(dry_run=True)
    m.files.add_file(HOME / ".active", "cybertiel llamacpp 0.0.0.0\n")
    m.processes.listening.add("8000")

    Lifecycle(m.ctx, spies(m, [])).stop_all()

    assert m.files.exists(HOME / ".active")
    assert m.clock.sleeps == []


# ---------------------------------------------------------------- cleanup


@pytest.mark.parametrize("home", ["/home/ada", "/home/ada/"])
def test_cleanup_all_refuses_home(home: str) -> None:
    m = machine({"SPARK_LLM_HOME": home, "HOME": "/home/ada"})

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, spies(m, [])).cleanup("all")

    # The state folder is a Path since Task 2: a trailing slash of SPARK_LLM_HOME is not kept in what it prints
    # (listed: differences.toml, home-trailing-slash).
    assert str(raised.value) == "refusing to delete '/home/ada': point SPARK_LLM_HOME at a folder of its own"
    assert m.commands.calls == [] and m.console.lines == []


@pytest.mark.parametrize("home", ["/home/ada", "/srv/spark-llm"])
def test_cleanup_all_refuses_home_when_home_is_unset(home: str) -> None:
    # A non-interactive bash leaves HOME unset when the environment has none (checked on the Spark's bash 5.2.21:
    # `env -u HOME bash -c 'echo "[$HOME]"; env | grep -c ^HOME='` prints `[]` and 0, and a child sees no HOME), so the
    # oracle's guard `case "${BASE%/}" in ""|"${HOME%/}")` (spark-llm.sh 1838) stops on `HOME: unbound variable`
    # (set -u, status 1 in the script) before anything is deleted, whatever the state folder: the parity tier runs
    # that on bash 5.2 (tests/parity/test_harness.py, test_the_oracles_cleanup_all_stops_when_home_is_unset). The
    # Mac's bash 3.2 expands an unbound variable in a case pattern to nothing and goes on, so it is not the reference
    # here. The package refuses there too (listed: differences.toml, cleanup-all-home-unset: the message, status 1).
    m = machine({"SPARK_LLM_HOME": home})
    env = {name: value for name, value in m.ctx.settings.env.items() if name != "HOME"}
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"env": env}))

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, spies(m, [])).cleanup("all")

    assert (
        str(raised.value) == f"refusing to delete '{home}': HOME is not set, so it cannot be told from your home folder"
    )
    assert m.commands.calls == [] and m.console.lines == []


def test_cleanup_refuses_an_unknown_level() -> None:
    m = machine()

    with pytest.raises(SparkLlmError, match=r"^unknown cleanup level 'some' \(stop, containers, weights or all\)$"):
        Lifecycle(m.ctx, spies(m, [])).cleanup("some")


def test_cleanup_aborts_without_a_yes(steps: list[str]) -> None:
    m = machine()
    m.commands.answer(["du", "-sh", str(HOME), str(HOME / "logs")], f"8.0K\t{HOME}\n4.0K\t{HOME}/logs\n")
    m.console.script_confirm("Proceed with cleanup level 'weights'? This cannot be undone.", False)

    Lifecycle(m.ctx, spies(m, steps)).cleanup("weights")

    assert m.console.lines[:3] == [
        ConsoleLine("say", "Current usage:"),
        ConsoleLine("info", f"  8.0K\t{HOME}"),
        ConsoleLine("info", f"  4.0K\t{HOME}/logs"),
    ]
    assert m.console.lines[-1] == ConsoleLine("info", "aborted")
    assert "stop_all" not in steps


def test_cleanup_weights_removes_every_weight_folder_in_one_rm() -> None:
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.console.script_confirm("Proceed with cleanup level 'weights'? This cannot be undone.", True)
    m.commands.answer(["du", "-sh", str(HOME), str(HOME / "logs")], "")

    class Images(Spy):
        def images(self) -> dict[str, str]:  # type: ignore[override]
            return {"pulled/x:1": "pulled", "built/y:1": "built", "base/z:1": "base"} if self.name == "vllm" else {}

        def weight_dirs(self) -> list[Path]:
            return [HOME / f"{self.name}-weights"] if self.name in ("polystrata", "sglang") else []

    lifecycle = Lifecycle(m.ctx, [Images(m, name, []) for name in registry().engines])
    lifecycle.stop_all = lambda: None  # type: ignore[method-assign]
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "")  # never asked: the benchmarks' (Task 21)

    lifecycle.cleanup("weights")

    assert [(" ".join(run.argv), run.quiet.value) for run in m.commands.runs] == [
        ("docker rmi pulled/x:1", "all"),
        ("docker rmi built/y:1", "all"),
        (f"rm -rf {HOME}/models {HOME}/polystrata-weights {HOME}/sglang-weights", "none"),
    ]
    assert m.commands.unused() == [("query", ["docker", "ps", "-a", "--format", "{{.Names}}"], None, None)]


# ---------------------------------------------------------------- status


class Owning(Spy):
    """A spy whose engine has status lines and folders, as velogb10 and polystrata have."""

    def status_lines(self) -> list[str]:
        return [f"{self.name}: not running"] if self.name in ("polystrata", "velogb10") else []

    def owned_dirs(self) -> list[Path]:
        return [HOME / self.name] if self.name in ("polystrata", "velogb10") else []


def test_status_lists_containers_engine_lines_active_memory_and_disk() -> None:
    # status (spark-llm.sh 1629-1645): docker ps prints each container itself; the engines' lines in registry order;
    # one du over models/* and every engine's folders that exist; the key file.
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "llm-qwen\n")
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])
    m.commands.answer(["docker", "ps", "-a", "--filter", "name=^/?llm-qwen$", "--format",
                       "  {{.Names}}  {{.Status}}  {{.Image}}"], "  llm-qwen  Exited (0)  img\n")  # fmt: skip
    m.commands.answer(["free", "-g"], "  total used\nMem: 119 12\nSwap: 0 0\n")
    m.files.add_file(HOME / ".active", "cybertiel llamacpp 0.0.0.0\n\n")
    m.files.add_dir(HOME / "models" / "a")
    m.files.add_dir(HOME / "velogb10")
    du = ["du", "-sh", str(HOME / "models" / "a"), str(HOME / "velogb10")]
    m.commands.answer(du, f"4.0K\t{HOME}/models/a\n8.0K\t{HOME}/velogb10\n")

    Lifecycle(m.ctx, [Owning(m, name, []) for name in registry().engines]).status()

    assert m.console.lines == [
        ConsoleLine("say", "Containers"),
        ConsoleLine("out", "  llm-qwen  Exited (0)  img\n"),
        ConsoleLine("say", "polystrata: not running"),
        ConsoleLine("say", "velogb10: not running"),
        ConsoleLine("say", "Active: cybertiel llamacpp 0.0.0.0"),
        ConsoleLine("say", "Memory"),
        ConsoleLine("info", "  total used"),
        ConsoleLine("info", "Mem: 119 12"),
        ConsoleLine("say", "Disk"),
        ConsoleLine("out", f"4.0K\t{HOME}/models/a\n8.0K\t{HOME}/velogb10\n"),
        ConsoleLine("info", f"API key file: {HOME}/.api_key"),
    ]
    assert [(c.argv[:2], c.show_stdout, c.show_stderr) for c in m.commands.queries][2:] == [
        (["docker", "ps"], True, True), (["free", "-g"], False, True), (["du", "-sh"], True, False),
    ]  # fmt: skip


def test_status_without_docker_models_or_an_active_model() -> None:
    m = machine()
    m.commands.answer(["free", "-g"], "")

    Lifecycle(m.ctx, spies(m, [])).status()

    assert m.console.lines == [
        ConsoleLine("say", "Containers"),
        ConsoleLine("info", "  (docker is not installed)"),
        ConsoleLine("say", "Active: none"),
        ConsoleLine("say", "Memory"),
        ConsoleLine("say", "Disk"),
        ConsoleLine("info", "  no models installed"),
        ConsoleLine("info", f"API key file: {HOME}/.api_key"),
    ]


def test_status_with_docker_and_no_container_says_none() -> None:
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"])
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])
    m.commands.answer(["free", "-g"], "")

    Lifecycle(m.ctx, spies(m, [])).status()

    assert m.console.lines[1] == ConsoleLine("info", "  none")


# ---------------------------------------------------------------- cleanup levels


def yes_machine(env: dict[str, str] | None = None, *, dry_run: bool = False) -> Machine:
    m = machine({"PATH": "/usr/bin", **(env or {})}, dry_run=dry_run, which={"docker": "/usr/bin/docker"})
    object.__setattr__(m.console, "_yes", True)
    m.commands.answer(["du", "-sh", str(HOME), str(HOME / "logs")], "", repeat=True)
    return m


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_cleanup_all_removes_the_state_folder_after_the_weights(dry_run: bool, steps: list[str]) -> None:
    m = yes_machine(dry_run=dry_run)

    assert Lifecycle(m.ctx, spies(m, steps)).cleanup("all") == 0

    assert steps == ["stop_all"]
    removals = [f"rm -rf {HOME}/models", f"rm -rf {HOME}"]
    if dry_run:  # printed, not run; and no `Removed` line
        assert m.console.texts("info")[-2:] == [f"+ {line}" for line in removals]
        assert m.console.texts("say")[-1] == "Current usage:"
    else:
        assert [" ".join(c.argv) for c in m.commands.runs] == removals
        assert m.console.texts("say")[-1] == f"Removed {HOME}"


def test_cleanup_stop_and_containers_end_where_the_oracle_ends(steps: list[str]) -> None:
    m = yes_machine()

    Lifecycle(m.ctx, spies(m, steps)).cleanup("stop")
    Lifecycle(m.ctx, spies(m, steps)).cleanup("containers")

    assert steps == ["stop_all", "stop_all"]
    assert m.commands.runs == []  # the spies hold no image; no weights removed


def test_cleanup_calls_the_benchmarks_parts_around_the_engine_images(steps: list[str]) -> None:
    m = yes_machine()
    order: list[str] = []

    class Bench:
        def cleanup_containers(self) -> None:
            order.append("bench containers")

        def cleanup_images(self) -> list[str]:
            order.append("bench images")
            return ["cybench/cybench:latest"]

    class Images(Spy):
        def images(self) -> dict[str, str]:  # type: ignore[override]
            return {"llama:1": "pulled"} if self.name == "llamacpp" else {}

    Lifecycle(m.ctx, [Images(m, n, steps) for n in registry().engines], benchmarks=[Bench()]).cleanup("containers")

    assert order == ["bench containers", "bench images"]
    assert [" ".join(c.argv) for c in m.commands.runs] == ["docker rmi llama:1", "docker rmi cybench/cybench:latest"]


@pytest.mark.parametrize(("answer", "level"), [("1", "stop"), ("4", "all"), ("9", None), (None, None)])
def test_cleanup_without_a_level_asks_for_one(answer: str | None, level: str | None, steps: list[str]) -> None:
    m = yes_machine()
    m.console.script_ask("Level [1-4]: ", answer)

    status = Lifecycle(m.ctx, spies(m, steps)).cleanup()

    assert m.console.texts("info")[:1] == ["  1) stop      stop model servers"]
    assert status == (1 if answer is None else 0)  # read fails at the end of the input: set -e, status 1
    assert ("stop_all" in steps) == (level is not None)


@pytest.mark.parametrize(("model", "engine"), [("inkling2mini-heretic", "sglang"), ("flashnext-abl", "vllm-flash")])
def test_an_unwired_install_stops_before_the_lock_and_any_download(model: str, engine: str) -> None:
    # The review of Task 13, F-f: an engine without its engine.py says it is not wired into install_model before
    # anything is locked, installed or downloaded (no 135 GB download for an install that cannot finish). The
    # preflight before it is every engine's (spark-llm.sh 286): Docker, the state folders and the free space, with
    # the oracle's own messages (the low-disk parity cases of every engine are Task 13's for that reason).
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "info"])
    m.commands.answer(["df", "-BG", "--output=avail", str(HOME)], "Avail\n 900G\n")
    events: list[str] = []
    engines = [UnwiredEngine(m.ctx, spec) for spec in registry().engines.values()]

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, engines, lock=SpyLock(events)).install(model, engine)

    assert str(raised.value) == f"engine '{engine}' is not wired into install_model"
    assert [call.argv for call in m.commands.queries] == [
        ["docker", "info"],
        ["df", "-BG", "--output=avail", str(HOME)],
    ]
    assert (m.commands.runs, m.console.lines, events) == ([], [], [])  # no lock, no venv, no hf download


def test_an_unwired_install_keeps_the_preflights_refusal() -> None:
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "info"])
    m.commands.answer(["df", "-BG", "--output=avail", str(HOME)], "Avail\n 20G\n")
    engines = [UnwiredEngine(m.ctx, spec) for spec in registry().engines.values()]

    with pytest.raises(SparkLlmError, match=rf"^need ~175 GB free in {HOME} \(have 20 GB\)$"):
        Lifecycle(m.ctx, engines).install("flashnext-abl", "vllm-flash")


@pytest.mark.parametrize("level", [None, ""])
def test_cleanup_with_no_or_an_empty_level_shows_the_oracles_menu(level: str | None, steps: list[str]) -> None:
    # `local level="${1:-}"; if [ -z "$level" ]` (spark-llm.sh 1828-1829): `cleanup ""` asks too; at the end of the
    # input its read fails and set -e ends the run, status 1
    m = machine()
    m.console.script_ask("Level [1-4]: ", None)
    [(status, oracle)] = oracle_calls([f"cleanup {'' if level is None else chr(34) * 2} < /dev/null"])

    assert Lifecycle(m.ctx, spies(m, steps)).cleanup(level) == status == 1
    assert m.console.texts("info") == oracle.replace(ORACLE_BASE, str(HOME)).split("\n")
    assert steps == []


# ---------------------------------------------------------------- an unwired engine's PID file (checkpoint 2, F2)

# The PID files the unwired engines declare (engine.toml, every `paths` key ending in pid_file), each with its engine.
UNWIRED_PID_FILES = [
    ("strata", ".strata.pid"),
]


def refusal(engine: str, pid_file: str) -> str:
    return (
        f"engine '{engine}' may be running (its PID file {HOME / pid_file} is there) and is not wired into this "
        "version yet: stop it with spark-llm.sh --stop"
    )


def docker_machine(*, dry_run: bool = False) -> Machine:
    m = machine({"PATH": "/usr/bin"}, dry_run=dry_run, which={"docker": "/usr/bin/docker"})
    m.files.add_file(HOME / ".active", "cybertiel llamacpp 0.0.0.0\n")
    return m


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize(("engine", "pid_file"), UNWIRED_PID_FILES)
def test_stop_all_refuses_before_anything_while_an_unwired_engine_may_run(
    engine: str, pid_file: str, dry_run: bool
) -> None:
    # The oracle's stop_all stops Strata by its PID file (spark-llm.sh 1475); until
    # its engine is wired the package cannot, so it refuses before touching
    # anything (no container sweep, no .active removal, no port wait). The PID file is laid out on the files, as a
    # state folder another tool left holds it.
    m = docker_machine(dry_run=dry_run)
    m.files.add_file(HOME / pid_file, "4242 777\n")

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, app.engines(m.ctx)).stop_all()

    assert str(raised.value) == refusal(engine, pid_file)
    assert (m.commands.calls, m.console.lines, m.clock.sleeps) == ([], [], [])
    assert m.files.exists(HOME / ".active") and m.files.read_text(HOME / pid_file) == "4242 777\n"


def test_stop_all_refuses_before_an_engine_ahead_of_the_unwired_one_is_stopped() -> None:
    # PolyStrata (wired, Task 19) comes before Strata in registry order; its stale PID file stays, unsaid, while
    # Strata's makes stop_all refuse
    m = docker_machine()
    m.files.add_file(HOME / ".polystrata.pid", "4194304 101\n")
    for _, pid_file in UNWIRED_PID_FILES:
        m.files.add_file(HOME / pid_file, "garbage\n")

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, app.engines(m.ctx)).stop_all()

    assert str(raised.value) == refusal("strata", ".strata.pid")
    assert (m.console.lines, m.files.exists(HOME / ".polystrata.pid")) == ([], True)


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_stop_all_goes_on_past_an_empty_pid_file_of_an_unwired_engine(dry_run: bool) -> None:
    # native_stop's `[ -s "$1" ] || return 0`: an empty PID file names nothing, and the oracle says nothing of it
    m = machine(dry_run=dry_run)
    for _, pid_file in UNWIRED_PID_FILES:
        m.files.add_file(HOME / pid_file, "")

    Lifecycle(m.ctx, app.engines(m.ctx)).stop_all()

    assert m.console.lines == []


@pytest.mark.parametrize("dry_run", [0, 1], ids=["real", "dry"])
def test_stop_all_stops_a_wired_engines_pid_file_laid_out_on_the_files(dry_run: int, tmp_path: Path) -> None:
    # veloGB10's PID files as another tool left them (not seeded through the fake): stale, so removed (or, in a dry
    # run, said to be), each with native_stop's line, as the oracle does (docker not installed, pgrep finding no
    # session: stand-ins in both)
    base = tmp_path / "sl"
    base.mkdir()
    for name, text in ((".velogb10.pid", "4242 777\n"), (".velogb10-proxy.pid", "garbage\n")):
        (base / name).write_text(text)
    prelude = "\n".join(
        [
            "say(){ printf '%s\\n' \"$*\"; }",
            'command(){ if [ "$*" = "-v docker" ]; then return 1; fi; builtin command "$@"; }',
            "pgrep(){ return 1; }",
            "ss(){ :; }",
        ]
    )
    [(status, oracle)] = oracle_calls([f"DRY={dry_run}; stop_all"], {"SPARK_LLM_HOME": str(base)}, prelude)
    m = machine({"SPARK_LLM_HOME": str(base)}, dry_run=bool(dry_run))
    m.files.add_file(base / ".velogb10.pid", "4242 777\n")
    m.files.add_file(base / ".velogb10-proxy.pid", "garbage\n")

    Lifecycle(m.ctx, app.engines(m.ctx)).stop_all()

    assert status == 0
    assert m.console.texts("say") == oracle.split("\n")
    names = (".velogb10.pid", ".velogb10-proxy.pid")
    assert {name: m.files.exists(base / name) for name in names} == {name: (base / name).exists() for name in names}


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_a_start_refuses_at_stop_all_while_an_unwired_engine_may_run(dry_run: bool) -> None:
    # every start goes through stop_all, a dry one too: the refusal comes there, before anything is launched
    m = machine(dry_run=dry_run)
    m.files.add_file(HOME / ".strata.pid", "4242 777\n")
    events: list[str] = []
    engines = [
        Spy(m, spec.name, events) if spec.name == "velogb10" else app.engine_class(spec)(m.ctx, spec)
        for spec in registry().engines.values()
    ]

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, engines).start("flashnext-abl", "velogb10")

    assert str(raised.value) == refusal("strata", ".strata.pid")
    assert "start" not in events and ("prepare" in events) == (not dry_run)


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize("level", ["stop", "containers", "weights", "all"])
def test_every_cleanup_level_refuses_at_stop_all_while_an_unwired_engine_may_run(level: str, dry_run: bool) -> None:
    m = yes_machine(dry_run=dry_run)
    m.files.add_file(HOME / ".strata.pid", "4242 777\n")

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, app.engines(m.ctx)).cleanup(level)

    assert str(raised.value) == refusal("strata", ".strata.pid")
    assert m.commands.runs == [] and m.files.exists(HOME / ".strata.pid")
    assert m.console.texts("say") == ["Current usage:"]


# ---------------------------------------------------------------- cleanup levels while engines are unwired (F7)

UNWIRED = "strata"


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize("level", ["containers", "weights", "all"])
def test_cleanup_beyond_stop_refuses_after_stop_all_until_every_engine_is_wired(level: str, dry_run: bool) -> None:
    # The oracle's containers level removes the images of every engine and Cybench's containers, weights also every
    # engine's weight folders (spark-llm.sh 1844-1850); the unwired engines declare none of theirs yet, so the
    # package would do part of it and say nothing. It refuses instead, once stop_all has run (so a run that ends in
    # stop_all's port wait ends there as the oracle's does) and before anything is removed.
    m = yes_machine(dry_run=dry_run)
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "llm-cybertiel\n")
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])
    m.files.add_file(HOME / ".active", "cybertiel llamacpp 0.0.0.0\n")

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, app.engines(m.ctx)).cleanup(level)

    assert str(raised.value) == (
        f"cleanup {level} is not complete in this version yet ({UNWIRED} not wired): use spark-llm.sh --cleanup {level}"
    )
    stopped = ["docker rm -f llm-cybertiel"]  # stop_all's sweep, and nothing after it
    if dry_run:
        assert m.commands.runs == [] and m.console.texts("info")[-1:] == [f"+ {stopped[0]}"]
    else:
        assert [" ".join(run.argv) for run in m.commands.runs] == stopped
    assert m.files.exists(HOME / ".active") == dry_run and m.files.exists(HOME / "logs")


def test_cleanup_stop_goes_on_while_engines_are_unwired() -> None:
    m = yes_machine()
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"])
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])

    assert Lifecycle(m.ctx, app.engines(m.ctx)).cleanup("stop") == 0


# ---------------------------------------------------------------- cleanup all: the resolved state folder (F1, F8)

WORK = Path("/work/proj")


def guarded_machine(env: dict[str, str], monkeypatch: pytest.MonkeyPatch, *, cwd: Path | None = WORK) -> Machine:
    """A machine whose run started in `cwd` (None: a folder that is gone), with /data/h a link to /home and the
    folders the cases name."""

    def getcwd() -> str:
        if cwd is None:
            raise FileNotFoundError(2, "No such file or directory")
        return str(cwd)

    monkeypatch.setattr(os, "getcwd", getcwd)
    m = machine({"PATH": "/usr/bin", **env})
    object.__setattr__(m.console, "_yes", True)
    for folder in (WORK, USER, Path("/srv/spark-llm")):
        m.files.add_dir(folder)
    m.files.add_symlink(Path("/data/h"), Path("/home"))
    return m


@pytest.mark.parametrize(
    ("spark_llm_home", "home", "shown", "reason"),
    [
        (".", "/home/ada", "/work/proj", "it is the current folder (/work/proj)"),
        ("/work/proj/.", "/home/ada", "/work/proj", "it is the current folder (/work/proj)"),
        ("..", "/home/ada", "/work/proj/..", "it holds the current folder (/work/proj)"),
        ("/work", "/home/ada", "/work", "it holds the current folder (/work/proj)"),
        ("/home/ada/..", "/home/ada", "/home/ada/..", "it holds your home folder (/home/ada)"),
        ("/home/ada/../ada", "/home/ada", "/home/ada/../ada", "it is your home folder (/home/ada)"),
        ("/data/h/ada", "/home/ada", "/data/h/ada", "it is your home folder (/home/ada)"),
        ("/home/ada", "/data/h/ada", "/home/ada", "it is your home folder (/home/ada)"),
        ("/data/h", "/home/ada", "/data/h", "it holds your home folder (/home/ada)"),
        ("/srv/..", "/home/ada", "/srv/..", "it is the root folder"),
    ],
)
def test_cleanup_all_refuses_a_state_folder_that_resolves_to_root_home_or_the_current_folder(
    spark_llm_home: str, home: str, shown: str, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The oracle's guard compares text only (`${BASE%/}` with `${HOME%/}`), so `$HOME/..`, a home reached through a
    # linked parent folder, `.` and the current folder's parents pass it and `rm -rf` takes the folder (GNU and BSD
    # rm refuse only a last part `.` or `..`). The package resolves the state folder (Files.resolve) and refuses
    # those too, after the oracle's own guard (listed: differences.toml, cleanup-all-resolved-guard).
    m = guarded_machine({"SPARK_LLM_HOME": spark_llm_home, "HOME": home}, monkeypatch)

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, spies(m, [])).cleanup("all")

    assert str(raised.value) == f"refusing to delete '{shown}': {reason}: point SPARK_LLM_HOME at a folder of its own"
    assert m.commands.calls == [] and m.console.lines == []


@pytest.mark.parametrize(
    ("spark_llm_home", "cwd"),
    [("/srv/spark-llm", WORK), ("/work/proj/spark-llm", WORK), ("/work", None), ("/srv/spark-llm/.", WORK)],
    ids=["elsewhere", "under the current folder", "current folder gone", "a dot part"],
)
def test_cleanup_all_goes_on_for_a_folder_of_its_own(
    spark_llm_home: str, cwd: Path | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A folder that is not /, the home or one of its parents, nor the current folder or one of its parents (only
    # when the current folder can be read: Settings.folder), is deleted as the oracle deletes it.
    m = guarded_machine({"SPARK_LLM_HOME": spark_llm_home, "HOME": "/home/ada"}, monkeypatch, cwd=cwd)
    base = str(m.ctx.paths.home)
    contents = [str(path) for path in m.files.glob(m.ctx.paths.home, "*")] or [f"{base}/*"]
    m.commands.answer(["du", "-sh", base, *contents], "")

    assert Lifecycle(m.ctx, spies(m, [])).cleanup("all") == 0

    assert [" ".join(run.argv) for run in m.commands.runs][-1] == f"rm -rf {base}"


def test_the_oracles_own_guard_comes_first() -> None:
    # `case "${BASE%/}" in ""|"${HOME%/}")`: its message, not the resolved guard's, for the home itself
    m = machine({"SPARK_LLM_HOME": "/home/ada", "HOME": "/home/ada"})
    m.files.add_dir(USER)

    with pytest.raises(SparkLlmError, match=r"^refusing to delete '/home/ada': point SPARK_LLM_HOME at a folder of "
                                            r"its own$"):  # fmt: skip
        Lifecycle(m.ctx, spies(m, [])).cleanup("all")


# ---------------------------------------------------------------- status ends where the oracle's set -e ends it (F6)


def test_status_ends_with_frees_status_as_the_oracles_does() -> None:
    # `free -g | sed -n 1,2p` under set -euo pipefail (spark-llm.sh 1639): sed prints what free printed, then the
    # pipeline's status, free's, ends the run there (no Disk, no key file line)
    prelude = "\n".join(
        [
            "say(){ printf '%s\\n' \"$*\"; }",
            'command(){ if [ "$*" = "-v docker" ]; then return 1; fi; builtin command "$@"; }',
            "free(){ printf '  total used\\nMem: 119 12\\nSwap: 0 0\\n'; return 3; }",
        ]
    )
    oracle = run_oracle(f"{prelude}\nstatus")
    m = machine()
    m.commands.answer(["free", "-g"], "  total used\nMem: 119 12\nSwap: 0 0\n", returncode=3)

    with pytest.raises(CommandFailed) as raised:
        Lifecycle(m.ctx, app.engines(m.ctx)).status()

    assert (raised.value.returncode, raised.value.shown, raised.value.stderr) == (oracle.returncode, True, "") == (
        3, True, "")  # fmt: skip
    assert oracle.stdout.split("\n")[-4:] == ["Memory", "  total used", "Mem: 119 12", ""]
    assert [line.text for line in m.console.lines][-3:] == ["Memory", "  total used", "Mem: 119 12"]
    assert "Disk" not in m.console.texts("say")


def test_status_ends_with_a_failed_listings_status() -> None:
    # `docker ps -a --filter "name=^/?$c\$" ...` inside the loop over our containers, under set -e: a failure ends
    # the run there with docker's status, its message already on the terminal
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "llm-qwen\nllm-cybertiel\n")
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])
    listing = ["--format", "  {{.Names}}  {{.Status}}  {{.Image}}"]
    m.commands.answer(["docker", "ps", "-a", "--filter", "name=^/?llm-cybertiel$", *listing], returncode=125)

    with pytest.raises(CommandFailed) as raised:
        Lifecycle(m.ctx, app.engines(m.ctx)).status()

    assert (raised.value.returncode, raised.value.shown) == (125, True)
    assert m.console.texts("say") == ["Containers"]
