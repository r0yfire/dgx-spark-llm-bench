"""What the Lifecycle tests share: the oracle's flow with its steps replaced by recorders (PRELUDE, oracle_steps),
spy engines that record each hook the Lifecycle calls (Spy, SpyLock), and the machines the stop and cleanup tests
use."""

from pathlib import Path

from spark_llm.core.engine import Engine, ExtraDownload, Launch, Prepared
from spark_llm.schema import Build
from tests.unit.machine import HOME, Machine, machine
from tests.unit.oracle_shell import oracle_calls, oracle_rows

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


def spies(m: Machine, events: list[str], missing: tuple[str, ...] = ()) -> list[Engine]:
    return [Spy(m, name, events, missing) for name in m.ctx.registry.engines]


def package_steps(events: list[str]) -> list[str]:
    """The package's steps as the oracle names them: every engine's settings check is one check_options step (the
    oracle checks them all in one function, the package engine by engine, in registry order); the context step is
    left out (the oracle checks CTX inline, without a function: test_context_comes_before_need_docker), and so are
    the lock (new: test_start_takes_the_lock_once_the_state_folder_is_made) and the key file's check (new: the
    oracle reads any bytes; test_start_checks_the_key_file_before_anything_is_made_or_stopped)."""
    found: list[str] = []
    for event in events:
        name = "check_options" if event.startswith("check_options ") else event
        if name in ("context", "lock", "check_key", "run_config", "check_alive") or (
            name == "check_options" and found[-1:] == [name]
        ):
            continue
        found.append(name)
    return found


# ---------------------------------------------------------------- cleanup levels


def yes_machine(env: dict[str, str] | None = None, *, dry_run: bool = False) -> Machine:
    m = machine({"PATH": "/usr/bin", **(env or {})}, dry_run=dry_run, which={"docker": "/usr/bin/docker"})
    object.__setattr__(m.console, "_yes", True)
    m.commands.answer(["du", "-sh", str(HOME), str(HOME / "logs")], "", repeat=True)
    return m
