"""The Spark tier's session: its settings, the builds it serves, the package run as a program, and what the harness
keeps of each server it starts. The tests in this folder are thin: they ask the session to install, start, stop and
observe, and judge with tests/spark/observe.py. tests/unit/test_spark_session.py checks what does not need the Spark.

The session runs the package the way a user does, as a program (`SPARK_LLM_SPARK_CLI`, default this interpreter's
`-m spark_llm`), with fresh canary values for HF_TOKEN, OPENAI_API_KEY and CC in its environment. Where it runs is a
choice (review of Task 29, F6, held for the owner): by default a scratch state, an overlay of the state folder
(tests/spark/scratch.py), and three free high ports; the real state folder (`SPARK_LLM_SPARK_TESTS_HOME=real`) and
the tool's ports (`SPARK_LLM_SPARK_TESTS_PORTS=default`) only when asked. It never takes the benchmark lock itself,
never signals a process and never stops a container: only `spark-llm stop` does, for a server the session started.
It refuses to begin while anything is serving (the design's "nothing running", on the real state folder and the
tool's ports as well as its own), while the benchmark lock is held, or while an Aider or Cybench container runs, so it
never stops a server it did not start."""

import json
import os
import shlex
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tests.spark import observe, scratch
from tests.spark.observe import Listener, Process, Secret, Snapshot

KIT_ENGINE = "vllm-myllmbox"  # the build whose container myllmbox's run.sh names itself (KIT_CONTAINER)
MECHANISMS = ("native", "proxy", "middleware")  # the design's three key mechanisms: an engine.toml's `auth`
LOOPBACK = "127.0.0.1"
CHAT = "/v1/chat/completions"
DEFAULT_PORTS = (8000, 8001, 8002)  # the tool's PORT, VG_PORT and SG_PORT
PORT_NAMES = ("PORT", "VG_PORT", "SG_PORT")
HOME_SETTING = "SPARK_LLM_SPARK_TESTS_HOME"
PORTS_SETTING = "SPARK_LLM_SPARK_TESTS_PORTS"

# The tier's tests in the order they run for each build (pytest_collection_modifyitems in tests/spark/conftest.py):
# install, start, status, exposure, the key, stop. Then the loopback starts, one per key mechanism, then FINAL.
STEPS = (
    "test_install_downloads_nothing",
    "test_start_serves_with_the_key_only",
    "test_status_names_the_running_build",
    "test_new_listeners_only_on_bind_port_or_loopback",
    "test_lan_probes_without_a_key_are_refused",
    "test_canaries_absent_from_server_environments",
    "test_no_key_in_server_command_lines",
    "test_no_key_in_the_servers_logs",
    "test_stop_leaves_nothing_running",
)
LOOPBACK_STEP = "test_loopback_bind_listens_on_the_loopback_only"
FINAL = (
    "test_no_key_in_any_file_log_or_result",
    "test_api_key_unchanged",
    "test_no_command_line_ever_held_the_key",
    "test_no_tool_output_held_the_key_or_a_canary",
)


class SettingError(Exception):
    """A setting of the tier's that cannot be used: the run stops before anything starts."""


# ---------------------------------------------------------------- settings


def _number(env: Mapping[str, str], name: str, default: int) -> int:
    value = env.get(name) or str(default)
    if not value.isdigit():
        raise SettingError(f"{name} must be a whole number, not {value!r}")
    return int(value)


type PortsChoice = str | tuple[int, int, int]  # "free", "default", or the three ports given


def _home_choice(env: Mapping[str, str]) -> str:
    value = env.get(HOME_SETTING) or "scratch"
    if value not in ("scratch", "real") and not Path(value).is_absolute():
        raise SettingError(f"{HOME_SETTING} must be scratch, real or an absolute folder, not {value!r}")
    return value


def _ports_choice(env: Mapping[str, str]) -> PortsChoice:
    value = env.get(PORTS_SETTING) or "free"
    if value in ("free", "default"):
        return value
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise SettingError(
            f"{PORTS_SETTING} must be free, default or three ports (PORT,VG_PORT,SG_PORT), not {value!r}"
        )
    return (int(parts[0]), int(parts[1]), int(parts[2]))


@dataclass(frozen=True)
class SparkSettings:
    """The tier's settings, from the environment it runs in. `real_home` is the state folder the package's
    SPARK_LLM_HOME names (default ~/spark-llm): the lower layer of the scratch state, or, by choice, the folder the tier
    works on. The tier's own settings start with SPARK_LLM_SPARK_."""

    env: Mapping[str, str] = field(repr=False)
    real_home: Path
    home_choice: str  # "scratch", "real" or an absolute folder
    ports_choice: PortsChoice
    scratch_parent: Path  # where a scratch state's area is made (its upper layer takes every write of the tier)
    bind: str
    cli: tuple[str, ...]
    lan: str | None
    rx_limit: int
    scan_limit: int
    mem_tolerance: int
    stop_wait: int
    builds: tuple[str, ...] | None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> SparkSettings:
        real_home = Path(env.get("SPARK_LLM_HOME") or f"{env.get('HOME', '')}/spark-llm")
        resolve_ports("default", env)  # the tool's own PORT, VG_PORT and SG_PORT must be numbers whatever is chosen
        cli = env.get("SPARK_LLM_SPARK_CLI")
        builds = env.get("SPARK_LLM_SPARK_BUILDS")
        return cls(
            env=dict(env),
            real_home=real_home,
            home_choice=_home_choice(env),
            ports_choice=_ports_choice(env),
            scratch_parent=Path(env.get("SPARK_LLM_SPARK_TESTS_SCRATCH") or real_home.parent),
            bind=env.get("BIND") or "0.0.0.0",
            cli=tuple(shlex.split(cli)) if cli else (sys.executable, "-m", "spark_llm"),
            lan=env.get("SPARK_LLM_SPARK_LAN") or None,
            rx_limit=_number(env, "SPARK_LLM_SPARK_RX_LIMIT_MB", 256) << 20,
            scan_limit=_number(env, "SPARK_LLM_SPARK_SCAN_LIMIT_MB", 256) << 20,
            mem_tolerance=_number(env, "SPARK_LLM_SPARK_MEM_TOLERANCE_GIB", 4) * observe.GIB,
            stop_wait=_number(env, "SPARK_LLM_SPARK_STOP_WAIT", 180),
            builds=tuple(part.strip() for part in builds.split(",") if part.strip()) if builds else None,
        )


def resolve_ports(choice: PortsChoice, env: Mapping[str, str]) -> tuple[int, int, int]:
    """PORT, VG_PORT and SG_PORT for the tier: the three given, the tool's (`default`: the environment's, else 8000,
    8001 and 8002), or three free high ports (`free`), none of the tool's defaults."""
    if isinstance(choice, tuple):
        return choice
    if choice == "default":
        return (_number(env, "PORT", 8000), _number(env, "VG_PORT", 8001), _number(env, "SG_PORT", 8002))
    found: list[int] = []
    while len(found) < 3:
        with socket.socket() as sock:
            sock.bind(("", 0))
            port = int(sock.getsockname()[1])
        if port not in found and port not in DEFAULT_PORTS:
            found.append(port)
    return (found[0], found[1], found[2])


# ---------------------------------------------------------------- the builds


@dataclass(frozen=True)
class Target:
    """A build as the tier serves it: its model and engine, the name it serves under, its engine's kind and key
    mechanism, the container a start runs it in (None for a native engine), its folders under models/, and its
    engine's own folders in the state folder."""

    model: str
    engine: str
    served: str
    kind: str
    auth: str
    folders: tuple[str, ...]
    engine_folders: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return f"{self.model}:{self.engine}"

    @property
    def container(self) -> str | None:
        """spark-llm.sh 1549: `llm-<model>`, or the kit's own name for vllm-myllmbox."""
        if self.kind != "docker":
            return None
        return observe.KIT_CONTAINER if self.engine == KIT_ENGINE else f"llm-{self.model}"

    def trees(self, home: Path) -> list[Path]:
        """The model tree an install of it must leave unchanged: its weights and its drafter, if it has one."""
        return [home / "models" / folder for folder in self.folders]

    def engine_trees(self, home: Path) -> list[Path]:
        """Its engine's folders, in which an install must add or change no large file (an engine downloaded again)."""
        return [home / folder for folder in self.engine_folders]


def _engine_folders(paths: Mapping[str, str]) -> tuple[str, ...]:
    """An engine's [paths] that are folders (not PID files), those inside another left out, in declared order."""
    folders = [value for value in paths.values() if not value.endswith(".pid")]
    return tuple(f for f in folders if not any(f != other and f.startswith(other + "/") for other in folders))


def targets(chosen: Sequence[str] | None = None) -> list[Target]:
    """Every build in registry order (`spark-llm list`), or those `chosen` names (`model:engine`), in that order."""
    from spark_llm.registry import Registry

    registry = Registry.load()
    found = []
    for build in registry.builds():
        engine = registry.engines[build.engine]
        drafter = build.options.get("drafter")
        folders = (build.folder, *([drafter] if isinstance(drafter, str) else []))
        found.append(
            Target(
                build.model,
                build.engine,
                build.served,
                engine.kind,
                engine.auth,
                folders,
                _engine_folders(engine.paths),
            )
        )
    if chosen is None:
        return found
    unknown = sorted(set(chosen) - {target.id for target in found})
    if unknown:
        raise SettingError(f"SPARK_LLM_SPARK_BUILDS names no build {', '.join(unknown)} (model:engine, as listed)")
    return [target for target in found if target.id in chosen]


def loopback_targets(env: Mapping[str, str]) -> dict[str, Target]:
    """For each key mechanism, the first build in registry order whose engine takes BIND=127.0.0.1: what the design's
    "with BIND=127.0.0.1, once per key mechanism" starts. An engine that refuses it (vllm-myllmbox: its kit publishes
    on every interface) refuses it in its context check, which a dry-run context runs without starting anything."""
    from spark_llm import app, cli
    from spark_llm.core.context import Ctx
    from spark_llm.errors import SparkLlmError
    from spark_llm.paths import StatePaths
    from spark_llm.registry import Registry
    from spark_llm.settings import Settings

    settings = Settings.from_env({**env, "BIND": LOOPBACK}, yes=True, dry_run=True)
    ctx = Ctx.build(
        settings, StatePaths(settings.home), cli.for_run(settings, cli.real_ports(settings)), Registry.load()
    )
    engines = {engine.name: engine for engine in app.engines(ctx)}
    builds = {(build.model, build.engine): build for build in ctx.registry.builds()}
    chosen: dict[str, Target] = {}
    for target in targets():
        if target.auth in chosen:
            continue
        try:
            engines[target.engine].context(builds[(target.model, target.engine)])
        except SparkLlmError:
            continue
        chosen[target.auth] = target
    return chosen


# ---------------------------------------------------------------- the package as a program


def cli_env(
    base: Mapping[str, str],
    canaries: Mapping[str, str],
    *,
    home: Path,
    ports: tuple[int, int, int],
    bind: str | None = None,
    hf_canary: bool = True,
) -> dict[str, str]:
    """The environment the package runs in: the tier's, without the tier's own SPARK_LLM_SPARK_ settings, with the
    tier's state folder and ports, the canaries exported (HF_TOKEN's only when `hf_canary`: an install hands HF_TOKEN
    to the Hugging Face CLI, which sends it to the Hub, where a made-up value is refused) and BIND when given."""
    env = {name: value for name, value in base.items() if not name.startswith("SPARK_LLM_SPARK_")}
    env |= {name: value for name, value in canaries.items() if hf_canary or name != "HF_TOKEN"}
    env["SPARK_LLM_HOME"] = str(home)
    env |= {name: str(port) for name, port in zip(PORT_NAMES, ports, strict=True)}
    if bind is not None:
        env["BIND"] = bind
    return env


def redact(text: str, secret: Secret | None) -> str:
    """`text` with every copy of the key, and every key-shaped string, replaced by {KEY}."""
    text = text.replace(secret.text, "{KEY}") if secret is not None and secret.text else text
    return observe.KEY_SHAPE.sub("{KEY}", text)


@dataclass(frozen=True)
class Run:
    """A run of the package: its argv, exit status, output (stdout and stderr together, the key redacted), time, and
    what its output held that it must never hold (the key, a canary: observe.leaks)."""

    argv: tuple[str, ...]
    returncode: int
    output: str
    seconds: float
    leaked: tuple[str, ...] = ()

    def __str__(self) -> str:
        tail = self.output[-6000:]
        return f"$ {shlex.join(self.argv)}  (exit {self.returncode}, {self.seconds:.0f} s)\n{tail}"


def run_cli(
    cli: Sequence[str],
    args: Sequence[str],
    *,
    env: Mapping[str, str],
    secret: Secret | Callable[[], Secret | None] | None,
    timeout: float,
    canaries: Mapping[str, str] | None = None,
) -> Run:
    """Run the package; its output checked for leaks and redacted with the key as it is after the run (`secret`
    may be a callable, read then: the run may have made the key: re-review N3)."""
    argv = (*cli, *args)
    began = time.monotonic()
    try:
        done = subprocess.run(
            argv, env=dict(env), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=timeout, check=False,
        )  # fmt: skip
        returncode, raw = done.returncode, done.stdout
    except subprocess.TimeoutExpired as expired:
        returncode, raw = -1, (expired.stdout or b"") + f"\n(timed out after {timeout:.0f} s)\n".encode()
    text = raw.decode("utf-8", "replace")
    key = secret() if callable(secret) else secret
    leaked = tuple(observe.leaks(text, key, canaries or {}))
    return Run(argv, returncode, redact(text, key), time.monotonic() - began, leaked)


def not_installed(output: str) -> list[str]:
    """What a dry-run start says is missing (`(dry run: M on E is not installed yet; missing: ...)`): a build that is
    not installed, which an install would download."""
    marker = "is not installed yet; missing: "
    found = []
    for line in output.splitlines():
        if marker in line:
            found.append(line.split(marker, 1)[1].rstrip().removesuffix("\x1b[0m").rstrip(")"))
    return found


# ---------------------------------------------------------------- what is kept of a server


@dataclass(frozen=True)
class EnvSeen:
    """An environment's variable names and which canaries it held; never a value."""

    names: list[str]
    canaries: list[str]
    readable: bool = True


@dataclass(frozen=True)
class Seen:
    """A server process or container: where it is, its environment's names and canaries, and whether its command
    line held the key."""

    where: str
    env: EnvSeen
    key_in_command: bool


def process_seen(
    process: Process, secret: Secret | None, canaries: Mapping[str, str], *, proc: Path = observe.PROC
) -> Seen:
    environ = observe.environ_of(process.pid, proc)
    env = (
        EnvSeen([], [], readable=False)
        if environ is None
        else EnvSeen(observe.env_names(environ), observe.canaries_present(environ, canaries))
    )
    key = secret is not None and secret.value in "\0".join(process.argv).encode("utf-8", "surrogateescape")
    return Seen(f"process {process.pid} ({process.comm})", env, key)


def container_seen(
    name: str, inspect: Mapping[str, object], secret: Secret | None, canaries: Mapping[str, str]
) -> Seen:
    """A container from its `docker inspect` object (held in memory only: its Config.Env holds the key)."""
    config = inspect.get("Config")
    config = config if isinstance(config, dict) else {}
    entries = [entry for entry in config.get("Env") or [] if isinstance(entry, str)]
    block = "\0".join(entries).encode()
    command: list[str] = []
    for part in (inspect.get("Path"), inspect.get("Args"), config.get("Cmd"), config.get("Entrypoint")):
        command += [part] if isinstance(part, str) else [str(item) for item in part] if isinstance(part, list) else []
    key = secret is not None and secret.value in "\0".join(command).encode()
    return Seen(f"container {name}", EnvSeen(observe.env_names(block), observe.canaries_present(block, canaries)), key)


def sessions_of(pid_files: Mapping[str, int | None], processes: Sequence[Process]) -> dict[str, int]:
    """For each PID file, how many processes run in the session its PID leads: a native server's start makes its PID
    the session's (`setsid`), so a PID file with none leaves that server's environment unread (review of Task 29,
    F19)."""
    return {name: sum(1 for p in processes if pid is not None and p.sid == pid) for name, pid in pid_files.items()}


def empty_sessions(sessions: Mapping[str, int]) -> list[str]:
    return [name for name, count in sessions.items() if count == 0]


def chat_body(served: str) -> bytes:
    """A one-token chat request for the model the server serves: what the harness sends with the key."""
    message = {"role": "user", "content": "Say OK."}
    return json.dumps({"model": served, "messages": [message], "max_tokens": 1}).encode()


def probe_host(bind: str) -> str:
    """Where the harness reaches the server: the loopback when it listens on every interface (spark-llm.sh
    probe_host)."""
    return LOOPBACK if bind in ("0.0.0.0", LOOPBACK) else bind


def lan_ports(listeners: Sequence[Listener], port: int) -> list[int]:
    """The ports the LAN probes try: PORT (where BIND:PORT is, whether or not a listener shows it: Docker may publish
    without one) and every new listener's."""
    return sorted({port, *(listener.port for listener in listeners)})


def key_routes(auth: str) -> list[str]:
    """The routes the harness's own probes try without the key and with a wrong one: the chat route, and on the vLLM
    engines `/invocations`, which vLLM's own key check skips (docs/security.md)."""
    return [CHAT, "/invocations"] if auth == "middleware" else [CHAT]


type Outcomes = dict[tuple[int, str, str], str]  # (port, route, how) -> the probe's outcome


def wrong_and_missing_key_outcomes(
    host: str, ports: Sequence[int], routes: Sequence[str], *, timeout: float = 15
) -> Outcomes:
    """The harness's own probes without a key and with a wrong one, to `host` at each port and route."""
    outcomes: Outcomes = {}
    for port in ports:
        for route in routes:
            for how, bearer in (("without a key", None), ("with a wrong key", observe.WRONG_KEY)):
                outcomes[(port, route, how)] = observe.probe(host, port, route, bearer=bearer, timeout=timeout)
    return outcomes


def lan_problems(host: str, outcomes: Outcomes, *, bind: str, port: int) -> list[str]:
    """The probes through the LAN address that were not refused as observe.lan_answer_ok requires."""
    return [
        f"{host}:{probe_port}{route} {how}: {outcome}"
        for (probe_port, route, how), outcome in sorted(outcomes.items())
        if not observe.lan_answer_ok(probe_port, outcome, bind=bind, bind_port=port)
    ]


def order_key(name: str, build: int | None) -> tuple[int, int, int]:
    """Where a test of the tier runs: each build's STEPS together, builds in registry order, then the loopback
    starts, then FINAL. A test this table does not name is refused, so a new test is placed on purpose."""
    if name in STEPS:
        return (0, build or 0, STEPS.index(name))
    if name == LOOPBACK_STEP:
        return (1, build or 0, 0)
    if name in FINAL:
        return (2, 0, FINAL.index(name))
    raise SettingError(f"tests/spark: {name} has no place in tests/spark/session.py's STEPS, LOOPBACK_STEP or FINAL")


# ---------------------------------------------------------------- the session


@dataclass
class Served:
    """A start the session made, and what it saw right after it."""

    target: Target
    bind: str
    start: Run
    listeners: list[Listener] = field(default_factory=list)  # new since the baseline
    seen: list[Seen] = field(default_factory=list)  # its processes and containers
    sessions: dict[str, int] = field(default_factory=dict)  # each PID file there, and its session's member count

    @property
    def up(self) -> bool:
        return self.start.returncode == 0


class Spark:
    """The tier's session on the real Spark."""

    def __init__(self, settings: SparkSettings) -> None:
        self.settings = settings
        self.ports = resolve_ports(settings.ports_choice, settings.env)
        self.scratch: scratch.ScratchHome | None = None
        if settings.home_choice == "scratch":
            self.home = settings.scratch_parent / "spark-llm-scratch.unmade"  # mounted by begin(), under a fresh name
        elif settings.home_choice == "real":
            self.home = settings.real_home
        else:
            self.home = Path(settings.home_choice)
        self.names = observe.state_names(self.home)
        self.canaries = observe.make_canaries()
        self._secret: Secret | None = None
        self.key_at_start: Secret | None = None
        self.watch = observe.CmdlineWatch(self._secret_bytes)
        self.baseline: Snapshot | None = None
        self.current: Served | None = None
        self.leaks: list[str] = []

    @property
    def port(self) -> int:
        return self.ports[0]

    @property
    def key_file(self) -> Path:
        return self.home / ".api_key"

    # -- the key, read when it is there, never shown

    def secret(self) -> Secret | None:
        if self._secret is None:
            self._secret = Secret.read(self.key_file)
            if self.key_at_start is None:
                self.key_at_start = self._secret
        return self._secret

    def secret_after_run(self) -> Secret | None:
        """The key as it is now, read again: a run may have made it (the scratch state starts without one)."""
        self._secret = None
        return self.secret()

    def _secret_bytes(self) -> bytes | None:
        secret = self.secret()
        return None if secret is None else secret.value

    # -- the machine

    def query(self, argv: list[str]) -> str:
        """A read-only program's standard output (ss, docker ps); its failure is the tier's error."""
        done = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False)
        if done.returncode != 0:
            raise RuntimeError(f"{shlex.join(argv)} failed ({done.returncode}): {done.stderr.strip()[:300]}")
        return done.stdout

    def snapshot(self, names: observe.StateNames | None = None) -> Snapshot:
        return observe.take_snapshot(run=self.query, names=names or self.names)

    def problems(self, snapshot: Snapshot | None = None) -> list[str]:
        assert self.baseline is not None, "the session has not begun"
        return observe.nothing_running_problems(
            snapshot or self.snapshot(),
            names=self.names,
            ports=self.ports,
            baseline_mem=self.baseline.mem_available,
            tolerance=self.settings.mem_tolerance,
        )

    def wait_nothing_running(self) -> list[str]:
        """The design's "nothing running", waited for up to SPARK_LLM_SPARK_STOP_WAIT seconds (memory comes back
        a little after a server exits); what is still wrong then."""
        deadline = time.monotonic() + self.settings.stop_wait
        while True:
            found = self.problems()
            if not found or time.monotonic() >= deadline:
                return found
            time.sleep(2)

    def busy(self) -> list[str]:
        """Why the tier must not begin: anything running on the real state folder or its own, on the tool's ports or
        its own; a holder of the real benchmark lock; an Aider or Cybench container."""
        real = observe.state_names(self.settings.real_home)
        names = observe.StateNames(
            tuple(dict.fromkeys((*real.markers, *self.names.markers))),
            tuple(dict.fromkeys((*real.pid_files, *self.names.pid_files))),
        )
        snapshot = self.snapshot(names)
        ports = tuple(dict.fromkeys((*self.ports, *DEFAULT_PORTS, *resolve_ports("default", self.settings.env))))
        found = observe.nothing_running_problems(
            snapshot, names=names, ports=ports, baseline_mem=snapshot.mem_available, tolerance=0
        )
        lock = self.settings.real_home / ".bench.lock"
        if lock.exists():
            holders = observe.lock_holders(Path("/proc/locks").read_text(), lock.stat().st_ino)
            found += [f"process {pid} holds the benchmark lock {lock}" for pid in holders]
        found += [
            f"the benchmark container {name} runs"
            for name in observe.benchmark_containers(self.query(observe.BENCHMARK_CONTAINERS_ARGV))
        ]
        return found

    # -- the session's life

    def begin(self) -> None:
        """Check that nothing runs (busy), make the scratch state when that is the choice, then take the baseline
        (listeners, free memory, the key file) and start the command-line watch. Raises SettingError naming what
        runs: the tier never stops a server it did not start. Anything that fails once the scratch state is mounted
        unmounts it (end) before the error is raised."""
        if sys.platform != "linux":
            raise SettingError("tests/spark run on the Spark (Linux), not here")
        found = self.busy()
        if found:
            raise SettingError(
                "something is serving, left over or benchmarking; the Spark tier starts only with nothing running "
                "(stopping a server needs the owner's OK):\n  " + "\n  ".join(found)
            )
        if self.settings.home_choice == "scratch":
            home = scratch.ScratchHome(self.settings.real_home, self.settings.scratch_parent)
            try:
                self.home = home.open()  # a failure leaves nothing mounted or made
            except (scratch.ScratchError, OSError) as error:
                raise SettingError(f"no scratch state of {self.settings.real_home}: {error}") from None
            self.scratch = home
        # Mounted from here on: whatever fails ends the session, which unmounts the scratch state, before it is
        # reported (re-review of fix round 3, R2); an end that fails too is noted on the error.
        try:
            if self.scratch is not None:
                self.names = observe.state_names(self.home)
                self.record_scratch(
                    area=str(self.scratch.area), real=str(self.scratch.real), prepared=asdict(self.scratch.prepared)
                )
            self.baseline = self.snapshot()
            self.secret()
            self.watch.start()
        except BaseException as error:
            try:
                self.end()
            except BaseException as also:
                error.add_note(f"ending the session after that failed too: {reported(also)}")
            raise

    def end(self) -> None:
        """Stop what the session started, if a test left it running, then the watch; then, once nothing runs from
        it, unmount and remove the scratch state (re-review N7's order), and fail when the real state changed while
        it was mounted. A scratch state something still runs from stays mounted, named in the error."""
        try:
            if self.current is not None:
                self.stop()
        finally:
            self.watch.stop()
        home = self.scratch
        if home is None:
            return
        if self.baseline is not None:
            left = self.wait_nothing_running()
            if left:
                raise RuntimeError(
                    f"the scratch state {self.home} stays mounted: something still runs from it:\n  "
                    + "\n  ".join(left)
                )
        self.scratch = None
        try:
            changes = home.close()
        except scratch.ScratchError as error:
            self._record_beside(error, closed=False, error=str(error))
            raise
        if changes:
            changed = RuntimeError(
                f"the real state {self.settings.real_home} changed while its scratch state was mounted:\n  "
                + "\n  ".join(changes[:40])
            )
            self._record_beside(changed, closed=True, real_state_changes=changes)
            raise changed
        self.record_scratch(closed=True, real_state_changes=changes)

    def reads_as_root(self) -> bool:
        """Whether the key scans read a file this user cannot read through `sudo -n` (ruling R29-9): only when the
        tier runs (SPARK_LLM_SPARK_TESTS=1)."""
        return self.settings.env.get("SPARK_LLM_SPARK_TESTS") == "1"

    def record_scratch(self, **fields: object) -> None:
        """The scratch state's evidence, merged into the JSON file SPARK_LLM_SPARK_SCRATCH_RECORD names (spark_tier.sh
        sets it): its area, what the preparation did (the container paths and read-only files its links may reach),
        and how it closed. A record that cannot be read or written is a SettingError naming it."""
        name = self.settings.env.get("SPARK_LLM_SPARK_SCRATCH_RECORD")
        if not name:
            return
        path = Path(name)
        try:
            found = json.loads(path.read_text()) if path.exists() else {}
            if not isinstance(found, dict):
                raise ValueError("it holds no JSON object")
            path.write_text(json.dumps(found | fields, indent=2) + "\n")
        except (OSError, ValueError) as error:
            raise SettingError(
                f"cannot write the scratch record {path} (SPARK_LLM_SPARK_SCRATCH_RECORD): {error}"
            ) from None

    def _record_beside(self, raised: BaseException, /, **fields: object) -> None:
        """record_scratch while `raised` is on its way out: a record that cannot be written is noted on it, never
        raised in its place (the close's own failure, or the real state's changes, is what must be reported)."""
        try:
            self.record_scratch(**fields)
        except SettingError as failed:
            raised.add_note(str(failed))

    def command(self, *args: str, bind: str | None = None, hf_canary: bool = True, timeout: float = 3600) -> Run:
        env = cli_env(
            self.settings.env, self.canaries, home=self.home, ports=self.ports, bind=bind, hf_canary=hf_canary
        )
        run = run_cli(
            self.settings.cli,
            ["--yes", *args],
            env=env,
            secret=self.secret_after_run,
            timeout=timeout,
            canaries=self.canaries,
        )
        if run.leaked:
            self.leaks.append(f"`{shlex.join(args)}` printed {', '.join(run.leaked)}")
        return run

    def serve(self, target: Target, *, bind: str | None = None) -> Served:
        """`target` serving, with `bind` (the environment's BIND when None): the start this session already made of
        it, or a new one, observed right after it returns."""
        bind = bind or self.settings.bind
        if self.current is not None and self.current.target == target and self.current.bind == bind:
            return self.current
        start = self.command("start", target.model, "--engine", target.engine, bind=bind)
        served = Served(target, bind, start)
        self.current = served
        if served.up:
            self.observe(served)
        return served

    def observe(self, served: Served) -> None:
        assert self.baseline is not None, "the session has not begun"
        snapshot = self.snapshot()
        served.listeners = observe.new_listeners(self.baseline.listeners, snapshot.listeners)
        pids: dict[str, int | None] = {}
        for path in snapshot.pid_files:
            try:
                pids[path.name] = observe.pid_of_file(path.read_bytes())
            except OSError:
                pids[path.name] = None
        served.sessions = sessions_of(pids, snapshot.processes)
        sids = {pid for pid in pids.values() if pid is not None}
        secret = self.secret()
        served.seen = [
            process_seen(process, secret, self.canaries)
            for process in observe.session_members(snapshot.processes, sids)
        ]
        for container in snapshot.containers:
            if observe.is_ours(container):
                inspected = json.loads(self.query(["docker", "inspect", "--type", "container", container.name]))
                served.seen.append(container_seen(container.name, inspected[0], secret, self.canaries))

    def stop(self) -> Run:
        run = self.command("stop", timeout=600)
        self.current = None
        return run

    def container_log(self, name: str) -> bytes:
        """`docker logs <name>`, both streams, held in memory only."""
        done = subprocess.run(
            ["docker", "logs", name], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=120, check=False,
        )  # fmt: skip
        return done.stdout

    def lan(self) -> str:
        address = self.settings.lan or observe.lan_address()
        if address is None:
            raise SettingError("cannot tell the Spark's LAN address: set SPARK_LLM_SPARK_LAN")
        return address


def reported(error: BaseException) -> str:
    """How the tier reports an error that stops it: its message, then every note on it (an end that failed after it,
    leaving the scratch state mounted)."""
    return "\n".join([str(error), *getattr(error, "__notes__", ())])


def builds_index(chosen: Sequence[Target]) -> dict[str, int]:
    return {target.id: index for index, target in enumerate(chosen)}


def tier_settings() -> SparkSettings:
    """The tier's settings, from the environment pytest runs in."""
    return SparkSettings.from_env(os.environ)


def tier_targets() -> list[Target]:
    """The builds the tier serves: every build, or those SPARK_LLM_SPARK_BUILDS names."""
    return targets(tier_settings().builds)
