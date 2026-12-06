"""The Spark tier's session: its settings, the builds it serves, the package run as a program, and what the harness
keeps of each server it starts. The tests in this folder are thin: they ask the session to install, start, stop and
observe, and judge with tests/spark/observe.py. tests/unit/test_spark_session.py checks what does not need the Spark.

The session runs the package the way a user does, as a program (`SPARK_LLM_SPARK_CLI`, default this interpreter's
`-m spark_llm`), on the state folder and ports the environment names (the tool's own defaults: ~/spark-llm, 8000,
8001, 8002), with fresh canary values for HF_TOKEN, OPENAI_API_KEY and CC in its environment. It never takes the
benchmark lock itself, never signals a process and never stops a container: only `spark-llm stop` does, for a server
the session started. It refuses to begin while anything is serving (the design's "nothing running"), so it never
stops a server it did not start."""

import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from tests.spark import observe
from tests.spark.observe import Listener, Process, Secret, Snapshot

KIT_ENGINE = "vllm-myllmbox"  # the build whose container myllmbox's run.sh names itself (KIT_CONTAINER)
MECHANISMS = ("native", "proxy", "middleware")  # the design's three key mechanisms: an engine.toml's `auth`
LOOPBACK = "127.0.0.1"
CHAT = "/v1/chat/completions"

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
)


class SettingError(Exception):
    """A setting of the tier's that cannot be used: the run stops before anything starts."""


# ---------------------------------------------------------------- settings


def _number(env: Mapping[str, str], name: str, default: int) -> int:
    value = env.get(name) or str(default)
    if not value.isdigit():
        raise SettingError(f"{name} must be a whole number, not {value!r}")
    return int(value)


@dataclass(frozen=True)
class SparkSettings:
    """The tier's settings, from the environment it runs in. The package's own (SPARK_LLM_HOME, PORT, VG_PORT,
    SG_PORT, BIND) are read with the package's defaults; the tier's own start with SPARK_LLM_SPARK_."""

    env: Mapping[str, str] = field(repr=False)
    home: Path
    port: int
    vg_port: int
    sg_port: int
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
        home = env.get("SPARK_LLM_HOME") or f"{env.get('HOME', '')}/spark-llm"
        cli = env.get("SPARK_LLM_SPARK_CLI")
        builds = env.get("SPARK_LLM_SPARK_BUILDS")
        return cls(
            env=dict(env),
            home=Path(home),
            port=_number(env, "PORT", 8000),
            vg_port=_number(env, "VG_PORT", 8001),
            sg_port=_number(env, "SG_PORT", 8002),
            bind=env.get("BIND") or "0.0.0.0",
            cli=tuple(shlex.split(cli)) if cli else (sys.executable, "-m", "spark_llm"),
            lan=env.get("SPARK_LLM_SPARK_LAN") or None,
            rx_limit=_number(env, "SPARK_LLM_SPARK_RX_LIMIT_MB", 256) << 20,
            scan_limit=_number(env, "SPARK_LLM_SPARK_SCAN_LIMIT_MB", 256) << 20,
            mem_tolerance=_number(env, "SPARK_LLM_SPARK_MEM_TOLERANCE_GIB", 4) * observe.GIB,
            stop_wait=_number(env, "SPARK_LLM_SPARK_STOP_WAIT", 180),
            builds=tuple(part.strip() for part in builds.split(",") if part.strip()) if builds else None,
        )

    @property
    def ports(self) -> tuple[int, int, int]:
        return (self.port, self.vg_port, self.sg_port)


# ---------------------------------------------------------------- the builds


@dataclass(frozen=True)
class Target:
    """A build as the tier serves it: its model and engine, the name it serves under, its engine's kind and key
    mechanism, the container a start runs it in (None for a native engine), and its folders under models/."""

    model: str
    engine: str
    served: str
    kind: str
    auth: str
    folders: tuple[str, ...]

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


def targets(chosen: Sequence[str] | None = None) -> list[Target]:
    """Every build in registry order (`spark-llm list`), or those `chosen` names (`model:engine`), in that order."""
    from spark_llm.registry import Registry

    registry = Registry.load()
    found = []
    for build in registry.builds():
        engine = registry.engines[build.engine]
        drafter = build.options.get("drafter")
        folders = (build.folder, *([drafter] if isinstance(drafter, str) else []))
        found.append(Target(build.model, build.engine, build.served, engine.kind, engine.auth, folders))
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
    base: Mapping[str, str], canaries: Mapping[str, str], *, bind: str | None = None, hf_canary: bool = True
) -> dict[str, str]:
    """The environment the package runs in: the tier's, without the tier's own SPARK_LLM_SPARK_ settings, with the
    canaries exported (HF_TOKEN's only when `hf_canary`: an install hands HF_TOKEN to the Hugging Face CLI, which
    sends it to the Hub, where a made-up value is refused) and BIND when given."""
    env = {name: value for name, value in base.items() if not name.startswith("SPARK_LLM_SPARK_")}
    env |= {name: value for name, value in canaries.items() if hf_canary or name != "HF_TOKEN"}
    if bind is not None:
        env["BIND"] = bind
    return env


def redact(text: str, secret: Secret | None) -> str:
    """`text` with every copy of the key replaced by {KEY}."""
    return text.replace(secret.text, "{KEY}") if secret is not None and secret.text else text


@dataclass(frozen=True)
class Run:
    """A run of the package: its argv, exit status, output (stdout and stderr together, the key redacted) and time."""

    argv: tuple[str, ...]
    returncode: int
    output: str
    seconds: float

    def __str__(self) -> str:
        tail = self.output[-6000:]
        return f"$ {shlex.join(self.argv)}  (exit {self.returncode}, {self.seconds:.0f} s)\n{tail}"


def run_cli(
    cli: Sequence[str], args: Sequence[str], *, env: Mapping[str, str], secret: Secret | None, timeout: float
) -> Run:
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
    output = redact(raw.decode("utf-8", "replace"), secret)
    return Run(argv, returncode, output, time.monotonic() - began)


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

    @property
    def up(self) -> bool:
        return self.start.returncode == 0


class Spark:
    """The tier's session on the real Spark."""

    def __init__(self, settings: SparkSettings) -> None:
        self.settings = settings
        self.names = observe.state_names(settings.home)
        self.canaries = observe.make_canaries()
        self.key_file = settings.home / ".api_key"
        self._secret: Secret | None = None
        self.key_at_start: Secret | None = None
        self.watch = observe.CmdlineWatch(self._secret_bytes)
        self.baseline: Snapshot | None = None
        self.current: Served | None = None

    # -- the key, read when it is there, never shown

    def secret(self) -> Secret | None:
        if self._secret is None:
            self._secret = Secret.read(self.key_file)
            if self.key_at_start is None:
                self.key_at_start = self._secret
        return self._secret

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

    def snapshot(self) -> Snapshot:
        return observe.take_snapshot(run=self.query, names=self.names)

    def problems(self, snapshot: Snapshot | None = None) -> list[str]:
        assert self.baseline is not None, "the session has not begun"
        return observe.nothing_running_problems(
            snapshot or self.snapshot(),
            names=self.names,
            ports=self.settings.ports,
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

    # -- the session's life

    def begin(self) -> None:
        """Check that nothing is running, then take the baseline (listeners, free memory, the key file) and start
        the command-line watch. Raises SettingError naming what runs: the tier never stops a server it did not
        start."""
        if sys.platform != "linux":
            raise SettingError("tests/spark run on the Spark (Linux), not here")
        snapshot = self.snapshot()
        self.baseline = snapshot
        found = self.problems(snapshot)
        if found:
            self.baseline = None
            raise SettingError(
                "something is serving or left over; the Spark tier starts only with nothing running (stopping a "
                "server needs the owner's OK):\n  " + "\n  ".join(found)
            )
        self.secret()
        self.watch.start()

    def end(self) -> None:
        """Stop what the session started, if a test left it running, then the watch."""
        try:
            if self.current is not None:
                self.stop()
        finally:
            self.watch.stop()

    def command(self, *args: str, bind: str | None = None, hf_canary: bool = True, timeout: float = 3600) -> Run:
        env = cli_env(self.settings.env, self.canaries, bind=bind, hf_canary=hf_canary)
        return run_cli(self.settings.cli, ["--yes", *args], env=env, secret=self.secret(), timeout=timeout)

    def serve(self, target: Target, *, bind: str | None = None) -> Served:
        """`target` serving, with `bind` (the environment's BIND when None): the start this session already made of
        it, or a new one, observed right after it returns."""
        bind = bind or self.settings.bind
        if self.current is not None and self.current.target == target and self.current.bind == bind:
            return self.current
        start = self.command("start", target.model, "--engine", target.engine, bind=bind)
        self._secret = None  # a first start writes the key file
        served = Served(target, bind, start)
        self.current = served
        if served.up:
            self.observe(served)
        return served

    def observe(self, served: Served) -> None:
        assert self.baseline is not None, "the session has not begun"
        snapshot = self.snapshot()
        served.listeners = observe.new_listeners(self.baseline.listeners, snapshot.listeners)
        sids = set()
        for path in snapshot.pid_files:
            try:
                pid = observe.pid_of_file(path.read_bytes())
            except OSError:
                continue
            if pid is not None:
                sids.add(pid)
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


def wrong_and_missing_key_outcomes(
    host: str, ports: Sequence[int], routes: Sequence[str], *, timeout: float = 15
) -> dict[str, str]:
    """The harness's own probes without a key and with a wrong one: `<port><route> <how>` -> its outcome."""
    outcomes = {}
    for port in ports:
        for route in routes:
            for how, bearer in (("without a key", None), ("with a wrong key", observe.WRONG_KEY)):
                outcomes[f"{host}:{port}{route} {how}"] = observe.probe(
                    host, port, route, bearer=bearer, timeout=timeout
                )
    return outcomes


def unrefused(outcomes: Mapping[str, str]) -> dict[str, str]:
    return {probe: outcome for probe, outcome in outcomes.items() if not observe.refused(outcome)}


def builds_index(chosen: Sequence[Target]) -> dict[str, int]:
    return {target.id: index for index, target in enumerate(chosen)}


def tier_settings() -> SparkSettings:
    """The tier's settings, from the environment pytest runs in."""
    return SparkSettings.from_env(os.environ)


def tier_targets() -> list[Target]:
    """The builds the tier serves: every build, or those SPARK_LLM_SPARK_BUILDS names."""
    return targets(tier_settings().builds)
