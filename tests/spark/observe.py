"""What the Spark tier observes, and how it judges it (design, Verification on the Spark): the harness, not the package,
observes and judges. Pure readers of what the machine shows (`ss -ltnpH`, a `docker ps` listing, /proc, sysfs), the
judgments the design defines ("nothing running", the exposure rule, the key and canary scans), and the harness's own
HTTP probes. tests/unit/test_spark_observe.py checks every one against made-up machine output.

"Nothing running" (design): no process whose command line holds an engine or proxy marker, no `spark-llm=1` container,
no `llm-*` or `qwen38-flash-next` container, PORT, VG_PORT and SG_PORT free, no PID files, and memory back near its
baseline. The markers and PID files are spelled here from the state folder, as spark-llm.sh spells them (58-172,
784-785); test_state_names_are_the_packages_identities checks that the package derives the same ones.

Nothing here prints, logs or keeps the API key: a Secret shows only a fingerprint, a scan names the file or process
that holds it and never the text around it."""

import hashlib
import http.client
import ipaddress
import os
import re
import secrets
import socket
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

GIB = 1 << 30
SMALL_FILE = 1 << 20  # a file at least this large in an engine folder is a release or a binary
PROC = Path("/proc")
NET = Path("/sys/class/net")
ROUTES = Path("/proc/net/route")
BENCHMARK_CONTAINERS_ARGV = ["docker", "ps", "--format", "{{.Names}}\t{{.Image}}"]
BENCHMARK_IMAGES = ("spark-llm-aider-benchmark", "cybench/cybench")  # Aider's benchmark image, Cybench's agent
LISTENERS_ARGV = ["ss", "-ltnpH"]
CONTAINERS_ARGV = ["docker", "ps", "-a", "--format", '{{.Names}}\t{{.Label "spark-llm"}}']
LABEL_VALUE = "1"  # docker run --label spark-llm=1
KIT_CONTAINER = "qwen38-flash-next"  # the name myllmbox's run.sh gives its container (spark-llm.sh VM_NAME)
PROXY_MARKER = "auth-proxy.py --listen"  # VG_PROXY_MARK, the key proxy's (veloGB10's and SGLang's)
WRONG_KEY = "spark-llm-probe-wrong-key"  # the value spark-llm.sh's own key check sends; not a secret
CANARY_NAMES = ("HF_TOKEN", "OPENAI_API_KEY", "CC")  # the design's canaries, exported before each tool runs
PROBE_BODY = b'{"model": "probe", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}'
_SLASHES = re.compile(r"/{2,}")


# ---------------------------------------------------------------- listeners


@dataclass(frozen=True, order=True)
class Listener:
    """A listening TCP socket: its address as ss prints it (IPv6 without brackets, no %interface; `*` for a
    dual-stack wildcard), its port, and ss's `users:((...))` text when it shows one."""

    address: str
    port: int
    users: str = field(default="", compare=False)

    @property
    def endpoint(self) -> str:
        return f"[{self.address}]:{self.port}" if ":" in self.address else f"{self.address}:{self.port}"

    def described(self) -> str:
        return f"{self.endpoint} ({self.users})" if self.users else self.endpoint


def parse_ss(text: str) -> list[Listener]:
    """The listeners of `ss -ltnpH` (or `ss -ltn`, whose header line is skipped): State Recv-Q Send-Q Local:Port
    Peer:Port [Process]."""
    listeners = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 5 or fields[0] != "LISTEN":
            continue
        address, _, port = fields[3].rpartition(":")
        address = address.split("%", 1)[0]  # 127.0.0.53%lo, [fe80::1]%eth0
        if address.startswith("[") and address.endswith("]"):
            address = address[1:-1]
        listeners.append(Listener(address, int(port), " ".join(fields[5:])))
    return listeners


def is_loopback(address: str) -> bool:
    """Whether `address` is on the loopback: 127.0.0.0/8, ::1, or an IPv4-mapped loopback address."""
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return False
    mapped = getattr(parsed, "ipv4_mapped", None)
    return parsed.is_loopback or (mapped is not None and mapped.is_loopback)


def _same_address(listening: str, bind: str) -> bool:
    """A listener's address is BIND's: the same text, or ss's dual-stack wildcard `*` for BIND=0.0.0.0."""
    return listening == bind or (listening == "*" and bind == "0.0.0.0")


def exposure_problems(listeners: Iterable[Listener], *, bind: str, port: int) -> list[str]:
    """The design's exposure rule: every new listener is BIND:PORT or on the loopback; one line per other one. With
    BIND=0.0.0.0, Docker's `-p PORT:...` also listens on [::]:PORT: beside a 0.0.0.0:PORT listener that is the same
    exposure on IPv6, and is accepted (review of Task 29, F20); alone it is not."""
    found = list(listeners)
    v4_wildcard = any(item.port == port and _same_address(item.address, bind) for item in found)
    return [
        f"{listener.described()} is neither {bind}:{port} (BIND:PORT) nor on the loopback"
        for listener in found
        if not (
            is_loopback(listener.address)
            or (listener.port == port and _same_address(listener.address, bind))
            or (listener.port == port and listener.address == "::" and bind == "0.0.0.0" and v4_wildcard)
        )
    ]


def new_listeners(before: Iterable[Listener], after: Iterable[Listener]) -> list[Listener]:
    """The listeners of `after` whose address and port `before` lacks."""
    known = {(listener.address, listener.port) for listener in before}
    return [listener for listener in after if (listener.address, listener.port) not in known]


def listening_on(listeners: Iterable[Listener], port: int) -> list[Listener]:
    return [listener for listener in listeners if listener.port == port]


# ---------------------------------------------------------------- containers


@dataclass(frozen=True)
class Container:
    name: str
    label: str  # the value of its spark-llm label, "" without one


def parse_containers(text: str) -> list[Container]:
    """The lines of CONTAINERS_ARGV: `<name>\\t<spark-llm label>`."""
    containers = []
    for line in text.splitlines():
        if line.strip():
            name, _, label = line.partition("\t")
            containers.append(Container(name.strip(), label.strip()))
    return containers


def is_ours(container: Container) -> bool:
    """A container the design's "nothing running" counts: labeled spark-llm=1, or named llm-* or qwen38-flash-next."""
    return container.label == LABEL_VALUE or container.name.startswith("llm-") or container.name == KIT_CONTAINER


# ---------------------------------------------------------------- the state's names


@dataclass(frozen=True)
class StateNames:
    markers: tuple[str, ...]
    pid_files: tuple[Path, ...]


def state_names(home: Path) -> StateNames:
    """The markers and PID files of the state folder `home`, as spark-llm.sh spells them: PS_MARK, ST_MARK, TF_MARK,
    VG_MARK and VG_PROXY_MARK (784-785), and PS_PID, ST_PID, TF_PID, VG_PID, VG_PROXY_PID and SG_PROXY_PID."""
    base = str(home)
    markers = (
        f"{base}/polystrata-data/strata-",
        f"{base}/strata-dsv41/spark-llm-",
        f"{base}/tensorfold/",
        f"{base}/velogb10/velogb10/gb10_inference",
        PROXY_MARKER,
    )
    pid_files = tuple(
        home / name
        for name in (
            ".polystrata.pid",
            ".strata.pid",
            ".tensorfold.pid",
            ".velogb10.pid",
            ".velogb10-proxy.pid",
            ".sglang-proxy.pid",
        )
    )
    return StateNames(markers, pid_files)


def package_identities(env: Mapping[str, str]) -> list[tuple[Path, str]]:
    """Every (PID file, marker) the package's engines declare for the state folder `env` names, read from a dry-run
    context: nothing is run and nothing is changed."""
    from spark_llm import app, cli
    from spark_llm.core.context import Ctx
    from spark_llm.paths import StatePaths
    from spark_llm.registry import Registry
    from spark_llm.settings import Settings

    settings = Settings.from_env(env, yes=True, dry_run=True)
    ports = cli.for_run(settings, cli.real_ports(settings))
    ctx = Ctx.build(settings, StatePaths(settings.home), ports, Registry.load())
    return [(identity.pid_file, identity.marker) for engine in app.engines(ctx) for identity in engine.identities()]


# ---------------------------------------------------------------- /proc


@dataclass(frozen=True)
class Process:
    pid: int
    sid: int
    comm: str
    argv: tuple[str, ...]

    def command_line(self) -> str:
        """`tr '\\0' ' ' < /proc/PID/cmdline` as native_pid reads it (the arguments joined by spaces)."""
        return " ".join(self.argv)


def _stat_fields(text: str) -> tuple[str, list[str]]:
    """(comm, the fields after it) of a /proc/PID/stat line; comm may hold spaces and parentheses."""
    return text[text.index("(") + 1 : text.rindex(")")], text[text.rindex(")") + 2 :].split()


def read_processes(proc: Path = PROC) -> list[Process]:
    """Every process /proc lists, by PID: its session, its name and its argv. A process that goes away while it is
    read, or that cannot be read, is left out."""
    processes = []
    pids = sorted(int(entry.name) for entry in proc.iterdir() if entry.name.isdigit())
    for pid in pids:
        try:
            comm, fields = _stat_fields((proc / str(pid) / "stat").read_text(errors="replace"))
            raw = (proc / str(pid) / "cmdline").read_bytes()
        except OSError, ValueError:
            continue
        argv = tuple(part.decode("utf-8", "surrogateescape") for part in raw.split(b"\0")[:-1]) if raw else ()
        processes.append(Process(pid, int(fields[3]), comm, argv))
    return processes


def session_members(processes: Iterable[Process], sids: Collection[int]) -> list[Process]:
    return [process for process in processes if process.sid in sids]


def pid_of_file(data: bytes) -> int | None:
    """The PID of a PID file ("PID START", or an older "PID"): its first field, when it is a number."""
    fields = data.split(b"\n", 1)[0].split()
    return int(fields[0]) if fields and fields[0].isdigit() else None


def parse_meminfo(text: str) -> int:
    """MemAvailable of /proc/meminfo, in bytes."""
    for line in text.splitlines():
        name, _, value = line.partition(":")
        if name == "MemAvailable":
            return int(value.split()[0]) * 1024
    raise ValueError("/proc/meminfo has no MemAvailable line")


def environ_of(pid: int, proc: Path = PROC) -> bytes | None:
    """/proc/PID/environ, or None when it cannot be read (gone, or another user's)."""
    try:
        return (proc / str(pid) / "environ").read_bytes()
    except OSError:
        return None


# ---------------------------------------------------------------- nothing running


class Snapshot(NamedTuple):
    processes: list[Process]
    containers: list[Container]
    listeners: list[Listener]
    pid_files: list[Path]  # those of StateNames.pid_files that are there
    mem_available: int


def take_snapshot(*, proc: Path = PROC, run: Callable[[list[str]], str], names: StateNames) -> Snapshot:
    """What the machine shows now. `run(argv)` gives a program's standard output."""
    return Snapshot(
        processes=read_processes(proc),
        containers=parse_containers(run(CONTAINERS_ARGV)),
        listeners=parse_ss(run(LISTENERS_ARGV)),
        pid_files=[path for path in names.pid_files if os.path.lexists(path)],
        mem_available=parse_meminfo((proc / "meminfo").read_text()),
    )


def marker_holders(processes: Iterable[Process], markers: Sequence[str]) -> list[tuple[Process, str]]:
    """The processes whose command line holds a marker, runs of `/` collapsed in both (as the package's marker_in)."""
    found = []
    for process in processes:
        line = _SLASHES.sub("/", process.command_line())
        found += [(process, marker) for marker in markers if _SLASHES.sub("/", marker) in line]
    return found


def nothing_running_problems(
    snapshot: Snapshot, *, names: StateNames, ports: Sequence[int], baseline_mem: int, tolerance: int
) -> list[str]:
    """Why the machine is not as the design's "nothing running" says, one line each; [] when it is."""
    problems = [
        f"process {process.pid} ({process.comm}) holds the marker {marker!r}"
        for process, marker in marker_holders(snapshot.processes, names.markers)
    ]
    problems += [
        f"container {container.name} is there (spark-llm=1, or named llm-* or {KIT_CONTAINER})"
        for container in snapshot.containers
        if is_ours(container)
    ]
    for port in ports:
        using = listening_on(snapshot.listeners, port)
        if using:
            shown = ", ".join(f"{listener.endpoint} {listener.users}".strip() for listener in using)
            problems.append(f"port {port} is in use ({shown})")
    problems += [f"the PID file {path} is there" for path in snapshot.pid_files]
    below = baseline_mem - snapshot.mem_available
    if below > tolerance:
        problems.append(
            f"MemAvailable is {snapshot.mem_available / GIB:.1f} GiB, {below / GIB:.1f} GiB below its baseline of "
            f"{baseline_mem / GIB:.1f} GiB (tolerance {tolerance / GIB:.1f} GiB)"
        )
    return problems


# ---------------------------------------------------------------- the key and the canaries


class Secret:
    """The API key as the harness holds it: its value for the probes and the scans, shown only as a fingerprint."""

    __slots__ = ("_value", "sha256")

    def __init__(self, data: bytes) -> None:
        self._value = data.strip()
        self.sha256 = hashlib.sha256(data).hexdigest()  # of the file as written

    @classmethod
    def read(cls, path: Path) -> Secret | None:
        """The key file's key, or None when it is missing or empty."""
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None
        return cls(data) if data.strip() else None

    @property
    def value(self) -> bytes:
        return self._value

    @property
    def text(self) -> str:
        return self._value.decode("utf-8", "surrogateescape")

    def __repr__(self) -> str:
        return f"<secret sha256:{self.sha256[:12]}>"

    __str__ = __repr__


def env_names(environ: bytes) -> list[str]:
    """The variable names of an environment block (NUL-separated `NAME=value`), sorted, each once."""
    return sorted({entry.split(b"=", 1)[0].decode("utf-8", "replace") for entry in environ.split(b"\0") if entry})


def canaries_present(environ: bytes, canaries: Mapping[str, str]) -> list[str]:
    """The names of the canaries whose value is anywhere in `environ` (a block, or entries joined by NULs)."""
    return [name for name, value in canaries.items() if value.encode() in environ]


def make_canaries() -> dict[str, str]:
    """Fresh canary values for HF_TOKEN, OPENAI_API_KEY and CC: never a real credential, never shaped like one."""
    return {name: f"spark-llm-canary-{name.lower()}-{secrets.token_hex(8)}" for name in CANARY_NAMES}


# ---------------------------------------------------------------- the file scan


@dataclass
class FileScan:
    """What scan_files found: the files holding a needle (outside `allowed`), each allowed file's mode, the files
    left out for their size, those it could not read, and how many it read; with `as_root`, what each file this user
    cannot read gave when read as root ("found", "not found", or "not read (exit N)"). Never a file's text."""

    scanned: int = 0
    hits: list[str] = field(default_factory=list)
    allowed: dict[str, int] = field(default_factory=dict)
    large: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    as_root: dict[str, str] = field(default_factory=dict)


# The reader of a file this user cannot read (ruling R29-9): `dd` as root by its absolute path (not through sudo's
# secure_path), read-only, never following a link at the last part (nofollow), never waiting on a FIFO (nonblock),
# never taking a terminal (noctty), at most one byte more than the file's size (count=SIZE+1B, GNU dd's byte count),
# its bytes on its standard output, a pipe into the scan's own process. It is handed the path, never the key. Ported
# from verify/'s hardened reader (verify/harness/keys.py RootReader: review of Task 30, F5; re-review N1).
ROOT_DD = "/usr/bin/dd"
ROOT_READ = ("sudo", "-n", ROOT_DD)
ROOT_READ_FLAGS = ("iflag=nofollow,nonblock,noctty", "bs=1M", "status=none")
# Why a file was not read, beside dd's own exit status: each is recorded as "not read (exit N)".
NOT_RUN = -1  # sudo or dd did not run, or did not end in time
NOT_PLAIN = -2  # a folder on its way is a link or not a folder, or not the one it was before the read
NOT_SAME_FILE = -3  # not a regular file under the scan's root within its limit, or not the one it was before the read
WRONG_LENGTH = -4  # the read gave other than the file's size in bytes

type Reader = Callable[[Path], tuple[bytes | None, int]]


def folders_on_the_way(path: Path) -> list[tuple[int, int]] | None:
    """The (device, inode) of every folder on `path`'s way, from / to the folder holding it, each read with lstat;
    None when one is a link or not a folder (or gone), or when `path` is not absolute and plain (no `.` or `..`)."""
    if not path.is_absolute() or any(part in (".", "..") for part in path.parts):
        return None
    found = []
    for folder in reversed(path.parents):
        try:
            info = os.lstat(folder)
        except OSError:
            return None
        if not stat.S_ISDIR(info.st_mode):
            return None
        found.append((info.st_dev, info.st_ino))
    return found


def regular_file(path: Path) -> tuple[int, int, int, int] | None:
    """A regular file's (device, inode, size, mtime), read with lstat; None for anything else (a link included)."""
    try:
        info = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class RootReader:
    """The reader of one scan of `root` (an absolute folder, its own links resolved) up to `limit` bytes a file: before
    the read, every folder on the file's way must be a plain folder and the file a regular file under `root`, at most
    `limit` bytes large; dd reads at most its size plus one byte; after the read, the folders and the file must be the
    very ones they were (device, inode; the file's size and mtime too), and the bytes exactly its size. Anything else
    is "not read" (NOT_RUN, NOT_PLAIN, NOT_SAME_FILE, WRONG_LENGTH, or dd's own exit status), and nothing it read is
    kept: a folder swapped for a link, a FIFO, a device or a larger file put in its place, or a file that grows,
    between the walk and the read, gives no false hit and holds no more memory than the scan's limit, nor time. Its
    environment is PATH alone, its stdin nothing, its errors dropped; written nowhere and printed nowhere."""

    def __init__(self, root: Path, *, limit: int, timeout: float = 600) -> None:
        self.root = root
        self.limit = limit
        self.timeout = timeout

    def argv(self, path: Path, size: int) -> list[str]:
        return [*ROOT_READ, f"if={path}", *ROOT_READ_FLAGS, f"count={size + 1}B"]

    def __call__(self, path: Path) -> tuple[bytes | None, int]:
        if not path.is_relative_to(self.root):
            return None, NOT_SAME_FILE
        way = folders_on_the_way(path)
        if way is None:
            return None, NOT_PLAIN
        was = regular_file(path)
        if was is None or was[2] > self.limit:  # the scan's bound, not the size seen now
            return None, NOT_SAME_FILE
        try:
            done = subprocess.run(
                self.argv(path, was[2]), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")}, timeout=self.timeout, check=False,
            )  # fmt: skip
        except OSError, subprocess.TimeoutExpired:
            return None, NOT_RUN
        if done.returncode != 0:
            return None, done.returncode
        if folders_on_the_way(path) != way:
            return None, NOT_PLAIN
        if regular_file(path) != was:
            return None, NOT_SAME_FILE
        if len(done.stdout) != was[2]:
            return None, WRONG_LENGTH
        return done.stdout, 0


# The reader scan_files uses for every scan, when one is put here; else each scan reads through a RootReader of its
# own root and limit. verify/'s harness puts its own (the hardened reader this one ports) here for a scan it runs
# (harness_root_reader), and refuses a checkout without this name.
read_as_root: Reader | None = None


def scan_files(
    root: Path, needles: Sequence[bytes], *, allowed: Collection[str], limit: int, as_root: bool = False
) -> FileScan:
    """Every regular file under `root` (links not followed) up to `limit` bytes, searched for each needle. A file
    whose path relative to `root` is in `allowed` is not a hit; its mode is recorded instead. A file this user cannot
    read is unreadable, unless `as_root` (the tier under SPARK_LLM_SPARK_TESTS=1, the harness under VERIFY_OWNER_OK=1:
    ruling R29-9): then it is read as root (RootReader, bounded by `root` and `limit`, or the reader put in
    read_as_root) and searched here, and only one root cannot read, or that is not the file the walk found, is
    unreadable. A folder this user cannot list is unreadable either way."""
    scan = FileScan()
    root = root.resolve()  # every folder on a file's way is checked from / (RootReader): the root's links resolved once
    reader = read_as_root if read_as_root is not None else RootReader(root, limit=limit)

    def unlistable(error: OSError) -> None:
        scan.unreadable.append(Path(error.filename).relative_to(root).as_posix())

    for folder, dirs, files in os.walk(root, onerror=unlistable):
        dirs.sort()
        for name in sorted(files):
            path = Path(folder) / name
            rel = path.relative_to(root).as_posix()
            try:
                info = path.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            if info.st_size > limit:
                scan.large.append(rel)
                continue
            try:
                data = path.read_bytes()
            except PermissionError:
                if not as_root:
                    scan.unreadable.append(rel)
                    continue
                read, code = reader(path)
                if read is None:
                    scan.unreadable.append(rel)
                    scan.as_root[rel] = f"not read (exit {code})"
                    continue
                data = read
                scan.as_root[rel] = "found" if any(needle in data for needle in needles) else "not found"
            except OSError:
                scan.unreadable.append(rel)
                continue
            scan.scanned += 1
            if rel in allowed:
                scan.allowed[rel] = stat.S_IMODE(info.st_mode)
            elif any(needle in data for needle in needles):
                scan.hits.append(rel)
    return scan


# ---------------------------------------------------------------- the command-line watch


@dataclass(frozen=True)
class Hit:
    pid: int
    comm: str
    at: float


class CmdlineWatch:
    """The design's background scan of every process's command line for the key, every `interval` seconds. It
    records the process that held it (PID and name), never its command line. Before the key file exists there is
    nothing to look for, and a pass does not count as a scan."""

    def __init__(self, secret: Callable[[], bytes | None], *, proc: Path = PROC, interval: float = 0.1) -> None:
        self._secret = secret
        self._proc = proc
        self.interval = interval
        self.scans = 0
        self.hits: list[Hit] = []
        self.errors = 0
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

    def scan_once(self) -> None:
        value = self._secret()
        if not value:
            return
        for entry in self._proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                data = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if value in data:
                try:
                    comm = (entry / "comm").read_text(errors="replace").strip()
                except OSError:
                    comm = "?"
                self.hits.append(Hit(int(entry.name), comm, time.time()))
        self.scans += 1

    def _loop(self) -> None:
        while not self._stopping.is_set():
            try:
                self.scan_once()
            except OSError:
                self.errors += 1
            self._stopping.wait(self.interval)

    def start(self) -> None:
        self._stopping.clear()
        self._thread = threading.Thread(target=self._loop, name="cmdline watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        if self._thread is not None:
            self._thread.join()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()


# ---------------------------------------------------------------- probes


def probe(host: str, port: int, path: str, *, bearer: str | None, timeout: float, body: bytes = PROBE_BODY) -> str:
    """The harness's own POST to http://host:port/path, through no proxy: `HTTP <status>`, `refused`, `timeout`, or
    `error: <kind>` (a reset connection, an answer that is not HTTP). `bearer` goes in an Authorization header."""
    connection = http.client.HTTPConnection(host, port, timeout=timeout)
    headers = {"Content-Type": "application/json"}
    if bearer is not None:
        headers["Authorization"] = f"Bearer {bearer}"
    try:
        connection.request("POST", path, body, headers)
        response = connection.getresponse()
        response.read()
        return f"HTTP {response.status}"
    except ConnectionRefusedError:
        return "refused"
    except TimeoutError:
        return "timeout"
    except (OSError, http.client.HTTPException) as error:
        return f"error: {type(error).__name__}"
    finally:
        connection.close()


def refused(outcome: str) -> bool:
    """A probe without the key, or with a wrong one, was refused: 401 or 403, or no connection at all."""
    return outcome in ("HTTP 401", "HTTP 403", "refused")


def lan_answer_ok(port: int, outcome: str, *, bind: str, bind_port: int) -> bool:
    """A LAN probe without the key, or with a wrong one: at BIND:PORT, with BIND not on the loopback, the server must
    answer 401 or 403 (a refused connection there means no server was probed: review of Task 29, F18); any other
    port may also refuse the connection."""
    if port == bind_port and not is_loopback(bind):
        return outcome in ("HTTP 401", "HTTP 403")
    return refused(outcome)


def lan_address() -> str | None:
    """The address this machine reaches its network from (the source of its default route); no packet is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 9))  # TEST-NET-1: connecting a UDP socket only picks the route
        except OSError:
            return None
        address = sock.getsockname()[0]
    return None if address in ("0.0.0.0", "") or is_loopback(address) else str(address)


# ---------------------------------------------------------------- nothing downloaded


type TreeState = dict[str, tuple[int, int, int]]


def tree_state(root: Path) -> TreeState:
    """Every file and link under `root` (links not followed): its size, modification time (ns) and inode."""
    state: TreeState = {}
    for folder, dirs, files in os.walk(root):
        dirs.sort()
        for name in files + [d for d in dirs if (Path(folder) / d).is_symlink()]:
            path = Path(folder) / name
            info = path.lstat()
            state[path.relative_to(root).as_posix()] = (info.st_size, info.st_mtime_ns, info.st_ino)
    return state


def tree_changes(before: TreeState, after: TreeState) -> list[str]:
    """One line per file changed, added or removed, by path."""
    lines = []
    for path in sorted(before.keys() | after.keys()):
        if path not in after:
            lines.append(f"{path}: removed")
        elif path not in before:
            lines.append(f"{path}: added")
        elif before[path] != after[path]:
            lines.append(f"{path}: changed (size, mtime or inode)")
    return lines


def default_interface(routes: str) -> str | None:
    """The interface of the default route (destination 0.0.0.0, the lowest metric) in /proc/net/route's text."""
    found: list[tuple[int, str]] = []
    for line in routes.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 7 and fields[1] == "00000000" and fields[6].isdigit():
            found.append((int(fields[6]), fields[0]))
    return min(found)[1] if found else None


def rx_bytes(net: Path = NET, routes: Path = ROUTES) -> int:
    """The bytes the default route's interface has received: container traffic also crosses docker0 and a veth, and
    a veth that goes away takes its count with it (review of Task 29, F21). Without a default route, every interface
    but the loopback."""
    try:
        interface = default_interface(routes.read_text())
    except OSError:
        interface = None
    names = [interface] if interface else [entry.name for entry in sorted(net.iterdir()) if entry.name != "lo"]
    return sum(int((net / name / "statistics" / "rx_bytes").read_text().strip()) for name in names)


def large_changes(before: TreeState, after: TreeState, size: int) -> list[str]:
    """tree_changes, of the files at least `size` bytes on either side: a large file of an engine folder changed or
    added is a download (review of Task 29, F17)."""
    big = {path for state in (before, after) for path, (length, _, _) in state.items() if length >= size}
    return tree_changes({k: v for k, v in before.items() if k in big}, {k: v for k, v in after.items() if k in big})


# ---------------------------------------------------------------- what else may be running


def lock_holders(locks: str, inode: int) -> list[int]:
    """The PIDs holding a flock on the file with this inode, from /proc/locks (`N: FLOCK ADVISORY WRITE PID
    MAJ:MIN:INODE ...`; a `->` line waits and holds nothing)."""
    holders = []
    for line in locks.splitlines():
        fields = line.split()
        if len(fields) >= 6 and fields[1] == "FLOCK" and fields[5].rsplit(":", 1)[-1] == str(inode):
            holders.append(int(fields[4]))
    return holders


def benchmark_containers(listing: str) -> list[str]:
    """The containers of BENCHMARK_CONTAINERS_ARGV's listing that run a benchmark: Aider's and Cybench's."""
    found = []
    for line in listing.splitlines():
        name, _, image = line.partition("\t")
        if any(marker in image for marker in BENCHMARK_IMAGES):
            found.append(f"{name.strip()} ({image.strip()})")
    return found


KEY_SHAPE = re.compile(r"sk-local-[0-9a-f]{32}")  # a key the package makes (core/apikey.py)


def leaks(text: str, secret: Secret | None, canaries: Mapping[str, str]) -> list[str]:
    """What a tool's output must never hold and does: the key, any other key-shaped string (another state's key, one
    the harness could not read: re-review N3), and each canary by its variable (review of Task 29, F8)."""
    own = secret.text if secret is not None and secret.text else None
    found = ["the API key"] if own is not None and own in text else []
    if any(match != own for match in KEY_SHAPE.findall(text)):
        found.append("a key-shaped string")
    return found + [f"the {name} canary" for name, value in canaries.items() if value and value in text]
