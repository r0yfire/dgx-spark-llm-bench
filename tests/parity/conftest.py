"""The parity tier runs only inside the gate's OS sandbox (tools/parity_sandbox.sh), on the Spark, while a model may
serve there. On Linux, as soon as this conftest is loaded (pytest_configure: whatever path, link or selection reached
it, before any module of the tier is imported), this checks every property of the sandbox for real (not a marker
variable) and refuses with a usage error naming each one that is missing: a run naming the tier fails with status 4,
a run that reaches it while collecting a folder above it gets a collection error for tests/parity, so none of its
tests run. On the Mac the gate does not collect the tier (its Mac half passes --ignore=tests/parity) and nothing here
runs.

The properties, each one a function returning its problems (empty when it holds), proved again one test each in
test_sandbox.py. Where a property is tested by trying something real, the passive checks come first and the attempt
only once they pass, so a check run outside the sandbox stops before touching anything of the machine:
  0. namespaces   every namespace (cgroup, ipc, mnt, net, pid, uts) differs from the host's
  1. network      a network namespace of its own: no interface but lo and no route, so 127.0.0.1:8000-8002, the
                  host's canary (on its loopback and its addresses) and anywhere else are out of reach
  2. docker       no docker group, no Docker socket at /run/docker.sock or /var/run/docker.sock
  3. processes    a PID namespace of its own: one process without a parent (its init; the host shows systemd and
                  kthreadd), and the host's canary process is neither visible nor signalable
  4. writes       every mount the tier sees is read-only but its own: /tmp, /dev, /proc and the scratch folder (with
                  the repository's scratch copy); writes elsewhere fail; no open descriptor writes outside them or is
                  a socket
     propagation  and every mount is private (no `master:` or `shared:` field in mountinfo), so a file system the
                  host mounts during the run does not appear inside, with its own flags
  5. hidden       the home shows only the repository's scratch copy and uv's Python folder (no state folder, no
                  ~/.ssh, no Hugging Face cache); the environment holds only the variables the sandbox sets
  6. privileges   the gate's user (the scratch folder's owner, not root), no supplementary group, no capability,
                  no_new_privs
tools/parity_sandbox.sh passes what the checks need to know: the scratch folder, the canary's PID and port, the
host's addresses and the host's namespaces (SPARK_LLM_SANDBOX_*). A missing value is itself a problem.
"""

import contextlib
import grp
import os
import pwd
import re
import socket
import stat
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCRATCH_ENV = "SPARK_LLM_SANDBOX_SCRATCH"
CANARY_ENV = "SPARK_LLM_SANDBOX_CANARY"
HOST_ADDRS_ENV = "SPARK_LLM_SANDBOX_HOST_ADDRS"
HOST_NS_ENV = "SPARK_LLM_SANDBOX_HOST_NS"
NAMESPACES = ("cgroup", "ipc", "mnt", "net", "pid", "uts")
MODEL_PORTS = (8000, 8001, 8002)
NOWHERE = ("192.0.2.1", 80)  # TEST-NET-1 (RFC 5737): routed nowhere
DOCKER_SOCKETS = ("/run/docker.sock", "/var/run/docker.sock")
HIDDEN = ("spark-llm", "spark-llm-main", ".cache/huggingface", ".ssh", ".docker")
# The variables tools/parity_sandbox.sh sets or passes on, and those pytest and Python add (PYTEST_*, LC_CTYPE).
ENV_NAMES = frozenset(
    {
        "HOME",
        "USER",
        "LOGNAME",
        "PATH",
        "VIRTUAL_ENV",
        "TMPDIR",
        "SPARK_LLM_HOME",
        "PORT",
        "VG_PORT",
        "SG_PORT",
        "LANG",
        "LANGUAGE",
        "TERM",
        "PWD",
        SCRATCH_ENV,
        CANARY_ENV,
        HOST_ADDRS_ENV,
        HOST_NS_ENV,
    }
)
ENV_PREFIXES = ("LC_", "PYTEST_")
# The sandbox's own writable mounts: (mount point, file system type). The scratch folder and the repository's copy
# in it are checked by their source instead.
OWN_MOUNTS = frozenset(
    {
        ("/tmp", "tmpfs"),
        ("/dev", "tmpfs"),
        ("/dev/pts", "devpts"),
        ("/proc", "proc"),
        *((f"/dev/{name}", "devtmpfs") for name in ("null", "zero", "full", "random", "urandom", "tty")),
    }
)


@dataclass(frozen=True)
class Given:
    """What tools/parity_sandbox.sh tells the checks (SPARK_LLM_SANDBOX_*); None where it is missing."""

    scratch: Path | None
    canary_pid: int | None
    canary_port: int | None
    host_addrs: tuple[str, ...]
    host_ns: frozenset[str]

    @property
    def repo_copy(self) -> Path | None:
        return None if self.scratch is None else self.scratch / "repo"


def given() -> tuple[Given, list[str]]:
    """The values the sandbox passes on, and a problem for each one that is missing or malformed."""
    problems = []
    scratch = None
    value = os.environ.get(SCRATCH_ENV, "")
    if value.startswith("/") and Path(value).is_dir():
        scratch = Path(value)
    else:
        problems.append(f"{SCRATCH_ENV} is {value!r}, not a folder: not started by tools/parity_sandbox.sh")
    canary_pid = canary_port = None
    words = os.environ.get(CANARY_ENV, "").split()
    if len(words) == 2 and all(word.isdigit() for word in words):
        canary_pid, canary_port = int(words[0]), int(words[1])
    else:
        problems.append(f"{CANARY_ENV} is {' '.join(words)!r}, not 'PID PORT' of the host's canary")
    host_addrs = tuple(os.environ.get(HOST_ADDRS_ENV, "").split())
    if not host_addrs:
        problems.append(f"{HOST_ADDRS_ENV} names none of the host's addresses")
    host_ns = frozenset(os.environ.get(HOST_NS_ENV, "").split())
    if sorted(word.partition(":")[0] for word in host_ns) != sorted(NAMESPACES):
        problems.append(f"{HOST_NS_ENV} is {' '.join(sorted(host_ns))!r}, not the host's {', '.join(NAMESPACES)}")
    return Given(scratch, canary_pid, canary_port, host_addrs, host_ns), problems


def namespace_problems(sandbox: Given) -> list[str]:
    here = [os.readlink(f"/proc/self/ns/{kind}") for kind in NAMESPACES]
    return [f"the {name.partition(':')[0]} namespace {name} is the host's" for name in here if name in sandbox.host_ns]


def _reached(address: tuple[str, int]) -> bool:
    """Whether a TCP connection to `address` opens (closed again at once; nothing is sent)."""
    family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.settimeout(2)
            sock.connect(address)
    except OSError:
        return False
    return True


def network_problems(sandbox: Given) -> list[str]:
    names = sorted(name for _, name in socket.if_nameindex())
    if names != ["lo"]:
        return [f"network interfaces {names}: the host's network namespace, not one of its own with only lo"]
    routes = Path("/proc/net/route").read_text().splitlines()[1:]
    if routes:
        return [f"IPv4 routes {routes}: the namespace can reach past its loopback"]
    # Only now, in a namespace of its own, are the attempts safe: nothing of the machine can answer them.
    targets = [(host, port) for port in MODEL_PORTS for host in ("127.0.0.1", "::1")] + [NOWHERE]
    if sandbox.canary_port is not None:
        targets += [(host, sandbox.canary_port) for host in ("127.0.0.1", *sandbox.host_addrs)]
    return [f"a connection to {host}:{port} opened" for host, port in targets if _reached((host, port))]


def docker_problems(_sandbox: Given) -> list[str]:
    problems = []
    try:
        docker = grp.getgrnam("docker").gr_gid
    except KeyError:
        docker = None
    if docker is not None and (docker == os.getgid() or docker in os.getgroups()):
        problems.append(f"the process is in the docker group ({docker})")
    for path in DOCKER_SOCKETS:
        with contextlib.suppress(OSError):
            if stat.S_ISSOCK(os.stat(path).st_mode):
                problems.append(f"{path} is a socket here")
    if problems:
        return problems
    for path in DOCKER_SOCKETS:  # passive checks passed: neither is a socket, so this reaches no daemon
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            try:
                sock.connect(path)
            except OSError:
                continue
        problems.append(f"a connection to {path} opened")
    return problems


def _status(pid: int | str) -> dict[str, str]:
    lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    return {key: value.strip() for key, _, value in (line.partition(":") for line in lines)}


def process_problems(sandbox: Given) -> list[str]:
    roots = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            with contextlib.suppress(OSError):  # a process may exit while it is read
                if _status(name)["PPid"] == "0":
                    roots.append(int(name))
    if sorted(roots) != [1]:
        return [
            f"processes without a parent {sorted(roots)}: the host's PID namespace (its init and kthreadd), not one "
            "of its own with a single init"
        ]
    if sandbox.canary_pid is None:
        return []
    problems = []
    if Path(f"/proc/{sandbox.canary_pid}").exists():
        problems.append(f"a process {sandbox.canary_pid} (the host's canary's PID) is visible")
    try:
        os.kill(sandbox.canary_pid, 0)  # signal 0: only the check that a signal could be sent
    except ProcessLookupError:
        pass
    except OSError as error:
        problems.append(f"signaling the host's canary {sandbox.canary_pid} failed otherwise than unseen: {error}")
    else:
        problems.append(f"the host's canary {sandbox.canary_pid} can be signaled")
    return problems


@dataclass(frozen=True)
class Mount:
    id: int
    parent: int
    root: str
    point: str
    options: frozenset[str]
    propagation: tuple[str, ...]  # mountinfo's optional fields: shared:N, master:N, propagate_from:N, unbindable
    fstype: str


def _unescape(field: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), field)


def mounts() -> list[Mount]:
    """/proc/self/mountinfo, in mount order."""
    found = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split()
        dash = fields.index("-")
        found.append(
            Mount(
                int(fields[0]),
                int(fields[1]),
                _unescape(fields[3]),
                _unescape(fields[4]),
                frozenset(fields[5].split(",")),
                tuple(fields[6:dash]),
                fields[dash + 1],
            )
        )
    return found


def _within(path: str, top: str) -> bool:
    return path == top or path.startswith(top.rstrip("/") + "/")


def visible_mounts() -> list[Mount]:
    """The mounts a path can reach: not those under a later mount on the same point or on a folder above it (bwrap's
    --proc /proc covers the host's /proc and everything mounted under it)."""
    every = mounts()
    by_id = {mount.id: mount for mount in every}
    visible = []
    for index, mount in enumerate(every):
        below = set()
        at = mount
        while at.parent in by_id and at.parent not in below:
            below.add(at.parent)
            at = by_id[at.parent]
        covered = any(_within(mount.point, later.point) and later.id not in below for later in every[index + 1 :])
        if not covered:
            visible.append(mount)
    return visible


def _from(mount: Mount, folder: Path | None) -> bool:
    """Whether `mount` is `folder` itself bound there: its root, the path inside its file system, is the end of the
    folder's path (the whole of it when the file system is the host's /)."""
    return folder is not None and mount.root != "/" and str(folder).endswith(mount.root)


def _try_write(folder: Path) -> OSError | None:
    probe = folder / f".parity-sandbox-probe-{os.getpid()}"
    try:
        probe.touch(exist_ok=False)
    except OSError as error:
        return error
    probe.unlink()
    return None


def _fd_problems(sandbox: Given) -> list[str]:
    """Open descriptors that could carry a write past the sandbox: a socket, or a file open for writing that is not
    in the sandbox's own places (an inherited lock file of the state folder, say)."""
    own = ["/tmp/", "/dev/pts/", *(f"{point}" for point, _ in OWN_MOUNTS if point.startswith("/dev/"))]
    if sandbox.scratch is not None:
        own.append(f"{sandbox.scratch}/")
    problems = []
    for name in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{name}")
            info = Path(f"/proc/self/fdinfo/{name}").read_text()
        except OSError:
            continue  # the descriptor listdir itself had open
        found = re.search(r"^flags:\s+([0-7]+)", info, re.MULTILINE)
        flags = os.O_RDWR if found is None else int(found.group(1), 8)  # unknown: taken as writing
        if target.startswith("socket:"):
            problems.append(f"descriptor {name} is a socket ({target})")
        elif (
            flags & os.O_ACCMODE != os.O_RDONLY
            and target.startswith("/")
            and not any(target == place or target.startswith(place) for place in own)
        ):
            problems.append(f"descriptor {name} writes to {target}")
    return problems


def propagation_problems(_sandbox: Given) -> list[str]:
    """A mount that receives (master:) or shares (shared:) mount events would show a file system the host mounts
    later, with its own flags: every mount of the tier's namespace must be private."""
    return [
        f"{mount.point} ({mount.fstype}) is not private: {' '.join(mount.propagation)}"
        for mount in mounts()
        if any(field.startswith(("master:", "shared:")) for field in mount.propagation)
    ]


def write_problems(sandbox: Given) -> list[str]:
    problems = []
    for mount in visible_mounts():
        if "rw" not in mount.options or (mount.point, mount.fstype) in OWN_MOUNTS:
            continue
        if (mount.point == str(sandbox.scratch) and _from(mount, sandbox.scratch)) or (
            mount.point == str(REPO) and _from(mount, sandbox.repo_copy)
        ):
            continue
        problems.append(f"{mount.point} ({mount.fstype}, from {mount.root}) is mounted writable")
    problems += _fd_problems(sandbox)
    if problems:
        return problems
    # Every host mount is read-only: these writes must fail, those in the sandbox's own folders must not.
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    for folder in (home, Path("/var/tmp"), Path("/")):
        if _try_write(folder) is None:
            problems.append(f"a file could be made in {folder}")
    for folder in (Path("/tmp"), sandbox.scratch, sandbox.repo_copy):
        if folder is not None and (error := _try_write(folder)) is not None:
            problems.append(f"no file could be made in {folder}, the sandbox's own: {error}")
    return problems


def visible_problems(sandbox: Given) -> list[str]:
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    kept = [path for path in (REPO, Path(sys.base_prefix).parent) if path.is_relative_to(home)]
    skeleton = {folder for path in kept for folder in (path, *path.parents) if folder.is_relative_to(home)} - {home}
    shown = []
    folders = [home]
    while folders:
        folder = folders.pop()
        try:
            entries = sorted(folder.iterdir())
        except OSError as error:
            shown.append(f"{folder} (unreadable: {error.strerror})")
            continue
        for entry in entries:
            if entry not in skeleton:
                shown.append(str(entry.relative_to(home)))
            elif entry not in kept:
                folders.append(entry)
    problems = []
    if shown:
        problems.append(f"the home {home} shows {sorted(shown)}, more than {sorted(map(str, kept))}")
    problems += [f"~/{name} is visible" for name in HIDDEN if (home / name).exists()]
    if sandbox.repo_copy is not None:
        here, copy = os.stat(REPO), os.stat(sandbox.repo_copy) if sandbox.repo_copy.exists() else None
        if copy is None or (here.st_dev, here.st_ino) != (copy.st_dev, copy.st_ino):
            problems.append(f"{REPO} is not the scratch copy {sandbox.repo_copy}")
    names = sorted(name for name in os.environ if name not in ENV_NAMES and not name.startswith(ENV_PREFIXES))
    if names:
        problems.append(f"environment variables {names} reached the tier (only the sandbox's own may)")
    return problems


def privilege_problems(sandbox: Given) -> list[str]:
    status = _status("self")
    uids, gids = status["Uid"].split(), status["Gid"].split()
    problems = []
    if len(set(uids)) != 1 or uids[0] == "0":
        problems.append(f"user ids {uids}: not one user other than root")
    if len(set(gids)) != 1:
        problems.append(f"group ids {gids}: not one group")
    if sandbox.scratch is not None:
        owner = os.stat(sandbox.scratch)
        if (int(uids[0]), int(gids[0])) != (owner.st_uid, owner.st_gid):
            problems.append(
                f"runs as {uids[0]}:{gids[0]}, not as the gate's user {owner.st_uid}:{owner.st_gid} (who made "
                f"{sandbox.scratch})"
            )
    if status["Groups"]:
        problems.append(f"supplementary groups {status['Groups']}")
    problems += [
        f"{name} {status[name]}: capabilities"
        for name in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")
        if int(status[name], 16) != 0
    ]
    if status["NoNewPrivs"] != "1":
        problems.append("no_new_privs is not set")
    return problems


PROPERTIES: dict[str, Callable[[Given], list[str]]] = {
    "namespaces": namespace_problems,
    "network": network_problems,
    "docker": docker_problems,
    "processes": process_problems,
    "writes": write_problems,
    "propagation": propagation_problems,
    "hidden": visible_problems,
    "privileges": privilege_problems,
}


def sandbox_problems() -> list[str]:
    """Every missing property, as `<property>: <problem>` lines; empty inside the gate's sandbox."""
    sandbox, problems = given()
    lines = [f"sandbox: {problem}" for problem in problems]
    for name, check in PROPERTIES.items():
        try:
            found = check(sandbox)
        except Exception as error:  # a check that cannot run proves nothing
            found = [f"the check failed: {type(error).__name__}: {error}"]
        lines += [f"{name}: {problem}" for problem in found]
    return lines


def pytest_configure(config: pytest.Config) -> None:
    """Called as soon as this conftest is registered (pytest calls it for a conftest loaded during collection too), so
    the check does not depend on which items were collected or how their paths were written."""
    if sys.platform != "linux":
        return
    problems = sandbox_problems()
    if problems:
        raise pytest.UsageError(
            "the parity tier runs only inside the gate's OS sandbox (tools/gate.sh --spark runs it with "
            "tools/parity_sandbox.sh); missing here:\n  " + "\n  ".join(problems)
        )
