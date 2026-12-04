"""What the stubs need from Python, for both sides: trace records, the world's effects on the tree, and the dummy
processes that stand in for native servers.

Run as a script by the bash side (`python -I helpers.py <command> ...`), imported by the package side, so both apply
an effect or start a dummy the same way:

  helpers.py effects <side> <effects.json>         materialize a response's effects into the side's tree
  helpers.py launch <side> <pid file> <log> -- ARGV  record a native launch and start a dummy in its place; the
                                                     environment the server would get comes in on stdin, as `env -0`
                                                     printed it in the oracle's shell (never this process's own:
                                                     CPython adds LC_CTYPE under the C locale, PEP 538)
  helpers.py dummy -- ARGV                         the dummy itself (PARITY_DUMMY_* in its environment)

A failure of effects or launch is the harness's: it is written to <side>/errors as a `harness:` line (which fails
the case even while its owner has not landed) and the status is 3.

The record format: one file per call in <side>/trace, named <seconds.microseconds>-<pid>-<n> so the names sort in call
order, holding fields as `name NUL count NUL value NUL ...`; a pipe's standard input goes beside it in <name>.stdin.
"""

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

HELPERS = Path(__file__).resolve()
REPO_ROOT = HELPERS.parents[3]

# The environment variables whose VALUES a record keeps (normalized): the shell's own, the locale, and what the tools
# hand their programs (serve.sh's settings, the servers' key variables). Every other variable is kept by name only,
# so a credential in a variant (HF_TOKEN, OPENAI_API_KEY) never reaches a record.
ENV_VALUE_NAMES = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LANGUAGE",
        "TERM",
        "TZ",
        "TMPDIR",
        "SPARK_LLM_HOME",
        "PORT",
        "BIND",
        "CTX",
        "LD_LIBRARY_PATH",
        "OMP_NUM_THREADS",
        "PYTHONPATH",
        "VLLM_API_KEY",
        "IMAGE",
        "NAME",
        "MODEL",
        "HF_CACHE",
        "MODE",
        "YARN",
        "EFFORT_ALIAS",
        "SERVED_MODEL_NAME",
        "EXTRA",
        "SEQS",
        "MAMBA_SSM_DTYPE",
        "KV_DTYPE",
        "KV_CACHE_MEM",
        "MTP",
        "DRAFT_VOCAB",
        "MTP_DRAFT_QUANT",
        "BATCH_TOKENS",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
    }
)
ENV_VALUE_PREFIXES = ("LC_", "DOCKER_", "STRATA_", "TENSORFOLD_", "CUDA_", "TF_", "PARITY_")
# What a shell adds to every program's environment by itself (bash's PWD, SHLVL and `_`): not the tool's doing.
SHELL_ADDED = frozenset({"PWD", "OLDPWD", "SHLVL", "_"})
DUMMY_LIFETIME = 900.0  # seconds; a dummy also ends as soon as its case folder is gone


def keeps_value(name: str) -> bool:
    return name in ENV_VALUE_NAMES or name.startswith(ENV_VALUE_PREFIXES)


def _stamp(counter: list[int]) -> str:
    now = time.time_ns()
    counter[0] += 1
    return f"{now // 10**9}.{now // 1000 % 10**6:06d}-{os.getpid()}-{counter[0]}"


_COUNTER = [0]


def write_record(trace: Path, fields: Mapping[str, Sequence[str]], *, stdin: bytes | None = None) -> Path:
    """Write one record into the trace folder `trace`; returns its path."""
    path = trace / _stamp(_COUNTER)
    data = b"".join(
        name.encode()
        + b"\0"
        + str(len(values)).encode()
        + b"\0"
        + b"".join(v.encode("utf-8", "surrogateescape") + b"\0" for v in values)
        for name, values in fields.items()
    )
    path.write_bytes(data)
    if stdin is not None:
        Path(f"{path}.stdin").write_bytes(stdin)
    return path


def read_record(path: Path) -> dict[str, list[str]]:
    """A record's fields; `stdin` holds what came in on a pipe (the .stdin file beside it), when there was one."""
    parts = path.read_bytes().split(b"\0")
    fields: dict[str, list[str]] = {}
    i = 0
    while i < len(parts) - 1:
        name = parts[i].decode()
        count = int(parts[i + 1])
        fields[name] = [part.decode("utf-8", "replace") for part in parts[i + 2 : i + 2 + count]]
        i += 2 + count
    data = Path(f"{path}.stdin")
    if data.exists():
        fields["stdin_data"] = [data.read_bytes().decode("utf-8", "replace")]
    return fields


def record_names(trace: Path) -> list[Path]:
    """The trace's records in call order."""

    def order(path: Path) -> tuple[int, int, int, int]:
        stamp, pid, n = path.name.split("-")
        seconds, micros = stamp.split(".")
        return int(seconds), int(micros), int(pid), int(n)

    return sorted((p for p in trace.iterdir() if not p.name.endswith(".stdin")), key=order)


def env_fields(env: Mapping[str, str]) -> dict[str, list[str]]:
    names = sorted(name for name in env if name not in SHELL_ADDED)
    values = [item for name in names if keeps_value(name) for item in (name, env[name])]
    return {"env": names, "envv": values}


# ---------------------------------------------------------------- the side's own facts


def side_facts(side: Path) -> dict[str, str]:
    """The side's placeholders (written by harness.py into <side>/side.json)."""
    return dict(json.loads((side / "side.json").read_text()))


def resolve(text: str, facts: Mapping[str, str]) -> str:
    for name, value in sorted(facts.items(), key=lambda item: -len(item[1])):
        text = text.replace(name, value)
    return text


# ---------------------------------------------------------------- effects


def apply_effects(side: Path, effects: Mapping[str, object]) -> None:
    """Materialize a response's effects: {"create": [entries], "remove": [paths]}, placeholders this side's."""
    sys.path.insert(0, str(REPO_ROOT))
    from tests.parity import materialize

    facts = side_facts(side)
    where = materialize.Side(Path(facts["{SIDE}"]), Path(facts["{BASE}"]).name, Path(facts["{REPO}"]))
    remove = effects.get("remove") or []
    create = effects.get("create") or []
    assert isinstance(remove, list) and isinstance(create, list)
    materialize.remove_paths([str(path) for path in remove], where)
    materialize.write_nodes(materialize.nodes(create, where), where)


# ---------------------------------------------------------------- dummy processes


def _start_time(pid: int) -> str:
    """Field 22 of /proc/PID/stat, as the oracle's proc_start reads it."""
    stat = Path(f"/proc/{pid}/stat").read_text()
    fields = stat.rsplit(") ", 1)[-1].split()
    return fields[19]


def spawn_dummy(
    side: Path, pid_file: Path, token: str, argv: Sequence[str], cwd: Path | None = None
) -> tuple[int, str]:
    """Start a dummy process whose command line holds `argv` (so a server's marker matches), in a session of its own;
    it writes `pid_file` ("PID START") as native_launch's wrapper does. Waits up to 5 s for the PID file, as
    native_launch does, and registers the dummy in <side>/pids. RuntimeError when the dummy wrote no PID file (a
    dummy that did not start is the harness's fault)."""
    env = {"PARITY_DUMMY_PIDFILE": str(pid_file), "PARITY_DUMMY_SIDE": str(side)}
    with contextlib.suppress(FileNotFoundError):
        pid_file.unlink()
    process = subprocess.Popen(
        [sys.executable, "-I", str(HELPERS), "dummy", "--", *argv],
        cwd=cwd if cwd is not None and cwd.is_dir() else side,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    start = _start_time(process.pid)
    with open(side / "pids", "a") as registry:
        registry.write(f"{process.pid} {start} {token}\n")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with contextlib.suppress(OSError):
            if pid_file.stat().st_size > 0:
                return process.pid, start
        time.sleep(0.005)
    raise RuntimeError(f"the dummy for {argv[0] if argv else '?'} wrote no PID file {pid_file} within 5 s")


def dummies(side: Path) -> list[tuple[int, str, str]]:
    """The dummies the harness started for this side: (PID, start time, token)."""
    registry = side / "pids"
    if not registry.exists():
        return []
    found = []
    for line in registry.read_text().splitlines():
        pid, start, token = line.split(" ", 2)
        found.append((int(pid), start, token))
    return found


def _is_our_dummy(pid: int, start: str) -> bool:
    try:
        return _start_time(pid) == start and b"helpers.py\0dummy\0" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError, IndexError:
        return False


def kill_dummies(side: Path) -> list[tuple[int, str]]:
    """SIGKILL this side's dummies: only a process with the registered PID, start time and the dummy's own command
    line, so nothing else is ever signaled. Returns (PID, token) of every registered dummy."""
    found = []
    for pid, start, token in dummies(side):
        if _is_our_dummy(pid, start):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, 0)
        found.append((pid, token))
    return found


def record_launch(
    side: Path, argv: Sequence[str], *, cwd: Path, env: Mapping[str, str], pid_file: Path, log: Path
) -> tuple[int, str]:
    """A native launch: record it, truncate its log (the shell's `>"$log"`), start a dummy in its place. The PID file,
    the log and the working folder must be inside the case folder: otherwise nothing is recorded, written or started,
    and PermissionError (after a `harness:` line in the side's errors)."""
    for name, path in (("PID file", pid_file), ("log", log), ("working folder", cwd)):
        if not inside(path, side):
            harness_error(side, f"a launch's {name} {path} is outside the case folder {side}")
            raise PermissionError(f"parity: a launch's {name} {path} is outside the case folder")
    write_record(
        side / "trace",
        {
            "kind": ["launch"],
            "argv": list(argv),
            "cwd": [str(cwd)],
            **env_fields(env),
            "pid_file": [str(pid_file)],
            "log": [str(log)],
        },
    )
    with contextlib.suppress(OSError):
        log.write_bytes(b"")
    token = f"launch{sum(1 for _, _, t in dummies(side) if t.startswith('launch')) + 1}"
    return spawn_dummy(side, pid_file, token, argv, cwd)


def _dummy() -> None:
    pid_file = Path(os.environ["PARITY_DUMMY_PIDFILE"])
    side = Path(os.environ["PARITY_DUMMY_SIDE"])
    with contextlib.suppress(OSError):
        pid_file.write_text(f"{os.getpid()} {_start_time(os.getpid())}\n")
    deadline = time.monotonic() + DUMMY_LIFETIME
    while side.is_dir() and time.monotonic() < deadline:
        time.sleep(0.5)


def inside(path: Path, side: Path, *, follow: bool = True) -> bool:
    """Whether a path something is written at (or run in) is inside the case folder `side`, written there AND
    physically: no `..` part, under `side` as written, and under it again once every link on the way is followed (the
    longest part that exists is resolved, os.path.realpath), so a link made inside the case folder that points out
    cannot carry a write out. `follow` False: the path's own last part is not followed (a remove, a rename, a link
    being made: they act on the entry itself, which may be a link pointing out)."""
    full = Path.cwd() / path
    if ".." in full.parts or Path(side) not in full.parents:
        return False
    real = Path(os.path.realpath(full)) if follow else Path(os.path.realpath(full.parent)) / full.name
    return Path(os.path.realpath(side)) in real.parents


def runnable(path: Path, side: Path) -> bool:
    """Whether a program at `path` may run: inside the case folder in its folder (followed), and the program itself
    too unless it is one of the harness's own allowed tools (bin/tools/, links to the system's tools by design)."""
    full = Path.cwd() / path
    if not inside(full, side, follow=False):
        return False
    tools = Path(os.path.realpath(Path(side) / "bin" / "tools"))
    if full.is_symlink() and Path(os.path.realpath(full.parent)) != tools:
        return inside(full, side, follow=True)
    return True


def harness_error(side: Path, text: str) -> None:
    """A fault of the harness itself: a `harness:` line in the side's errors, which fails the case
    (trace.Result.check)."""
    with open(Path(side) / "errors", "a") as errors:
        errors.write(f"harness: {text}\n")


def parse_env(data: bytes) -> dict[str, str]:
    """`env -0`'s output: NAME=VALUE entries, each ended by NUL."""
    found = {}
    for entry in data.split(b"\0"):
        if entry:
            name, _, value = entry.decode("utf-8", "surrogateescape").partition("=")
            found[name] = value
    return found


def main(args: list[str]) -> int:
    command = args[0]
    if command == "dummy":
        _dummy()
        return 0
    side = Path(args[1])
    try:
        if command == "effects":
            apply_effects(side, json.loads(Path(args[2]).read_text()))
            return 0
        if command == "launch":
            pid_file, log, separator, *argv = args[2:]
            assert separator == "--"
            env = parse_env(sys.stdin.buffer.read())
            record_launch(side, argv, cwd=Path.cwd(), env=env, pid_file=Path(pid_file), log=Path(log))
            return 0
        raise ValueError(f"unknown command {command}")
    except Exception as error:  # the harness's own fault: recorded, so the case fails
        if not isinstance(error, PermissionError):  # a refusal has written its own line
            harness_error(side, f"helpers.py {command} failed: {type(error).__name__}: {error}")
        print(f"helpers.py {command}: {error}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
