"""Dry run: the recording adapters (DryRunCommands, DryRunFiles) and the dry-run branches of LinuxProcesses, which
mirror native_stop's `DRY` checks."""

from dataclasses import dataclass
from pathlib import Path

import pytest

from spark_llm.adapters import DryRunCommands, DryRunFiles, LinuxProcesses, SubprocessCommands
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from spark_llm.ports import CommandResult, Quiet
from tests.fakes import ConsoleLine, FakeClock, FakeCommands, FakeConsole, MemoryFiles, QueryCall

# ---------------------------------------------------------------- DryRunCommands


def test_dry_run_prints_plus_line() -> None:
    inner, console = FakeCommands(), FakeConsole()
    commands = DryRunCommands(inner, console)
    inner.run_returns(["docker", "pull", "img:1"], 1)
    serve = ["env", "-C", "/srv/vf", "NAME=llm x", "DOCKER_EXTRA=--label spark-llm=1", "scripts/serve.sh"]

    assert commands.run(["docker", "rm", "-f", "llm-qwen"], quiet=Quiet.STDOUT) == 0
    assert commands.run(["docker", "pull", "img:1"]) == 0  # nothing runs, so nothing fails
    assert commands.run(serve, cwd=Path("/srv"), env=Environment(), input="x") == 0  # cwd is not shown

    # Bash `run`: printf '+ %s\n' "$*", the arguments joined with single spaces and never quoted.
    assert console.lines == [
        ConsoleLine("info", "+ docker rm -f llm-qwen"),
        ConsoleLine("info", "+ docker pull img:1"),
        ConsoleLine("info", "+ env -C /srv/vf NAME=llm x DOCKER_EXTRA=--label spark-llm=1 scripts/serve.sh"),
    ]
    assert inner.runs == []


def test_dry_run_of_a_logged_command_shows_its_log() -> None:
    inner, console = FakeCommands(), FakeConsole()
    commands = DryRunCommands(inner, console)
    build = ["docker", "build", "-t", "qwen38-flash-dgx:v0.33-01731a10", "/x/blazux"]
    log = Path("/x/logs/vllm-flash-build.log")

    assert commands.run(build, log=log) == 0
    assert commands.run(["make", "check"], cwd=Path("/x/tf"), log=Path("/x/logs/tf.log"), append=True) == 0

    # The oracle prints these by hand: printf '+ %s\n' "${build[*]} > $log" (spark-llm.sh 1116, likewise 1128).
    assert console.lines == [
        ConsoleLine("info", f"+ {' '.join(build)} > /x/logs/vllm-flash-build.log"),
        ConsoleLine("info", "+ make check >> /x/logs/tf.log"),
    ]
    assert inner.runs == []


def test_dry_run_refuses_what_a_real_run_refuses() -> None:
    console = FakeConsole()
    commands = DryRunCommands(FakeCommands(), console)

    with pytest.raises(ValueError, match="quiet"):
        commands.run(["make"], log=Path("/logs/make.log"), quiet=Quiet.ALL)
    with pytest.raises(ValueError, match="append"):
        commands.run(["make"], append=True)
    assert console.lines == []


def test_dry_run_queries_and_which_still_run() -> None:
    inner, console = FakeCommands(which={"docker": "/usr/bin/docker"}), FakeConsole()
    inner.answer(["docker", "ps", "-q"], "abc\n", cwd=Path("/srv"), input="in")
    commands = DryRunCommands(inner, console)
    env = Environment.inherit({"PATH": "/usr/bin"})

    result = commands.query(["docker", "ps", "-q"], cwd=Path("/srv"), env=env, input="in", timeout=5.0)

    assert result == CommandResult(0, "abc\n", "")
    assert inner.queries == [QueryCall(["docker", "ps", "-q"], Path("/srv"), env, "in", 5.0)]
    assert commands.which("docker") == "/usr/bin/docker"
    assert commands.which("uv") is None
    assert console.lines == []


def test_dry_run_queries_pass_an_input_file_on() -> None:
    # A query reads under dry run too (st_verify's sha256sum < "$f" runs only in a real run, but nothing is dropped).
    inner, console = FakeCommands(), FakeConsole()
    shard = Path("/m/a.gguf")
    inner.answer(["sha256sum"], "ab  -\n", input_file=shard)
    commands = DryRunCommands(inner, console)

    result = commands.query(["sha256sum"], input_file=shard)

    assert result == CommandResult(0, "ab  -\n", "")
    assert inner.queries == [QueryCall(["sha256sum"], None, None, None, None, input_file=shard)]
    assert console.lines == []


def test_dry_run_describes_a_step() -> None:
    inner, console = FakeCommands(), FakeConsole()

    DryRunCommands(inner, console).describe("check sha256 of /x/tf.tar.gz is ab12")

    assert console.lines == [ConsoleLine("info", "+ check sha256 of /x/tf.tar.gz is ab12")]
    assert inner.calls == []  # the inner describe is never needed


def test_describe_silent_when_not_dry(capfd: pytest.CaptureFixture[str]) -> None:
    SubprocessCommands(Environment()).describe("check sha256 of /x/tf.tar.gz is ab12")

    assert capfd.readouterr() == ("", "")


# ---------------------------------------------------------------- DryRunFiles

ROOT = Path("/home/ada/spark-llm")


def test_dry_run_files_read_through() -> None:
    inner = MemoryFiles()
    inner.add_file(ROOT / "models" / "a" / "config.json", "{}\r\n", mode=0o755)
    inner.add_symlink(ROOT / "current", ROOT / "models" / "a")
    files = DryRunFiles(inner)

    assert files.exists(ROOT / "current") and files.is_dir(ROOT / "current")
    assert files.is_file(ROOT / "current" / "config.json")
    assert files.is_executable(ROOT / "models" / "a" / "config.json")
    assert files.is_symlink(ROOT / "current")
    assert files.size(ROOT / "current" / "config.json") == 4
    assert files.mtime(ROOT / "current" / "config.json") == inner.mtime(ROOT / "current" / "config.json")
    assert files.mtime_ns(ROOT / "current" / "config.json") == inner.mtime_ns(ROOT / "current" / "config.json")
    assert files.read_text(ROOT / "current" / "config.json") == "{}\r\n"
    assert files.read_bytes(ROOT / "current" / "config.json") == b"{}\r\n"
    assert files.resolve(ROOT / "current" / "config.json") == ROOT / "models" / "a" / "config.json"
    assert files.readlink(ROOT / "current") == ROOT / "models" / "a"
    assert files.glob(ROOT, "*/config.json") == [ROOT / "current" / "config.json"]
    assert files.iterdir(ROOT) == [ROOT / "current", ROOT / "models"]
    with pytest.raises(FileNotFoundError):
        files.read_text(ROOT / "missing")


def test_dry_run_files_drop_writes() -> None:
    inner = MemoryFiles()
    inner.add_file(ROOT / "a.txt", "kept", mode=0o644)
    inner.add_dir(ROOT / "models")
    files = DryRunFiles(inner)

    files.write_text(ROOT / "a.txt", "changed", mode=0o600)
    files.write_text(ROOT / "no-such-folder" / "b.txt", "x")  # dropped, so no error either
    files.mkdir(ROOT / "new" / "folder")
    files.remove(ROOT / "a.txt")
    files.remove_tree(ROOT / "models")
    files.rename(ROOT / "a.txt", ROOT / "c.txt")
    files.symlink(ROOT / "models", ROOT / "link")
    files.chmod(ROOT / "a.txt", 0o700)

    assert inner.iterdir(ROOT) == [ROOT / "a.txt", ROOT / "models"]
    assert (inner.read_text(ROOT / "a.txt"), inner.mode(ROOT / "a.txt")) == ("kept", 0o644)
    assert inner.is_dir(ROOT / "models")


# ---------------------------------------------------------------- LinuxProcesses: native_stop's DRY branches

PID_FILE = ROOT / ".tensorfold.pid"
MARKER = "/home/ada/spark-llm/tensorfold/"
SERVER = [f"{MARKER}tensorfold-1.3.6-linux-aarch64/bin/tensorfold-native", "serve", "/m", "--port", "8000"]


def proc_stat(pid: int, start: int, comm: str = "tensorfold-nati") -> str:
    """A /proc/PID/stat line: field 22 is the start time."""
    return f"{pid} ({comm}) S 1 {pid} {pid} 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 1 0 {start} 123456 789 18446744\n"


def seed_process(files: MemoryFiles, pid: int, start: int, argv: list[str], *, comm: str = "tensorfold-nati") -> None:
    """A running process as /proc shows it: its stat line and its NUL-ended arguments."""
    files.add_file(Path(f"/proc/{pid}/stat"), proc_stat(pid, start, comm))
    files.add_file(Path(f"/proc/{pid}/cmdline"), "".join(f"{arg}\0" for arg in argv))


@dataclass
class Machine:
    files: MemoryFiles
    commands: FakeCommands
    clock: FakeClock
    console: FakeConsole
    processes: LinuxProcesses


def machine(*, dry_run: bool) -> Machine:
    clock = FakeClock()
    files = MemoryFiles(clock=clock)
    files.add_dir(ROOT / "logs")
    commands, console = FakeCommands(files=files), FakeConsole()
    return Machine(files, commands, clock, console, LinuxProcesses(commands, files, clock, console, dry_run=dry_run))


def running_server(m: Machine) -> None:
    seed_process(m.files, 4242, 777, SERVER)
    m.files.write_text(PID_FILE, "4242 777\n")


def stale_server(m: Machine) -> None:
    """The PID file of a server that is gone, two processes of its session still running."""
    m.files.write_text(PID_FILE, "4242 777\n")
    m.commands.answer(["pgrep", "-s", "4242"], "4300\n4301\n")


SURVIVORS = (
    "TensorFold: its server is gone, but processes of its session 4242 are still running (4300 4301). "
    "Check: ps -o pid,args -s 4242"
)


def test_stop_under_dry_run_says_what_it_would_stop() -> None:
    m = machine(dry_run=True)
    running_server(m)

    m.processes.stop(PID_FILE, "TensorFold", MARKER)

    assert m.console.lines == [
        ConsoleLine("say", "(dry run: would stop TensorFold, pid 4242, and every process in its session)")
    ]
    assert m.commands.calls == []  # no pkill, no pgrep
    assert m.files.read_text(PID_FILE) == "4242 777\n"
    assert m.clock.sleeps == []


def test_stop_when_not_dry_ends_the_session() -> None:
    m = machine(dry_run=False)
    running_server(m)
    m.commands.answer(["pkill", "-TERM", "-s", "4242"])
    m.commands.answer(["pgrep", "-s", "4242"], "4242\n")
    m.commands.answer(["pgrep", "-s", "4242"], returncode=1)

    m.processes.stop(PID_FILE, "TensorFold", MARKER)

    assert m.console.lines == [ConsoleLine("say", "Stopping TensorFold")]
    assert [call.argv for call in m.commands.queries] == [
        ["pkill", "-TERM", "-s", "4242"],
        ["pgrep", "-s", "4242"],
        ["pgrep", "-s", "4242"],
    ]
    assert m.clock.sleeps == [1]
    assert not m.files.exists(PID_FILE)


def test_stale_pid_file_under_dry_run_is_kept() -> None:
    m = machine(dry_run=True)
    stale_server(m)

    m.processes.stop(PID_FILE, "TensorFold", MARKER)

    assert m.console.lines == [
        ConsoleLine("say", SURVIVORS),
        ConsoleLine("say", f"TensorFold: not running (dry run: would remove the stale PID file {PID_FILE})"),
    ]
    assert m.files.read_text(PID_FILE) == "4242 777\n"
    assert m.commands.unused() == []  # pgrep only reads: it runs under dry run too


def test_stale_pid_file_when_not_dry_is_removed() -> None:
    m = machine(dry_run=False)
    stale_server(m)

    m.processes.stop(PID_FILE, "TensorFold", MARKER)

    assert m.console.lines == [
        ConsoleLine("say", SURVIVORS),
        ConsoleLine("say", f"TensorFold: not running (removing the stale PID file {PID_FILE})"),
    ]
    assert not m.files.exists(PID_FILE)
    assert [call.argv for call in m.commands.queries] == [["pgrep", "-s", "4242"]]  # never a signal


def test_launch_under_dry_run_is_refused() -> None:
    m = machine(dry_run=True)
    m.files.write_text(PID_FILE, "4242 777\n")

    with pytest.raises(SparkLlmError, match=r"internal: .* under --dry-run"):
        m.processes.launch(SERVER, cwd=None, env=Environment(), pid_file=PID_FILE, log=ROOT / "logs" / "tf.log")

    assert m.files.read_text(PID_FILE) == "4242 777\n"
    assert not m.files.exists(ROOT / "logs" / "tf.log")


def test_dry_run_of_a_run_without_its_stderr_prints_plus_line() -> None:
    # `run git -C <dir> fetch -q origin <ref> 2>/dev/null || true` (spark-llm.sh 322): run prints its line on stdout,
    # which the redirection leaves alone.
    inner, console = FakeCommands(), FakeConsole()

    status = DryRunCommands(inner, console).run(
        ["git", "-C", "/x/ps", "fetch", "-q", "origin", "a1"], quiet=Quiet.STDERR
    )

    assert status == 0
    assert console.lines == [ConsoleLine("info", "+ git -C /x/ps fetch -q origin a1")]
    assert inner.runs == []


def test_dry_run_query_keeps_stderr_to_stdout() -> None:
    inner, console = FakeCommands(), FakeConsole()
    inner.answer(["docker", "logs", "--tail", "60", "llm-qwen"], "out\n", stderr="err\n")

    result = DryRunCommands(inner, console).query(["docker", "logs", "--tail", "60", "llm-qwen"], stderr_to_stdout=True)

    assert result == CommandResult(0, "out\nerr\n", "")
    assert inner.queries[0].stderr_to_stdout is True


def test_dry_run_query_passes_every_option_on() -> None:
    # Every Commands takes the port's whole query signature now (the parity harness's GuardedCommands included, Task
    # 13), so the wrapper hands each option to the query it wraps as given.
    inner, console = FakeCommands(), FakeConsole()
    stdin = Path("/home/ada/spark-llm/models/shard.gguf")
    inner.answer(["sha256sum"], "abc  -\n", input_file=stdin)
    inner.answer(["df", "-BG"], "Avail\n")

    DryRunCommands(inner, console).query(["sha256sum"], input_file=stdin, show_stderr=True, timeout=5.0)
    DryRunCommands(inner, console).query(["df", "-BG"], show_stdout=True, stderr_to_stdout=True)

    first, second = inner.queries
    assert (first.input_file, first.show_stderr, first.timeout, first.show_stdout) == (stdin, True, 5.0, False)
    assert (second.show_stdout, second.stderr_to_stdout, second.show_stderr) == (True, True, False)


def test_dry_run_prints_a_run_with_a_stdin_file_as_bash_run_does() -> None:
    # The line is the argv (and its log); the stdin file is not shown, as no `run` of the oracle has one
    inner, console = FakeCommands(), FakeConsole()
    commands = DryRunCommands(inner, console)
    null = Path("/dev/null")

    assert commands.run(["env", "-C", "/r", "./run.sh", "cfg"], log=Path("/l/run.log"), input_file=null) == 0
    assert console.lines == [ConsoleLine("info", "+ env -C /r ./run.sh cfg > /l/run.log")]
    assert inner.calls == []
    with pytest.raises(ValueError, match="not both"):
        commands.run(["cat"], input="x", input_file=null)
