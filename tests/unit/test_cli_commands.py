"""The command line's commands (install, start, stop, status, cleanup), its global options, and its one error
format: `error: <message>` and exit 1 for what the oracle dies on, exit 2 for a usage error, and a failed program's
own status (and only its own message) for a program whose failure ends the run, as `set -e` ends the oracle."""

import argparse
from collections.abc import Iterator
from pathlib import Path

import pytest

from spark_llm import app, cli
from spark_llm.core.lock import HELD_VARIABLE
from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.settings import Settings
from tests.fakes import FakeClock, FakeCommands, FakeConsole, FakeHttp, FakeProcesses, MemoryFiles

HOME = Path("/home/ada/spark-llm")
ENV = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(HOME), "PATH": "/usr/bin"}


class Fakes:
    """One machine's fakes, and the ports factory cli.main takes."""

    def __init__(self) -> None:
        self.clock = FakeClock()
        self.files = MemoryFiles(clock=self.clock)
        self.console = FakeConsole(yes=True)
        self.commands = FakeCommands(files=self.files, console=self.console)
        self.processes = FakeProcesses(files=self.files, console=self.console)
        self.http = FakeHttp()
        self.settings: list[Settings] = []

    def ports(self, settings: Settings) -> cli.Ports:
        self.settings.append(settings)
        return cli.Ports(self.commands, self.files, self.http, self.clock, self.console, self.processes)


@pytest.fixture
def fakes() -> Iterator[Fakes]:
    yield Fakes()


# ---------------------------------------------------------------- parsing


@pytest.mark.parametrize("argv", [["--help"], ["--version"], ["start", "--help"], ["cleanup", "--help"]])
def test_help_and_version_need_no_state_folder(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    def factory(_: Settings) -> cli.Ports:
        raise AssertionError("no adapters for --help or --version")

    assert cli.main(argv, env={}, ports=factory) == 0  # neither HOME nor SPARK_LLM_HOME
    assert capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["start"], "the following arguments are required: MODEL"),
        (["--bogus", "stop"], "unrecognized arguments: --bogus"),
        (["stop", "--dry-run"], "unrecognized arguments: --dry-run"),  # global options go before the command
        (["start", "cybertiel", "--engine"], "argument --engine: expected one argument"),
        (
            ["nope"],
            "argument COMMAND: invalid choice: 'nope' (choose from 'list', 'install', 'start', 'stop', "
            "'status', 'cleanup')",
        ),
    ],
)
def test_argparse_errors_are_usage_errors_in_the_one_format(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(argv, env=ENV) == 2
    assert capsys.readouterr() == ("", f"error: {message}\n")


def test_global_options_before_the_command(fakes: Fakes) -> None:
    args = cli.build_parser().parse_args(["--dry-run", "--yes", "--no-wait", "start", "tiel", "--engine", "llamacpp"])

    assert (args.dry_run, args.yes, args.no_wait, args.command, args.model, args.engine) == (
        True, True, True, "start", "tiel", "llamacpp",
    )  # fmt: skip
    assert cli.build_parser().parse_args(["-y", "cleanup", "weights"]).level == "weights"
    assert cli.build_parser().parse_args(["cleanup"]).level is None
    assert cli.build_parser().parse_args(["install", "qwen"]).engine is None


# ---------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("error", "status", "stderr"),
    [
        (CommandFailed(["docker", "pull", "x"], 7, "", shown=True), 7, ""),  # its stderr already streamed
        (CommandFailed(["docker", "image", "inspect", "x"], 3, "Error: no such image\n"), 3, "Error: no such image\n"),
        (CommandFailed(["df"], 1, "df: gone\n", shown=True), 1, ""),
        (SparkLlmError("unknown model 'x' (see --list)"), 1, "error: unknown model 'x' (see --list)\n"),
    ],
)
def test_failed_command_exits_with_its_status(
    error: SparkLlmError, status: int, stderr: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # set -e ends the oracle with the failed program's own status and nothing more: no `error:` line. A failure the
    # program's stderr has already reported prints nothing; one whose stderr was captured prints it once.
    def fail(_args: argparse.Namespace) -> int:
        raise error

    monkeypatch.setattr(cli, "_dispatch", fail)

    assert cli.main(["stop"], env=ENV) == status
    assert capsys.readouterr() == ("", stderr)


def test_a_failing_program_ends_the_run_with_its_status(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    # `run docker pull "$LLAMA_IMAGE"` (spark-llm.sh 294) failing ends install_model with docker's status
    fakes.commands = FakeCommands(
        files=fakes.files, console=fakes.console, which={"docker": "/usr/bin/docker", "python3": "/usr/bin/python3"}
    )
    fakes.files.add_file(Path("/usr/bin/python3"), mode=0o755)
    fakes.files.add_file(HOME / "venv" / "bin" / "hf", mode=0o755)
    fakes.commands.answer(["docker", "info"])
    fakes.commands.answer(["df", "-BG", "--output=avail", str(HOME)], "Avail\n 900G\n")
    fakes.commands.run_returns(["docker", "pull", "ghcr.io/ggml-org/llama.cpp:server-cuda13"], 18)

    status = cli.main(["install", "cybertiel", "--engine", "llamacpp"], env=ENV | {"HF_TOKEN": "x"},
                      ports=fakes.ports)  # fmt: skip

    assert status == 18
    assert capsys.readouterr().err == ""
    assert [line.text for line in fakes.console.lines if line.kind != "say"] == []


# ---------------------------------------------------------------- the lock


@pytest.mark.parametrize("argv", [["stop"], ["status"]])
def test_stop_ignores_lock(argv: list[str], fakes: Fakes) -> None:
    # A wedged server can always be stopped and looked at, even while a benchmark holds the lock: stop and status
    # never take it (a wait would fail the test: the holder never lets go).
    fakes.files.add_dir(HOME / "models")
    fakes.files.hold_lock(HOME / ".bench.lock", released_on_wait=False)
    fakes.commands.answer(["free", "-g"], "Mem: 1\n")

    assert cli.main(argv, env=ENV, ports=fakes.ports) == 0
    assert fakes.files.lock_waits == []
    assert fakes.files.locked_by(HOME / ".bench.lock") == "other"


def test_the_run_commands_give_children_the_held_lock_once_it_is_held() -> None:
    inner = FakeCommands()
    inner.answer(["hf", "download"], repeat=True)
    base = Environment({"PATH": "/usr/bin"})
    commands = app.LockedRunCommands(inner, base)

    class Lock:
        def __init__(self) -> None:
            self.held: dict[str, str] = {}

        def held_env(self) -> dict[str, str]:
            return dict(self.held)

    lock = Lock()
    commands.hold(lock)  # type: ignore[arg-type]
    commands.query(["hf", "download"])
    lock.held = {HELD_VARIABLE: "4242"}
    commands.query(["hf", "download"])
    commands.run(["docker", "pull", "x"])
    commands.run(["serve.sh"], env=Environment({"PATH": "/bin"}))  # an explicit environment stays as given

    envs = [call.env for call in inner.calls]  # type: ignore[union-attr]
    assert envs == [None, base.with_(**{HELD_VARIABLE: "4242"}), base.with_(**{HELD_VARIABLE: "4242"}),
                    Environment({"PATH": "/bin"})]  # fmt: skip


def test_the_run_commands_pass_a_runs_stdin_file_on() -> None:
    inner = FakeCommands()
    commands = app.LockedRunCommands(inner, Environment({"PATH": "/usr/bin"}))

    commands.run(["./run.sh", "cfg"], input_file=Path("/dev/null"), check=False)

    assert [(call.argv, call.input_file) for call in inner.runs] == [(["./run.sh", "cfg"], Path("/dev/null"))]


def test_every_commands_wrapper_takes_the_ports_whole_signature() -> None:
    # A wrapper that drops an option (the parity harness's GuardedCommands did, Task 10 and 11) would answer a query
    # differently from the adapter it wraps: each takes and passes on every option of the port.
    import inspect

    from spark_llm.adapters import DryRunCommands, SubprocessCommands
    from spark_llm.ports import Commands
    from tests.parity.package_runner import GuardedCommands

    for wrapper in (SubprocessCommands, DryRunCommands, app.LockedRunCommands, GuardedCommands):
        for method in ("query", "run", "describe", "which"):
            assert inspect.signature(getattr(wrapper, method)) == inspect.signature(getattr(Commands, method)), (
                wrapper,
                method,
            )


# ---------------------------------------------------------------- an unwired engine's PID file (checkpoint 2, F2)


@pytest.mark.parametrize(
    "argv", [["stop"], ["--dry-run", "stop"], ["--dry-run", "start", "cybertiel", "--engine", "llamacpp"]]
)
def test_a_stop_refuses_while_an_unwired_engine_may_run(
    argv: list[str], fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes.files.add_file(HOME / ".strata.pid", "4242 777\n")
    fakes.commands = FakeCommands(files=fakes.files, console=fakes.console, which={"docker": "/usr/bin/docker"})
    fakes.commands.answer(["docker", "info"])
    fakes.files.add_dir(HOME / "models" / "cybertiel-q4")
    fakes.files.add_file(HOME / "models" / "cybertiel-q4" / "a-UD-Q4_K_XL.gguf", "GGUF")
    fakes.commands.answer(["docker", "image", "inspect", "ghcr.io/ggml-org/llama.cpp:server-cuda13"])

    assert cli.main(argv, env=ENV, ports=fakes.ports) == 1
    assert capsys.readouterr().err == (
        f"error: engine 'strata' may be running (its PID file {HOME}/.strata.pid is there) and is not wired "
        "into this version yet: stop it with spark-llm.sh --stop\n"
    )
    assert fakes.files.exists(HOME / ".strata.pid") and fakes.commands.runs == []


def test_status_names_an_unwired_engines_pid_file(fakes: Fakes) -> None:
    # Checkpoint 3, F3: a Strata server spark-llm.sh started may be serving; status says its PID file is there,
    # in registry order, among the engines' lines (differences.toml, unwired-engine-status).
    fakes.files.add_file(HOME / ".strata.pid", "4242 777\n")
    fakes.commands.answer(["free", "-g"], "  total used\nMem: 119 12\n")

    assert cli.main(["status"], env=ENV, ports=fakes.ports) == 0
    assert fakes.console.texts("say")[:6] == [
        "Containers",
        "PolyStrata: not running",
        f"strata: PID file {HOME}/.strata.pid present (not wired in this version: see spark-llm.sh --status)",
        "TensorFold: not running",
        "veloGB10: not running",
        "veloGB10's key proxy: not running",
    ]


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_a_folder_at_a_pid_file_is_stale_and_its_removal_ends_the_stop(
    dry_run: bool, fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    # Checkpoint 3, F5: `[ -s ]` is true for a folder, so native_stop takes it for a stale PID file; the oracle's
    # `rm -f` then fails and set -e ends the run (listed: differences.toml, file-error-message). A dry run removes
    # nothing and goes on.
    fakes.files.add_dir(HOME / ".velogb10.pid")
    fakes.processes = FakeProcesses(files=fakes.files, console=fakes.console, dry_run=dry_run)

    status = cli.main([*(["--dry-run"] if dry_run else []), "stop"], env=ENV, ports=fakes.ports)

    removing = "dry run: would remove" if dry_run else "removing"
    assert f"veloGB10: not running ({removing} the stale PID file {HOME}/.velogb10.pid)" in fakes.console.texts("say")
    assert (status, capsys.readouterr().err) == (
        (0, "") if dry_run else (1, f"error: Is a directory: {HOME}/.velogb10.pid\n")
    )
    assert fakes.files.is_dir(HOME / ".velogb10.pid")


# ---------------------------------------------------------------- a file-system error (checkpoint 2, F4)


def test_a_file_error_ends_the_run_with_one_line(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    # make_dirs with a file where logs/ should be: the oracle's `mkdir -p` prints its own line and set -e ends the
    # run, status 1; the package prints `error: <reason>: <path>`, status 1, never a traceback (listed:
    # differences.toml, file-error-message). Both made models/ first.
    fakes.files.add_file(HOME / "logs", "not a folder\n")
    fakes.commands.answer(["df", "-BG", "--output=avail", str(HOME)], "Avail\n 900G\n")

    assert cli.main(["install", "flashnext-abl", "--engine", "velogb10"], env=ENV, ports=fakes.ports) == 1
    assert capsys.readouterr().err == f"error: File exists: {HOME}/logs\n"
    assert fakes.files.is_dir(HOME / "models") and fakes.files.read_text(HOME / "logs") == "not a folder\n"


@pytest.mark.parametrize(
    ("error", "line"),
    [
        (PermissionError(13, "Permission denied", "/x/.api_key"), "error: Permission denied: /x/.api_key"),
        (OSError(28, "No space left on device"), "error: No space left on device"),
        (OSError(18, "Invalid cross-device link", "/a", None, "/b"), "error: Invalid cross-device link: /a -> /b"),
        (OSError("something odd"), "error: something odd"),
    ],
)
def test_an_os_error_prints_its_reason_and_path(
    error: OSError, line: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(_args: argparse.Namespace) -> int:
        raise error

    monkeypatch.setattr(cli, "_dispatch", fail)

    assert cli.main(["stop"], env=ENV) == 1
    assert capsys.readouterr() == ("", f"{line}\n")
