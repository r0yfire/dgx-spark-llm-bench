"""The fakes every unit test is built on: strict (anything unscripted fails the test) and faithful to the ports."""

import inspect
from pathlib import Path

import pytest

from spark_llm import ports
from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed
from spark_llm.ports import CommandResult
from tests.fakes import FakeClock, FakeCommands, FakeConsole, FakeHttp, FakeProcesses, MemoryFiles

# ---------------------------------------------------------------- every fake has its port's exact signatures


@pytest.mark.parametrize(
    ("port", "fake"),
    [
        (ports.Commands, FakeCommands),
        (ports.Files, MemoryFiles),
        (ports.Processes, FakeProcesses),
        (ports.Http, FakeHttp),
        (ports.Clock, FakeClock),
        (ports.Console, FakeConsole),
    ],
)
def test_fake_has_the_exact_signatures_of_its_port(port: type, fake: type) -> None:
    # mypy proves each fake is assignable to its port (tests/fakes/__init__.py), but it does not compare the names of
    # positional parameters, which callers may pass by keyword. This compares names, kinds, defaults and types.
    methods = [name for name, value in vars(port).items() if inspect.isfunction(value) and not name.startswith("_")]

    assert methods
    for name in methods:
        assert inspect.signature(getattr(fake, name)) == inspect.signature(getattr(port, name)), name


# ---------------------------------------------------------------- fakes sharing one MemoryFiles: one machine

MARKER = "/home/spark-llm/velogb10/velogb10/gb10_inference"
HOME = Path("/home/ada/spark-llm")


def machine() -> tuple[MemoryFiles, FakeCommands, FakeProcesses]:
    files = MemoryFiles()
    files.add_dir(HOME / "logs")
    files.add_dir(HOME / "tensorfold")
    return files, FakeCommands(files=files), FakeProcesses(files=files)


def test_fake_commands_on_a_machine_need_the_folders() -> None:
    files, commands, _ = machine()
    commands.answer(["ls"], cwd=HOME / "missing")

    with pytest.raises(FileNotFoundError):
        commands.run(["make"], cwd=HOME / "missing")
    files.add_file(HOME / "notes.txt")
    with pytest.raises(NotADirectoryError):
        commands.run(["make"], cwd=HOME / "notes.txt")
    with pytest.raises(FileNotFoundError):
        commands.run(["make"], log=HOME / "no-logs" / "build.log")  # make_dirs was forgotten
    with pytest.raises(IsADirectoryError):
        commands.run(["make"], log=HOME / "logs")


def test_fake_commands_on_a_machine_query_in_a_missing_folder_fails_as_cd_does() -> None:
    # ( cd "$DIR" && ... ): the cd fails with status 1 and a message, and the program never runs (nothing scripted).
    files, commands, _ = machine()
    files.add_file(HOME / "notes.txt")

    missing = commands.query(["ls"], cwd=HOME / "missing")
    a_file = commands.query(["ls"], cwd=HOME / "notes.txt")

    assert missing == CommandResult(1, "", f"cd: {HOME / 'missing'}: No such file or directory\n")
    assert a_file == CommandResult(1, "", f"cd: {HOME / 'notes.txt'}: Not a directory\n")
    assert [call.cwd for call in commands.queries] == [HOME / "missing", HOME / "notes.txt"]


def test_fake_commands_on_a_machine_write_the_log() -> None:
    files, commands, _ = machine()
    log = HOME / "logs" / "build.log"
    commands.run_returns(["make"], 0, cwd=HOME / "tensorfold", stdout="built\n")
    commands.run_returns(["make", "check"], 2, stdout="1 failed\n", stderr="error: x\n")

    commands.run(["make"], cwd=HOME / "tensorfold", log=log)
    assert files.read_text(log) == "built\n"
    commands.run(["make", "check"], log=log, append=True, check=False)
    assert files.read_text(log) == "built\n1 failed\nerror: x\n"
    commands.run(["make", "clean"], log=log)  # unscripted: no output, but the log is still truncated
    assert files.read_text(log) == ""


def test_fake_commands_on_a_machine_send_a_failing_run_stderr_to_the_log_only() -> None:
    files, commands, _ = machine()
    log = HOME / "logs" / "pull.log"
    commands.run_returns(["docker", "pull", "img:1"], 1, stdout="pulling\n", stderr="manifest unknown\n")

    with pytest.raises(CommandFailed) as raised:
        commands.run(["docker", "pull", "img:1"], log=log)

    assert files.read_text(log) == "pulling\nmanifest unknown\n"
    assert (raised.value.stderr, raised.value.shown) == ("", True)


def test_fake_commands_standalone_check_no_folders() -> None:
    commands = FakeCommands()

    assert commands.run(["make"], cwd=Path("/nowhere"), log=Path("/nowhere/logs/x.log")) == 0


def test_fake_processes_on_a_machine_need_the_folders() -> None:
    files, _, processes = machine()

    for cwd, pid_file, log in (
        (HOME / "missing", HOME / ".velogb10.pid", HOME / "logs" / "vg.log"),
        (None, HOME / "missing" / ".velogb10.pid", HOME / "logs" / "vg.log"),
        (None, HOME / ".velogb10.pid", HOME / "no-logs" / "vg.log"),
    ):
        with pytest.raises(FileNotFoundError):
            processes.launch([MARKER], cwd=cwd, env=Environment(), pid_file=pid_file, log=log)
    assert processes.pid_files() == []
    assert not files.exists(HOME / "logs" / "vg.log")  # nothing happened before the check failed


def test_fake_processes_on_a_machine_keep_the_pid_file_and_log_there() -> None:
    files, _, processes = machine()
    pid_file, log = HOME / ".velogb10.pid", HOME / "logs" / "vg.log"
    files.write_text(log, "the last run's output\n")

    processes.launch([MARKER], cwd=HOME, env=Environment(), pid_file=pid_file, log=log)

    pid = processes.pid_of(pid_file, MARKER)
    assert pid is not None
    assert files.read_text(log) == ""  # truncated, as >"$log" does
    assert files.read_text(pid_file).split()[0] == str(pid)  # "PID START"
    processes.stop(pid_file, "veloGB10", MARKER)
    assert not files.exists(pid_file)


def test_fake_processes_on_a_machine_seed_their_pid_files_there() -> None:
    files, _, processes = machine()
    processes.running(HOME / ".strata.pid", ["/x/spark-llm-serve"])
    processes.stale(HOME / ".tensorfold.pid", pid=555)

    assert files.is_file(HOME / ".strata.pid")
    assert files.read_text(HOME / ".tensorfold.pid").split()[0] == "555"
    assert processes.pid_files() == [HOME / ".strata.pid", HOME / ".tensorfold.pid"]

    files.remove(HOME / ".strata.pid")  # gone from the machine, so gone for pid_of too

    assert processes.pid_of(HOME / ".strata.pid", "spark-llm-") is None
    assert processes.pid_files() == [HOME / ".tensorfold.pid"]
