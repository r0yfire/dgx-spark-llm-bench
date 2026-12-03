"""SubprocessCommands: programs run as the Bash script runs them."""

import signal
import threading
import time
import uuid
from pathlib import Path

import pytest

from spark_llm.adapters import SubprocessCommands
from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed
from spark_llm.ports import CommandResult, Quiet
from tests.integration.test_adapters import PATH_ONLY, PYTHON, wait_for


def test_query_captures_output_and_status_as_the_shell_does() -> None:
    commands = SubprocessCommands(PATH_ONLY)
    script = "import sys; sys.stdout.buffer.write(b'a\\r\\nb\\xff\\n'); sys.stderr.write('err\\n'); sys.exit(3)"

    assert commands.query([PYTHON, "-c", script]) == CommandResult(3, "a\r\nb�\n", "err\n")
    assert commands.query(["cat"], input="line 1\nline 2") == CommandResult(0, "line 1\nline 2", "")
    assert commands.query(["sh", "-c", "kill -TERM $$"]).returncode == 128 + signal.SIGTERM


def test_query_environment_is_explicit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SPARK_LLM_TEST_FROM_PROCESS", "1")  # never reaches a program
    commands = SubprocessCommands(PATH_ONLY.with_(SPARK_LLM_TEST_BASE="base"))

    def names(env: Environment | None) -> list[str]:
        result = commands.query(["env"], env=env)
        return sorted(line.split("=", 1)[0] for line in result.stdout.splitlines())

    assert names(None) == ["PATH", "SPARK_LLM_TEST_BASE"]  # the environment it was built with
    assert names(PATH_ONLY.with_(ONLY="1")) == ["ONLY", "PATH"]  # a given one is the whole environment
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tool = bin_dir / "spark-llm-test-tool"
    tool.write_text("#!/bin/sh\necho from-the-given-path\n")
    tool.chmod(0o755)
    assert commands.query([tool.name], env=Environment({"PATH": str(bin_dir)})).stdout == "from-the-given-path\n"
    assert commands.query([tool.name]).returncode == 127  # not on the base PATH


def test_query_reports_what_the_shell_reports(tmp_path: Path) -> None:
    commands = SubprocessCommands(PATH_ONLY)
    not_executable = tmp_path / "script.sh"
    not_executable.write_text("#!/bin/sh\necho hi\n")
    missing = f"spark-llm-no-such-program-{uuid.uuid4().hex}"

    assert commands.query([missing]).returncode == 127
    assert missing in commands.query([missing]).stderr
    assert commands.query([str(tmp_path / "missing")]).returncode == 127
    assert commands.query([str(not_executable)]).returncode == 126
    assert commands.query([str(tmp_path)]).returncode == 126  # a folder
    started = time.monotonic()
    assert commands.query([PYTHON, "-c", "import time; time.sleep(30)"], timeout=0.3).returncode == 124
    assert time.monotonic() - started < 10


def test_query_in_a_missing_folder_fails_as_cd_does(tmp_path: Path) -> None:
    commands = SubprocessCommands(PATH_ONLY)
    (tmp_path / "notes.txt").write_text("")

    missing = commands.query(["pwd"], cwd=tmp_path / "missing")
    a_file = commands.query(["pwd"], cwd=tmp_path / "notes.txt")

    assert missing == CommandResult(1, "", f"cd: {tmp_path / 'missing'}: No such file or directory\n")
    assert a_file == CommandResult(1, "", f"cd: {tmp_path / 'notes.txt'}: Not a directory\n")
    here = commands.query([PYTHON, "-c", "import os; print(os.getcwd())"], cwd=tmp_path)
    assert here.stdout == f"{tmp_path.resolve()}\n"


def test_run_streams_to_log_and_appends(tmp_path: Path) -> None:
    commands = SubprocessCommands(PATH_ONLY)
    log, release = tmp_path / "build.log", tmp_path / "release"
    log.write_text("the last build\n")
    script = (
        "import os, sys, time\n"
        "print('first', flush=True)\n"
        "print('warn', file=sys.stderr, flush=True)\n"
        "while not os.path.exists(sys.argv[1]): time.sleep(0.05)\n"
        "print('last')\n"
    )
    statuses: list[int] = []
    worker = threading.Thread(
        target=lambda: statuses.append(commands.run([PYTHON, "-c", script, str(release)], log=log))
    )

    worker.start()
    try:
        assert wait_for(lambda: log.read_text() == "first\nwarn\n")  # there while the program still runs
    finally:
        release.write_text("")
        worker.join(30)
    assert (statuses, log.read_text()) == ([0], "first\nwarn\nlast\n")

    commands.run(["sh", "-c", "echo again; echo oops >&2; exit 4"], log=log, append=True, check=False)
    assert log.read_text() == "first\nwarn\nlast\nagain\noops\n"
    commands.run(["echo", "fresh"], log=log)
    assert log.read_text() == "fresh\n"


def test_run_status_and_check() -> None:
    commands = SubprocessCommands(PATH_ONLY)

    with pytest.raises(CommandFailed) as raised:
        commands.run(["sh", "-c", "exit 3"])
    assert (raised.value.argv, raised.value.returncode) == (["sh", "-c", "exit 3"], 3)
    assert commands.run(["sh", "-c", "exit 3"], check=False) == 3
    assert commands.run(["sh", "-c", "kill -TERM $$"], check=False) == 128 + signal.SIGTERM
    missing = f"spark-llm-no-such-program-{uuid.uuid4().hex}"
    assert commands.run([missing], check=False, quiet=Quiet.ALL) == 127
    with pytest.raises(CommandFailed):
        commands.run([missing], quiet=Quiet.ALL)


def test_run_output_reaches_the_terminal_less_what_quiet_drops(capfd: pytest.CaptureFixture[str]) -> None:
    commands = SubprocessCommands(PATH_ONLY)
    both = ["sh", "-c", "echo out; echo err >&2"]

    commands.run(both)
    assert capfd.readouterr() == ("out\n", "err\n")
    commands.run(both, quiet=Quiet.STDOUT)
    assert capfd.readouterr() == ("", "err\n")
    commands.run(both, quiet=Quiet.ALL)
    assert capfd.readouterr() == ("", "")


def test_run_input_env_and_cwd(tmp_path: Path) -> None:
    commands = SubprocessCommands(PATH_ONLY.with_(SPARK_LLM_TEST_BASE="base"))

    commands.run(["sh", "-c", "cat > got.txt; env | sort > env.txt"], cwd=tmp_path, input="typed\n")
    commands.run(["sh", "-c", "env | sort > env2.txt"], cwd=tmp_path, env=PATH_ONLY)

    assert (tmp_path / "got.txt").read_text() == "typed\n"
    names = [line.split("=", 1)[0] for line in (tmp_path / "env.txt").read_text().splitlines()]
    assert {"PATH", "SPARK_LLM_TEST_BASE"} <= set(names) <= {"PATH", "SPARK_LLM_TEST_BASE", "PWD", "SHLVL", "_"}
    assert "SPARK_LLM_TEST_BASE" not in (tmp_path / "env2.txt").read_text()


def test_run_refuses_a_missing_folder_before_starting(tmp_path: Path) -> None:
    commands = SubprocessCommands(PATH_ONLY)
    touch = ["touch", str(tmp_path / "ran")]
    (tmp_path / "notes.txt").write_text("")

    with pytest.raises(FileNotFoundError):
        commands.run(touch, cwd=tmp_path / "missing", log=tmp_path / "x.log")
    with pytest.raises(NotADirectoryError):
        commands.run(touch, cwd=tmp_path / "notes.txt")
    with pytest.raises(FileNotFoundError):
        commands.run(touch, log=tmp_path / "no-logs" / "x.log")
    with pytest.raises(ValueError, match="quiet"):
        commands.run(touch, log=tmp_path / "x.log", quiet=Quiet.STDOUT)
    with pytest.raises(ValueError, match="append"):
        commands.run(touch, append=True)
    assert not (tmp_path / "ran").exists()
    assert not (tmp_path / "x.log").exists()


def test_which_searches_the_base_path(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "tool").write_text("#!/bin/sh\n")
    (bin_dir / "tool").chmod(0o755)
    (bin_dir / "plain").write_text("")
    commands = SubprocessCommands(Environment({"PATH": str(bin_dir)}))

    assert commands.which("tool") == str(bin_dir / "tool")
    assert commands.which("plain") is None  # not executable
    assert commands.which("sh") is None  # only the base environment's PATH counts
    assert SubprocessCommands(Environment()).which("tool") is None
