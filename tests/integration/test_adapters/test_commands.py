"""SubprocessCommands: programs run as the Bash script runs them."""

import contextlib
import os
import re
import shlex
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path

import pytest

from spark_llm.adapters import SubprocessCommands
from spark_llm.adapters import commands as commands_module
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


def running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def kill_if_left(pid_file: Path) -> None:
    """Afterwards: the test's own child, by the PID it wrote, if a failure left it running."""
    if pid_file.exists():
        with contextlib.suppress(ProcessLookupError, ValueError):
            os.kill(int(pid_file.read_text()), signal.SIGKILL)


def test_query_timeout_ends_the_whole_process_group_as_timeout_does(tmp_path: Path) -> None:
    # timeout(1) runs the program in a process group of its own and signals the whole group: a wrapper's children
    # end with it, where killing only the wrapper would leave them running.
    commands = SubprocessCommands(PATH_ONLY)
    pid_file = tmp_path / "child.pid"
    script = f"sleep 300 & echo $! > {shlex.quote(str(pid_file))}; echo started; wait"
    started = time.monotonic()

    try:
        result = commands.query(["sh", "-c", script], timeout=1.0)

        assert (result.returncode, result.stdout) == (124, "started\n")
        assert time.monotonic() - started < 10
        assert wait_for(lambda: not running(int(pid_file.read_text())), 5)
    finally:
        kill_if_left(pid_file)


def test_query_timeout_kills_what_ignores_sigterm_as_timeout_k_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(commands_module, "KILL_AFTER", 0.5)
    commands = SubprocessCommands(PATH_ONLY)
    pid_file = tmp_path / "child.pid"
    stubborn = (
        "import os, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
        "time.sleep(300)\n"
    )

    try:
        result = commands.query([PYTHON, "-c", stubborn, str(pid_file)], timeout=1.0)

        assert result.returncode == 137  # SIGKILL was needed: 128 + 9, as timeout -k reports it
        assert wait_for(lambda: not running(int(pid_file.read_text())), 5)
    finally:
        kill_if_left(pid_file)


def test_query_timeout_is_bounded_when_a_process_outside_its_group_holds_the_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A child that left the group (its own session) keeps stdout open; no signal reaches it, but the query still ends.
    monkeypatch.setattr(commands_module, "KILL_AFTER", 0.5)
    commands = SubprocessCommands(PATH_ONLY)
    pid_file = tmp_path / "child.pid"
    leaver = "import os, sys, time; os.setsid(); open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(8)"
    wrapper = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]])\n"
        "print('started', flush=True)\n"
        "time.sleep(300)\n"
    )
    started = time.monotonic()

    try:
        result = commands.query([PYTHON, "-c", wrapper, leaver, str(pid_file)], timeout=1.0)

        assert (result.returncode, result.stdout) == (124, "started\n")  # the program itself ended on SIGTERM
        assert time.monotonic() - started < 5
    finally:
        kill_if_left(pid_file)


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


# aider-polyglot.sh 252: `bench ... 2>&1 | tee -a "$d/benchmark.log" | grep -a -E '^(  pass_rate|...)'`
SHOWN = re.compile(rb"^(  pass_rate|  percent_cases|  completed_tests|fnames:|Copying)")


def test_run_with_show_matching_tees_into_the_log_and_shows_the_matching_lines_as_they_come(
    capfdbinary: pytest.CaptureFixture[bytes], tmp_path: Path
) -> None:
    commands = SubprocessCommands(PATH_ONLY)
    log, release = tmp_path / "benchmark.log", tmp_path / "release"
    log.write_bytes(b"an earlier session\n")
    script = (
        "import os, sys, time\n"
        "sys.stdout.buffer.write(b'fnames: /x/clock\\nnoise\\n'); sys.stdout.flush()\n"
        "sys.stderr.write('Copying x\\n'); sys.stderr.flush()\n"
        "while not os.path.exists(sys.argv[1]): time.sleep(0.05)\n"
        "sys.stdout.buffer.write(b'  pass_rate_1: 5\\xff\\n  x pass_rate\\n  completed_tests: 2')\n"
        "sys.exit(3)\n"
    )
    statuses: list[int] = []
    worker = threading.Thread(
        target=lambda: statuses.append(
            commands.run([PYTHON, "-c", script, str(release)], log=log, append=True, check=False, show_matching=SHOWN)
        )
    )
    shown = bytearray()

    worker.start()
    try:  # both there while the program still runs
        assert wait_for(lambda: log.read_bytes() == b"an earlier session\nfnames: /x/clock\nnoise\nCopying x\n")
        assert wait_for(
            lambda: bool(shown.extend(capfdbinary.readouterr().out)) or shown == b"fnames: /x/clock\nCopying x\n"
        )
    finally:
        release.write_text("")
        worker.join(30)
    shown += capfdbinary.readouterr().out
    assert statuses == [3]  # the program's status, as PIPESTATUS[0] reads it
    assert log.read_bytes().endswith(b"Copying x\n  pass_rate_1: 5\xff\n  x pass_rate\n  completed_tests: 2")
    # grep: each matching line as it is, bytes and all, and a newline after a last line without one
    assert bytes(shown) == b"fnames: /x/clock\nCopying x\n  pass_rate_1: 5\xff\n  completed_tests: 2\n"


def test_run_with_show_matching_needs_a_log_and_no_input(tmp_path: Path) -> None:
    commands = SubprocessCommands(PATH_ONLY)

    with pytest.raises(ValueError, match="a log"):
        commands.run(["true"], show_matching=SHOWN)
    with pytest.raises(ValueError, match="input"):
        commands.run(["cat"], log=tmp_path / "x.log", input="x", show_matching=SHOWN)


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


def test_a_failed_run_carries_only_what_it_has_shown(capfd: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    commands = SubprocessCommands(PATH_ONLY)
    missing = f"spark-llm-no-such-program-{uuid.uuid4().hex}"

    with pytest.raises(CommandFailed) as ran:  # a program that ran: its stderr reached the terminal, not the error
        commands.run(["sh", "-c", "echo manifest unknown >&2; exit 1"])
    assert (ran.value.stderr, ran.value.shown) == ("", True)
    assert capfd.readouterr() == ("", "manifest unknown\n")

    with pytest.raises(CommandFailed) as logged:
        commands.run(["sh", "-c", "echo manifest unknown >&2; exit 1"], log=tmp_path / "pull.log")
    assert (logged.value.stderr, logged.value.shown) == ("", True)
    assert (tmp_path / "pull.log").read_text() == "manifest unknown\n"

    with pytest.raises(CommandFailed) as not_started:  # the shell's own message: written, and carried as shown
        commands.run([missing])
    assert (not_started.value.returncode, not_started.value.shown) == (127, True)
    assert not_started.value.stderr == f"{missing}: command not found\n"
    assert capfd.readouterr() == ("", f"{missing}: command not found\n")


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


def test_run_reads_its_stdin_from_a_file_as_a_redirection_does(tmp_path: Path) -> None:
    # `./run.sh "$cfg" > "$log" 2>&1 < /dev/null` (spark-llm.sh 1238): the program reads the file, here /dev/null
    commands = SubprocessCommands(PATH_ONLY)
    log, notes, ran = tmp_path / "run.log", tmp_path / "notes.txt", tmp_path / "ran"
    notes.write_text("from the file\n")
    script = "if [ /dev/stdin -ef /dev/null ]; then echo null; fi; cat"

    assert commands.run(["sh", "-c", script], input_file=Path("/dev/null"), log=log) == 0
    assert log.read_text() == "null\n"
    commands.run(["sh", "-c", script], input_file=notes, log=log)
    assert log.read_text() == "from the file\n"
    # one it cannot open: the redirection's message where the program's stderr goes (the log here), status 1, and
    # the program never runs
    missing = tmp_path / "missing"
    assert commands.run(["touch", str(ran)], input_file=missing, log=log, check=False) == 1
    assert log.read_text() == f"{missing}: No such file or directory\n" and not ran.exists()
    with pytest.raises(CommandFailed) as raised:
        commands.run(["touch", str(ran)], input_file=missing, log=log)
    assert (raised.value.returncode, raised.value.shown) == (1, True)
    with pytest.raises(ValueError, match="not both"):
        commands.run(["cat"], input="x", input_file=notes)
    assert not ran.exists()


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


def test_query_with_stderr_to_stdout_keeps_the_order_the_program_wrote() -> None:
    # `docker logs --tail 60 "$c" 2>&1` (spark-llm.sh 1435-1442): the container's stderr folded into its stdout, line by
    # line in the order written, as bash's 2>&1 gives it.
    commands = SubprocessCommands(PATH_ONLY)
    script = "echo one; echo two >&2; echo three; echo four >&2; printf 'no newline' >&2; exit 3"
    oracle = subprocess.run(
        ["bash", "-c", 'sh -c "$1" 2>&1', "_", script], capture_output=True, text=True, env=PATH_ONLY.as_dict()
    )

    result = commands.query(["sh", "-c", script], stderr_to_stdout=True)

    assert result == CommandResult(3, oracle.stdout, "")
    assert result.stdout == "one\ntwo\nthree\nfour\nno newline"


def test_query_with_stderr_to_stdout_of_a_missing_program() -> None:
    commands = SubprocessCommands(PATH_ONLY)
    missing = f"spark-llm-no-such-program-{uuid.uuid4().hex}"

    assert commands.query([missing], stderr_to_stdout=True) == CommandResult(127, f"{missing}: command not found\n", "")


def test_run_quiet_stderr_drops_only_stderr_as_2_dev_null_does(capfd: pytest.CaptureFixture[str]) -> None:
    # `run git -C <dir> fetch -q origin <ref> 2>/dev/null || true` (spark-llm.sh 322)
    commands = SubprocessCommands(PATH_ONLY)
    missing = f"spark-llm-no-such-program-{uuid.uuid4().hex}"

    assert commands.run(["sh", "-c", "echo out; echo err >&2; exit 2"], quiet=Quiet.STDERR, check=False) == 2
    assert capfd.readouterr() == ("out\n", "")
    assert commands.run([missing], quiet=Quiet.STDERR, check=False) == 127
    assert capfd.readouterr() == ("", "")  # the shell's own message went to /dev/null too


def test_query_reads_stdin_from_a_file_as_a_redirection_does(tmp_path: Path) -> None:
    # `got=$(sha256sum < "$f")` (spark-llm.sh 604): the program reads the file itself, as bash's `<` gives it, so a
    # file of any size streams through without the package holding it.
    shard = tmp_path / "shard.bin"
    shard.write_bytes(bytes(range(256)) * 4096)  # 1 MiB, every byte value
    commands = SubprocessCommands(PATH_ONLY)
    oracle = subprocess.run(
        ["bash", "-c", 'sha256sum < "$1"', "_", str(shard)], capture_output=True, text=True, env=PATH_ONLY.as_dict()
    )

    result = commands.query(["sha256sum"], input_file=shard)

    assert result == CommandResult(0, oracle.stdout, "")
    assert result.stdout.endswith("  -\n")


def test_query_with_an_input_file_it_cannot_open_runs_nothing(tmp_path: Path) -> None:
    commands = SubprocessCommands(PATH_ONLY)
    marker = tmp_path / "ran"
    missing = tmp_path / "missing.bin"

    result = commands.query(["sh", "-c", f"touch {shlex.quote(str(marker))}"], input_file=missing)

    assert result == CommandResult(1, "", f"{missing}: No such file or directory\n")
    assert not marker.exists()
    with pytest.raises(ValueError, match="input"):
        commands.query(["cat"], input="x", input_file=tmp_path / "shard.bin")


# ---------------------------------------------------------------- a query whose output stays on the terminal


def oracle_streams(command: str, script: str) -> tuple[str, str]:
    """What bash leaves on the terminal (stdout, stderr) for `command`, in which "$1" is `sh -c <script>`."""
    done = subprocess.run(["bash", "-c", command, "_", script], capture_output=True, text=True, env=PATH_ONLY.as_dict())
    return done.stdout, done.stderr


def test_query_with_show_stderr_leaves_stderr_on_the_terminal(capfd: pytest.CaptureFixture[str]) -> None:
    # `free=$(df -BG --output=avail "$d" | tail -1 ...)` (spark-llm.sh 254): the program's stdout is read, its stderr
    # goes to the terminal as it writes it.
    commands = SubprocessCommands(PATH_ONLY)
    script = "echo out; echo 'err one' >&2; printf 'err two' >&2; exit 4"
    _, oracle_err = oracle_streams('out=$(sh -c "$1"); printf "%s" "$out" > /dev/null', script)

    result = commands.query(["sh", "-c", script], show_stderr=True)

    assert result == CommandResult(4, "out\n", "")
    assert capfd.readouterr() == ("", oracle_err)
    assert oracle_err == "err one\nerr two"


def test_query_with_show_stdout_and_stderr_to_stdout_prints_both_as_written(capfd: pytest.CaptureFixture[str]) -> None:
    # `docker logs --tail 60 "$c" 2>&1 || true` (spark-llm.sh 1435): not captured at all, both streams on the terminal's
    # stdout in the order written, the bytes as they are (no newline added, nothing re-encoded).
    commands = SubprocessCommands(PATH_ONLY)
    script = "echo one; echo two >&2; printf 'three \\377'; printf ' four' >&2; exit 3"
    oracle = subprocess.run(["bash", "-c", 'sh -c "$1" 2>&1 || true', "_", script], capture_output=True,
                            env=PATH_ONLY.as_dict())  # fmt: skip

    result = commands.query(["sh", "-c", script], show_stdout=True, stderr_to_stdout=True)

    assert result == CommandResult(3, "", "")
    captured = capfd.readouterr()  # capfd decodes with errors=replace; compare the bytes through the same decoding
    assert (captured.out, captured.err) == (oracle.stdout.decode(errors="replace"), "")
    assert oracle.stdout == b"one\ntwo\nthree \xff four"


def test_query_with_show_stdout_and_show_stderr_prints_each_on_its_own(capfd: pytest.CaptureFixture[str]) -> None:
    # `pkill -TERM -s "$pid" || true` (spark-llm.sh 840): a direct call, nothing read back
    commands = SubprocessCommands(PATH_ONLY)
    script = "echo out; echo err >&2; exit 1"

    assert commands.query(["sh", "-c", script], show_stdout=True, show_stderr=True) == CommandResult(1, "", "")
    assert capfd.readouterr() == ("out\n", "err\n")


def test_query_shows_the_shells_messages_where_its_stderr_goes(
    capfd: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    commands = SubprocessCommands(PATH_ONLY)
    missing = f"spark-llm-no-such-program-{uuid.uuid4().hex}"
    nowhere = tmp_path / "nowhere"

    assert commands.query([missing], show_stderr=True) == CommandResult(127, "", "")
    assert capfd.readouterr() == ("", f"{missing}: command not found\n")
    assert commands.query([missing], show_stdout=True, stderr_to_stdout=True) == CommandResult(127, "", "")
    assert capfd.readouterr() == (f"{missing}: command not found\n", "")
    assert commands.query(["true"], cwd=nowhere, show_stderr=True) == CommandResult(1, "", "")
    assert capfd.readouterr() == ("", f"cd: {nowhere}: No such file or directory\n")
    assert commands.query(["cat"], input_file=nowhere, show_stderr=True) == CommandResult(1, "", "")
    assert capfd.readouterr() == ("", f"{nowhere}: No such file or directory\n")


def test_query_refuses_stderr_both_shown_and_folded_into_stdout() -> None:
    with pytest.raises(ValueError, match="stderr"):
        SubprocessCommands(PATH_ONLY).query(["true"], show_stderr=True, stderr_to_stdout=True)
