"""FakeCommands: answers only an exact scripted (argv, cwd, input), runs succeed unless scripted."""

from collections.abc import Callable
from pathlib import Path

import pytest

from spark_llm.adapters.commands import check_output_options
from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed
from spark_llm.ports import CommandResult, Quiet
from tests.fakes import (
    ConsoleLine,
    DescribeCall,
    FakeCommands,
    FakeConsole,
    MemoryFiles,
    QueryCall,
    RunCall,
    WhichCall,
)

UNSCRIPTED = pytest.fail.Exception  # what a strict fake raises: a test failure, never caught by `except Exception`


def test_fake_commands_exact_argv_only() -> None:
    commands = FakeCommands()
    commands.answer(["docker", "image", "inspect", "img:1"], "sha256:abc\n", repeat=True)

    result = commands.query(["docker", "image", "inspect", "img:1"])

    assert result == CommandResult(returncode=0, stdout="sha256:abc\n", stderr="")
    for near in (
        ["docker", "image", "inspect"],  # a prefix
        ["docker", "image", "inspect", "img:1", "--format", "{{.Id}}"],  # a longer argv
        ["docker", "image", "inspect", "img:2"],  # one argument different
        ["docker image inspect img:1"],  # the same words as one string
    ):
        with pytest.raises(UNSCRIPTED, match="unscripted query"):
            commands.query(near)


def test_fake_commands_unscripted_query_names_the_argv() -> None:
    commands = FakeCommands()

    with pytest.raises(UNSCRIPTED, match=r"unscripted query: \['git', '-C', '/src dir', 'rev-parse', 'HEAD'\]"):
        commands.query(["git", "-C", "/src dir", "rev-parse", "HEAD"])

    assert commands.calls == [
        QueryCall(argv=["git", "-C", "/src dir", "rev-parse", "HEAD"], cwd=None, env=None, input=None, timeout=None)
    ]


def test_fake_commands_reports_unused() -> None:
    commands = FakeCommands()
    commands.answer(["docker", "ps"], "llm-qwen\n")
    commands.answer(["nvidia-smi"], "GB10\n", repeat=True)
    commands.answer(["df", "-B1", "/data"], "1\n")
    commands.answer(["df", "-B1", "/data"], "2\n")
    commands.run_returns(["docker", "pull", "img:1"], 1)

    commands.query(["docker", "ps"])
    commands.query(["df", "-B1", "/data"])

    assert commands.unused() == [
        ("query", ["nvidia-smi"], None, None),
        ("query", ["df", "-B1", "/data"], None, None),
        ("run", ["docker", "pull", "img:1"], None, None),
    ]


def test_fake_commands_answers_in_order_then_fails() -> None:
    commands = FakeCommands()
    commands.answer(["curl", "-s", "http://127.0.0.1:8000/v1/models"], returncode=7)
    commands.answer(["curl", "-s", "http://127.0.0.1:8000/v1/models"], '{"data": []}')
    argv = ["curl", "-s", "http://127.0.0.1:8000/v1/models"]

    assert commands.query(argv).returncode == 7
    assert commands.query(argv).stdout == '{"data": []}'
    with pytest.raises(UNSCRIPTED, match=r"asked 3 times, 2 answers scripted"):
        commands.query(argv)
    assert commands.unused() == []


def test_fake_commands_a_repeating_answer_is_the_last_one() -> None:
    commands = FakeCommands()
    commands.answer(["pgrep", "-s", "42"], returncode=0)
    commands.answer(["pgrep", "-s", "42"], returncode=1, repeat=True)

    assert [commands.query(["pgrep", "-s", "42"]).returncode for _ in range(4)] == [0, 1, 1, 1]
    with pytest.raises(ValueError, match="repeats"):
        commands.answer(["pgrep", "-s", "42"], returncode=0)


def test_fake_commands_records_queries_with_their_context() -> None:
    commands = FakeCommands()
    commands.answer(["git", "rev-parse", "HEAD"], "abc\n", cwd=Path("/src"), input="x")
    env = Environment.inherit({"PATH": "/usr/bin"})

    commands.query(["git", "rev-parse", "HEAD"], cwd=Path("/src"), env=env, input="x", timeout=5.0)

    assert commands.queries == [
        QueryCall(argv=["git", "rev-parse", "HEAD"], cwd=Path("/src"), env=env, input="x", timeout=5.0)
    ]


TF_DIR = Path("/home/spark-llm/tensorfold")
SHA_CHECK = ["sha256sum", "-c", "--quiet", "-"]


def test_fake_commands_match_cwd_and_input_exactly() -> None:
    # spark-llm.sh 865: ( cd "$TF_DIR" && printf '%s  %s\n' "$TF_SHA256" "$a" | sha256sum -c --quiet - )
    pin = "ab" * 32
    commands = FakeCommands()
    commands.answer(SHA_CHECK, cwd=TF_DIR, input=f"{pin}  tf.tar.gz\n", repeat=True)
    commands.answer(["git", "rev-parse", "HEAD"], "abc\n", repeat=True)  # no cwd, no input

    assert commands.query(SHA_CHECK, cwd=TF_DIR, input=f"{pin}  tf.tar.gz\n").returncode == 0
    for cwd, stdin in (
        (TF_DIR, f"{'cd' * 32}  tf.tar.gz\n"),  # another pin
        (TF_DIR, None),  # no input at all
        (Path("/home/spark-llm/velogb10"), f"{pin}  tf.tar.gz\n"),  # another folder
        (None, f"{pin}  tf.tar.gz\n"),
    ):
        with pytest.raises(UNSCRIPTED, match="unscripted query"):
            commands.query(SHA_CHECK, cwd=cwd, input=stdin)
    with pytest.raises(UNSCRIPTED, match="unscripted query"):
        commands.query(["git", "rev-parse", "HEAD"], input="")  # a script without input never answers one with it
    with pytest.raises(UNSCRIPTED, match="unscripted query"):
        commands.query(["git", "rev-parse", "HEAD"], cwd=Path("/src"))


def test_fake_commands_unscripted_query_shows_the_near_misses() -> None:
    commands = FakeCommands()
    commands.answer(SHA_CHECK, cwd=TF_DIR, input="pin  a\n")

    with pytest.raises(UNSCRIPTED) as raised:
        commands.query(SHA_CHECK, cwd=TF_DIR, input="other  a\n")

    message = str(raised.value)
    assert "cwd=PosixPath('/home/spark-llm/tensorfold') input='other  a\\n'" in message
    assert "scripted for this argv: cwd=PosixPath('/home/spark-llm/tensorfold') input='pin  a\\n'" in message


def test_fake_commands_run_returns_matches_cwd_and_input() -> None:
    commands = FakeCommands()
    commands.run_returns(["make", "install"], 2, cwd=Path("/src/a"))

    assert commands.run(["make", "install"], cwd=Path("/src/b")) == 0  # unmatched: an unscripted run succeeds
    assert commands.unused() == [("run", ["make", "install"], Path("/src/a"), None)]
    assert commands.run(["make", "install"], cwd=Path("/src/a"), check=False) == 2
    assert commands.unused() == []


def test_fake_commands_records_runs() -> None:
    commands = FakeCommands()
    env = Environment.inherit({"PATH": "/usr/bin"}).with_(VLLM_API_KEY="k")
    argv = ["docker", "build", "-t", "img", "."]

    assert commands.run(argv, cwd=Path("/src"), env=env, log=Path("/logs/build.log"), append=True) == 0
    commands.run(["docker", "rm", "-f", "llm-qwen"], quiet=Quiet.ALL, check=False)
    commands.run(["tee", "/x"], input="text\n")

    first, second, third = commands.runs
    assert first == RunCall(
        argv=argv,
        cwd=Path("/src"),
        env=env,
        input=None,
        log=Path("/logs/build.log"),
        append=True,
        quiet=Quiet.NONE,
        check=True,
    )
    assert first.env is not None
    assert first.env.names() == ["PATH", "VLLM_API_KEY"]
    assert (second.quiet, second.check, second.env) == (Quiet.ALL, False, None)
    assert third.input == "text\n"


def test_fake_commands_records_a_copy_of_the_argv() -> None:
    commands = FakeCommands()
    argv = ["docker", "ps"]

    commands.run(argv)
    argv.append("-a")

    assert commands.runs[0].argv == ["docker", "ps"]


def test_fake_commands_run_with_check_raises_on_failure() -> None:
    commands = FakeCommands()
    commands.run_returns(["docker", "pull", "img:1"], 1, stderr="manifest unknown\n")
    commands.run_returns(["docker", "pull", "img:1"], 125)

    with pytest.raises(CommandFailed) as raised:
        commands.run(["docker", "pull", "img:1"])

    assert raised.value.argv == ["docker", "pull", "img:1"]
    # As SubprocessCommands: the program's stderr went to the terminal or the log, never into the error.
    assert (raised.value.returncode, raised.value.stderr, raised.value.shown) == (1, "", True)
    assert commands.run(["docker", "pull", "img:1"], check=False) == 125
    assert commands.run(["docker", "pull", "img:1"]) == 0  # nothing scripted for a run: it succeeds
    assert len(commands.runs) == 3


def test_fake_commands_run_refuses_contradictory_output_options() -> None:
    commands = FakeCommands()

    with pytest.raises(ValueError, match="quiet"):
        commands.run(["make"], log=Path("/logs/make.log"), quiet=Quiet.STDOUT)
    with pytest.raises(ValueError, match="append"):
        commands.run(["make"], append=True)
    assert commands.runs == []


def test_fake_commands_run_with_stdout_to_stderr_shows_both_streams_on_stderr() -> None:
    # `cmd >&2` (Commands.run's stdout_to_stderr): what the program prints goes to the run's stderr, as the real
    # adapter sends it (test_the_real_adapter_sends_a_runs_stdout_to_stderr); a plain run's go where they go
    console = FakeConsole()
    commands = FakeCommands(console=console)
    commands.run_returns(["writer"], 0, stdout="said\n", stderr="warned\n", repeat=True)

    commands.run(["writer"], stdout_to_stderr=True)
    commands.run(["writer"])
    commands.run(["writer"], quiet=Quiet.STDERR)

    assert console.lines == [ConsoleLine("err", "said\n"), ConsoleLine("err", "warned\n"),
                             ConsoleLine("out", "said\n"), ConsoleLine("err", "warned\n"),
                             ConsoleLine("out", "said\n")]  # fmt: skip
    assert [run.stdout_to_stderr for run in commands.runs] == [True, False, False]


def test_stdout_to_stderr_goes_with_neither_a_log_nor_a_quiet() -> None:
    for options in ({"log": Path("/logs/x.log")}, {"quiet": Quiet.STDOUT}, {"quiet": Quiet.STDERR}):
        with pytest.raises(ValueError, match="stdout_to_stderr"):
            FakeCommands().run(["x"], stdout_to_stderr=True, **options)  # type: ignore[arg-type]


def test_the_real_adapter_sends_a_runs_stdout_to_stderr(tmp_path: Path) -> None:
    # In a process of its own, whose stdout and stderr this test reads apart
    import subprocess
    import sys

    child = (
        "import sys\nfrom spark_llm.adapters import SubprocessCommands\nfrom spark_llm.environment import Environment\n"
        "commands = SubprocessCommands(Environment({'PATH': '/usr/bin:/bin'}))\n"
        "program = [sys.executable, '-c', 'import sys; print(\"said\"); print(\"warned\", file=sys.stderr)']\n"
        "print('status', commands.run(program, stdout_to_stderr=True, check=False))\n"
    )
    ran = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=60, cwd=tmp_path)

    assert (ran.stdout, sorted(ran.stderr.splitlines())) == ("status 0\n", ["said", "warned"])


def test_fake_commands_query_and_run_are_scripted_apart() -> None:
    commands = FakeCommands()
    commands.run_returns(["docker", "ps"], 0)

    with pytest.raises(UNSCRIPTED, match="unscripted query"):
        commands.query(["docker", "ps"])


def test_fake_commands_describe_and_which() -> None:
    commands = FakeCommands(which={"docker": "/usr/bin/docker"})

    commands.describe("check sha256 of /x is abc")

    assert commands.which("docker") == "/usr/bin/docker"
    assert commands.which("uv") is None
    assert commands.descriptions == ["check sha256 of /x is abc"]
    assert commands.calls == [
        DescribeCall(text="check sha256 of /x is abc"),
        WhichCall(name="docker"),
        WhichCall(name="uv"),
    ]


def test_fake_commands_keeps_one_ordered_trace() -> None:
    commands = FakeCommands()
    commands.answer(["docker", "ps"], "")

    commands.run(["docker", "stop", "x"])
    commands.query(["docker", "ps"])
    commands.describe("done")

    assert [type(call).__name__ for call in commands.calls] == ["RunCall", "QueryCall", "DescribeCall"]


@pytest.mark.parametrize("quiet", list(Quiet))
@pytest.mark.parametrize("append", [False, True])
@pytest.mark.parametrize("log", [None, Path("/logs/make.log")])
def test_fake_commands_refuses_exactly_what_the_adapter_refuses(log: Path | None, append: bool, quiet: Quiet) -> None:
    def outcome(check: Callable[[], object]) -> tuple[type[Exception], str] | None:
        try:
            check()
        except ValueError as error:
            return type(error), str(error)
        return None

    adapter = outcome(lambda: check_output_options(log, append, quiet))
    fake = outcome(lambda: FakeCommands().run(["make"], log=log, append=append, quiet=quiet))

    assert fake == adapter


def test_fake_commands_query_with_stderr_to_stdout_gives_both_on_stdout() -> None:
    # `docker logs --tail 60 c 2>&1`: one stream, as the program wrote it. The fake gives the scripted stdout, then
    # the scripted stderr, as stdout; stderr is empty, as the real adapter leaves it.
    commands = FakeCommands()
    logs = ["docker", "logs", "--tail", "60", "llm-qwen"]
    commands.answer(logs, "loading\n", stderr="CUDA error: out of memory\n", returncode=1, repeat=True)

    merged = commands.query(logs, stderr_to_stdout=True)
    apart = commands.query(logs)

    assert merged == CommandResult(1, "loading\nCUDA error: out of memory\n", "")
    assert apart == CommandResult(1, "loading\n", "CUDA error: out of memory\n")
    assert [call.stderr_to_stdout for call in commands.queries] == [True, False]


def test_fake_commands_query_with_stderr_to_stdout_in_a_missing_folder() -> None:
    files = MemoryFiles()
    commands = FakeCommands(files=files)

    result = commands.query(["ls"], cwd=Path("/missing"), stderr_to_stdout=True)

    assert result == CommandResult(1, "cd: /missing: No such file or directory\n", "")


def test_fake_commands_records_quiet_stderr() -> None:
    # `run git -C <dir> fetch -q origin <ref> 2>/dev/null || true` (spark-llm.sh 322)
    commands = FakeCommands()
    fetch = ["git", "-C", "/src/polystrata", "fetch", "-q", "origin", "abc123"]
    commands.run_returns(fetch, 128)

    assert commands.run(fetch, quiet=Quiet.STDERR, check=False) == 128
    assert (commands.runs[0].quiet, commands.runs[0].check) == (Quiet.STDERR, False)
    with pytest.raises(ValueError, match="quiet"):
        commands.run(fetch, log=Path("/logs/git.log"), quiet=Quiet.STDERR)


# ---------------------------------------------------------------- stdin from a file, and a run's effect (Task 11)

SHARD = Path("/home/ada/spark-llm/models/deepseek41/shared/engram.gguf")


def test_fake_commands_match_an_input_file_exactly() -> None:
    # spark-llm.sh 604: got=$(sha256sum < "$f"): the program reads the file itself on its stdin.
    commands = FakeCommands()
    commands.answer(["sha256sum"], "ab  -\n", input_file=SHARD)

    assert commands.query(["sha256sum"], input_file=SHARD).stdout == "ab  -\n"
    with pytest.raises(UNSCRIPTED, match="unscripted query"):
        commands.query(["sha256sum"], input_file=SHARD.with_name("other.gguf"))
    with pytest.raises(UNSCRIPTED, match="unscripted query"):
        commands.query(["sha256sum"], input=str(SHARD))  # the file's name as text is not the file
    with pytest.raises(UNSCRIPTED, match="unscripted query"):
        commands.query(["sha256sum"])
    assert commands.queries[0] == QueryCall(["sha256sum"], None, None, None, None, input_file=SHARD)
    assert commands.unused() == []


def test_fake_commands_input_file_shows_in_unused_and_near_misses() -> None:
    commands = FakeCommands()
    commands.answer(["sha256sum"], "ab  -\n", input_file=SHARD)

    assert commands.unused() == [("query", ["sha256sum"], None, SHARD)]
    with pytest.raises(UNSCRIPTED) as raised:
        commands.query(["sha256sum"], input_file=SHARD.with_name("other.gguf"))
    assert f"scripted for this argv: cwd=None input_file={SHARD!r}" in str(raised.value)


def test_fake_commands_take_input_or_input_file_not_both() -> None:
    commands = FakeCommands()

    with pytest.raises(ValueError, match="input"):
        commands.answer(["sha256sum"], input="x", input_file=SHARD)
    with pytest.raises(ValueError, match="input"):
        commands.query(["sha256sum"], input="x", input_file=SHARD)
    assert commands.calls == []


def test_fake_commands_input_file_must_be_there_on_a_machine() -> None:
    # As the adapter: a file that cannot be opened runs nothing, status 1 and the reason on stderr (`< "$f"`).
    files = MemoryFiles()
    files.add_file(SHARD, b"abc")
    commands = FakeCommands(files=files)
    commands.answer(["sha256sum"], "ab  -\n", input_file=SHARD)
    missing = SHARD.with_name("missing.gguf")

    assert commands.query(["sha256sum"], input_file=missing) == CommandResult(
        1, "", f"{missing}: No such file or directory\n"
    )
    assert commands.query(["sha256sum"], input_file=SHARD).stdout == "ab  -\n"


def test_fake_commands_run_effect_happens_when_the_run_is_taken() -> None:
    # A scripted run can change the machine as the program would (curl growing a .part file).
    files = MemoryFiles()
    files.add_dir(SHARD.parent)
    commands = FakeCommands(files=files)
    part = Path(f"{SHARD}.part")
    commands.run_returns(["curl", "-o", str(part)], 18, effect=lambda: files.add_file(part, b"half"))

    assert not files.exists(part)
    assert commands.run(["curl", "-o", str(part)], check=False) == 18
    assert files.read_bytes(part) == b"half"
    assert commands.run(["curl", "-o", str(part)], check=False) == 0  # nothing more scripted: no effect either


# ---------------------------------------------------------------- a stream left on the terminal (Task 13)


def test_fake_commands_shown_streams_go_to_the_console_as_written() -> None:
    # `df` (stderr shown), `docker logs ... 2>&1 || true` (both on stdout), `pkill ... || true` (both shown): the fake
    # hands what the program wrote to the console, raw, in the order of the run's other lines, and leaves it out of
    # the result, as the real adapter does.
    console = FakeConsole()
    commands = FakeCommands(console=console)
    df = ["df", "-BG", "--output=avail", "/state"]
    logs = ["docker", "logs", "--tail", "60", "llm-x"]
    pkill = ["pkill", "-TERM", "-s", "4242"]
    commands.answer(df, "Avail\n 900G\n", stderr="df: warning\n")
    commands.answer(logs, "loading", stderr=" died", returncode=1)
    commands.answer(pkill, "out\n", stderr="pkill: denied\n", returncode=1)

    console.say("before")
    assert commands.query(df, show_stderr=True) == CommandResult(0, "Avail\n 900G\n", "")
    assert commands.query(logs, show_stdout=True, stderr_to_stdout=True) == CommandResult(1, "", "")
    assert commands.query(pkill, show_stdout=True, show_stderr=True) == CommandResult(1, "", "")

    assert console.lines == [
        ConsoleLine("say", "before"),
        ConsoleLine("err", "df: warning\n"),
        ConsoleLine("out", "loading died"),
        ConsoleLine("out", "out\n"),
        ConsoleLine("err", "pkill: denied\n"),
    ]
    assert [(call.show_stdout, call.show_stderr) for call in commands.queries] == [
        (False, True), (True, False), (True, True),
    ]  # fmt: skip


def test_fake_commands_shown_shell_messages_and_no_console() -> None:
    console = FakeConsole()
    commands = FakeCommands(files=MemoryFiles(), console=console)

    assert commands.query(["ls"], cwd=Path("/missing"), show_stderr=True) == CommandResult(1, "", "")
    assert console.lines == [ConsoleLine("err", "cd: /missing: No such file or directory\n")]
    quiet = FakeCommands()  # without a console, shown output goes nowhere
    quiet.answer(["true"], "x\n")
    assert quiet.query(["true"], show_stdout=True) == CommandResult(0, "", "")


def test_fake_commands_refuse_stderr_both_shown_and_folded() -> None:
    with pytest.raises(ValueError, match="stderr"):
        FakeCommands().query(["true"], show_stderr=True, stderr_to_stdout=True)


def test_fake_commands_run_takes_its_stdin_from_a_file() -> None:
    # A run whose stdin is a file (`< /dev/null`, as run.sh gets it): recorded, and scripted by that file as a query is
    commands = FakeCommands()
    null = Path("/dev/null")
    commands.run_returns(["./run.sh", "cfg"], 3, input_file=null)

    assert commands.run(["./run.sh", "cfg"], check=False) == 0  # the terminal's stdin: not the scripted run
    assert commands.unused() == [("run", ["./run.sh", "cfg"], None, null)]
    assert commands.run(["./run.sh", "cfg"], input_file=null, check=False) == 3
    assert [call.input_file for call in commands.runs] == [None, null]
    with pytest.raises(ValueError, match="not both"):
        commands.run(["cat"], input="x", input_file=null)
    assert len(commands.runs) == 2
