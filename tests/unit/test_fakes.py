"""The fakes every unit test is built on: strict (anything unscripted fails the test) and faithful to the ports."""

import inspect
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from spark_llm import ports
from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed
from spark_llm.ports import CommandResult, HttpResponse, Quiet, glob_sort_key
from tests.fakes import (
    ConsoleLine,
    DescribeCall,
    FakeClock,
    FakeCommands,
    FakeConsole,
    FakeHttp,
    FakeProcesses,
    Launch,
    MemoryFiles,
    QueryCall,
    Request,
    RunCall,
    StopCall,
    WhichCall,
)

UNSCRIPTED = pytest.fail.Exception  # what a strict fake raises: a test failure, never caught by `except Exception`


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


# ---------------------------------------------------------------- FakeCommands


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
    commands.run_returns(["docker", "pull", "img:1"], 1, stderr="denied\n")
    commands.run_returns(["docker", "pull", "img:1"], 125)

    with pytest.raises(CommandFailed) as raised:
        commands.run(["docker", "pull", "img:1"])

    assert raised.value.argv == ["docker", "pull", "img:1"]
    assert (raised.value.returncode, raised.value.stderr) == (1, "denied\n")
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


# ---------------------------------------------------------------- MemoryFiles


def test_memory_files_glob_sorted() -> None:
    files = MemoryFiles()
    for name in ("qwen27b-mtp", "qwen-nvfp4", "deepseek", "qwen27b-base", ".hidden"):
        files.add_dir(Path("/m/models") / name)
    files.add_file(Path("/m/models/qwen-notes.txt"))

    found = files.glob(Path("/m/models"), "*")

    assert found == sorted(found, key=glob_sort_key)
    assert {path.name for path in found} == {"qwen27b-mtp", "qwen-nvfp4", "deepseek", "qwen27b-base", "qwen-notes.txt"}
    assert files.glob(Path("/m/models"), "qwen27b-*") == [Path("/m/models/qwen27b-base"), Path("/m/models/qwen27b-mtp")]


def test_memory_files_glob_follows_shell_rules() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/a.safetensors"))
    files.add_file(Path("/m/b.safetensors"))
    files.add_file(Path("/m/.part.safetensors"))
    files.add_file(Path("/m/B.SAFETENSORS"))
    files.add_symlink(Path("/m/gone.safetensors"), Path("/nowhere"))  # a dangling link is still listed

    assert files.glob(Path("/m"), "*.safetensors") == [
        Path("/m/a.safetensors"),
        Path("/m/b.safetensors"),
        Path("/m/gone.safetensors"),
    ]
    assert files.glob(Path("/m"), ".*") == [Path("/m/.part.safetensors")]
    assert files.glob(Path("/m"), "[ab].safetensors") == [Path("/m/a.safetensors"), Path("/m/b.safetensors")]
    assert files.glob(Path("/m"), "?.safetensors") == [Path("/m/a.safetensors"), Path("/m/b.safetensors")]
    assert files.glob(Path("/nowhere"), "*") == []
    assert files.glob(Path("/m/a.safetensors"), "*") == []


def test_memory_files_glob_spans_levels() -> None:
    files = MemoryFiles()
    files.add_file(Path("/ps/engine/v2/strata"))
    files.add_file(Path("/ps/engine/v1/strata"))
    files.add_dir(Path("/ps/engine/v3"))
    files.add_file(Path("/ps/engine/file"))
    files.add_dir(Path("/real/v4"))
    files.add_file(Path("/real/v4/strata"))
    files.add_symlink(Path("/ps/engine/v4"), Path("/real/v4"))  # a linked folder is followed

    assert files.glob(Path("/ps"), "engine/*/strata") == [
        Path("/ps/engine/v1/strata"),
        Path("/ps/engine/v2/strata"),
        Path("/ps/engine/v4/strata"),
    ]


@pytest.mark.parametrize("pattern", ["", "/abs/*", "a//b", "../*", "./*", "[^a]*", "a\\*"])
def test_memory_files_glob_refuses_patterns_the_shell_would_read_differently(pattern: str) -> None:
    with pytest.raises(ValueError, match="pattern"):
        MemoryFiles().glob(Path("/m"), pattern)


def test_memory_files_symlinks_have_shell_test_semantics() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/real/model.gguf"), b"12345", mtime=1700000000.0)
    files.add_symlink(Path("/m/link.gguf"), Path("real/model.gguf"))  # relative: from the link's folder
    files.add_symlink(Path("/m/dangling"), Path("/m/real/gone"))
    files.add_symlink(Path("/m/dirlink"), Path("/m/real"))

    assert files.exists(Path("/m/link.gguf")) and files.is_file(Path("/m/link.gguf"))
    assert files.is_symlink(Path("/m/link.gguf"))
    assert not files.is_symlink(Path("/m/real/model.gguf"))
    assert files.size(Path("/m/link.gguf")) == 5
    assert files.mtime(Path("/m/link.gguf")) == 1700000000.0
    assert files.read_bytes(Path("/m/link.gguf")) == b"12345"
    assert files.readlink(Path("/m/link.gguf")) == Path("real/model.gguf")
    assert files.resolve(Path("/m/link.gguf")) == Path("/m/real/model.gguf")
    assert files.resolve(Path("/m/dirlink/model.gguf")) == Path("/m/real/model.gguf")
    assert files.resolve(Path("/m/dirlink/../real/./x")) == Path("/m/real/x")  # missing tail kept, like readlink -f

    assert not files.exists(Path("/m/dangling"))  # [ -e ] follows the link
    assert files.is_symlink(Path("/m/dangling"))  # [ -L ] does not
    assert not files.is_file(Path("/m/dangling"))
    assert files.is_dir(Path("/m/dirlink"))
    assert files.is_file(Path("/m/dirlink/model.gguf"))
    with pytest.raises(FileNotFoundError):
        files.size(Path("/m/dangling"))
    with pytest.raises(OSError, match="not a symbolic link"):
        files.readlink(Path("/m/real/model.gguf"))


def test_memory_files_reports_a_symlink_loop() -> None:
    files = MemoryFiles()
    files.add_symlink(Path("/m/a"), Path("/m/b"))
    files.add_symlink(Path("/m/b"), Path("/m/a"))

    assert not files.exists(Path("/m/a"))
    with pytest.raises(OSError, match="symbolic links"):
        files.read_text(Path("/m/a"))


def test_memory_files_reads() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/run.sh"), "#!/bin/sh\n", mode=0o755)
    files.add_file(Path("/m/README"), "héllo\n")
    files.add_dir(Path("/m/sub"))

    assert files.read_text(Path("/m/README")) == "héllo\n"
    assert files.size(Path("/m/README")) == len("héllo\n".encode())
    assert files.is_executable(Path("/m/run.sh"))
    assert not files.is_executable(Path("/m/README"))
    assert not files.is_executable(Path("/m/missing"))
    assert files.iterdir(Path("/m")) == [Path("/m/README"), Path("/m/run.sh"), Path("/m/sub")]
    assert files.is_dir(Path("/")) and files.iterdir(Path("/")) == [Path("/m")]
    with pytest.raises(FileNotFoundError):
        files.read_text(Path("/m/missing"))
    with pytest.raises(IsADirectoryError):
        files.read_bytes(Path("/m/sub"))
    with pytest.raises(NotADirectoryError):
        files.iterdir(Path("/m/README"))
    with pytest.raises(FileNotFoundError):
        files.iterdir(Path("/m/missing"))


def test_memory_files_refuses_relative_paths() -> None:
    with pytest.raises(ValueError, match="absolute"):
        MemoryFiles().exists(Path("models"))


def test_memory_files_sized_placeholder_has_a_size_and_no_contents() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/model-00001-of-00009.safetensors"), size=5_000_000_000)

    assert files.size(Path("/m/model-00001-of-00009.safetensors")) == 5_000_000_000
    with pytest.raises(UNSCRIPTED, match="placeholder"):
        files.read_bytes(Path("/m/model-00001-of-00009.safetensors"))
    with pytest.raises(ValueError, match="size"):
        files.add_file(Path("/m/x"), b"data", size=10)


def test_memory_files_write_text() -> None:
    clock = FakeClock()
    files = MemoryFiles(clock=clock)
    files.add_dir(Path("/home/spark-llm"))
    clock.advance(30)

    files.write_text(Path("/home/spark-llm/.api_key"), "k\n", mode=0o600)
    files.write_text(Path("/home/spark-llm/.active"), "qwen\n")

    assert files.read_text(Path("/home/spark-llm/.api_key")) == "k\n"
    assert files.mode(Path("/home/spark-llm/.api_key")) == 0o600
    assert files.mode(Path("/home/spark-llm/.active")) == 0o644
    assert files.mtime(Path("/home/spark-llm/.active")) == clock.now().timestamp()
    files.write_text(Path("/home/spark-llm/.api_key"), "k2\n")
    assert files.mode(Path("/home/spark-llm/.api_key")) == 0o600  # rewriting keeps the mode
    with pytest.raises(FileNotFoundError):
        files.write_text(Path("/home/missing/x"), "")
    with pytest.raises(IsADirectoryError):
        files.write_text(Path("/home/spark-llm"), "")


def test_memory_files_write_through_a_symlink_writes_its_target() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/real.json"), "{}")
    files.add_symlink(Path("/m/link.json"), Path("/m/real.json"))

    files.write_text(Path("/m/link.json"), "[]")

    assert files.read_text(Path("/m/real.json")) == "[]"
    assert files.is_symlink(Path("/m/link.json"))


def test_memory_files_mkdir_is_mkdir_p() -> None:
    files = MemoryFiles()
    files.mkdir(Path("/a/b/c"))
    files.mkdir(Path("/a/b/c"))
    files.add_file(Path("/a/file"))

    assert files.is_dir(Path("/a/b/c"))
    with pytest.raises(FileExistsError):
        files.mkdir(Path("/a/file"))
    with pytest.raises(NotADirectoryError):
        files.mkdir(Path("/a/file/sub"))  # what Path.mkdir(parents=True, exist_ok=True) raises there


def test_memory_files_remove_is_rm_f() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/real"))
    files.add_symlink(Path("/m/link"), Path("/m/real"))
    files.add_dir(Path("/m/dir"))

    files.remove(Path("/m/link"))
    files.remove(Path("/m/missing"))

    assert not files.is_symlink(Path("/m/link"))
    assert files.exists(Path("/m/real"))  # the link went, not its target
    files.remove(Path("/m/real"))
    assert not files.exists(Path("/m/real"))
    with pytest.raises(IsADirectoryError):
        files.remove(Path("/m/dir"))


def test_memory_files_remove_tree_is_rm_rf() -> None:
    files = MemoryFiles()
    files.add_file(Path("/keep/data"))
    files.add_file(Path("/m/pack/a/b"))
    files.add_symlink(Path("/m/pack/link"), Path("/keep"))
    files.add_symlink(Path("/m/linkdir"), Path("/keep"))

    files.remove_tree(Path("/m/pack"))
    files.remove_tree(Path("/m/linkdir"))  # the link, not the folder it names
    files.remove_tree(Path("/m/missing"))

    assert files.iterdir(Path("/m")) == []
    assert files.read_bytes(Path("/keep/data")) == b""
    with pytest.raises(PermissionError):
        files.remove_tree(Path("/"))


def test_memory_files_rename_replaces_like_mv() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/f.part"), b"new", mtime=5.0)
    files.add_file(Path("/m/f"), b"old")
    files.add_file(Path("/m/d/inner"))

    files.rename(Path("/m/f.part"), Path("/m/f"))
    files.rename(Path("/m/d"), Path("/m/e"))

    assert files.read_bytes(Path("/m/f")) == b"new"
    assert files.mtime(Path("/m/f")) == 5.0
    assert not files.exists(Path("/m/f.part"))
    assert files.is_file(Path("/m/e/inner")) and not files.exists(Path("/m/d"))
    with pytest.raises(FileNotFoundError):
        files.rename(Path("/m/missing"), Path("/m/x"))
    with pytest.raises(FileNotFoundError):
        files.rename(Path("/m/f"), Path("/nowhere/f"))
    with pytest.raises(IsADirectoryError):
        files.rename(Path("/m/f"), Path("/m/e"))
    with pytest.raises(OSError, match="into itself"):
        files.rename(Path("/m/e"), Path("/m/e/sub"))


def test_memory_files_symlink_is_ln_s() -> None:
    files = MemoryFiles()
    files.add_dir(Path("/m"))

    files.symlink(Path("../other/x"), Path("/m/x"))

    assert files.readlink(Path("/m/x")) == Path("../other/x")
    with pytest.raises(FileExistsError):
        files.symlink(Path("/y"), Path("/m/x"))  # even a dangling link is in the way
    with pytest.raises(FileNotFoundError):
        files.symlink(Path("/y"), Path("/missing/x"))


def test_memory_files_chmod_follows_links() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/key"), mode=0o644)
    files.add_symlink(Path("/m/link"), Path("/m/key"))

    files.chmod(Path("/m/link"), 0o600)

    assert files.mode(Path("/m/key")) == 0o600
    with pytest.raises(FileNotFoundError):
        files.chmod(Path("/m/missing"), 0o600)


# ---------------------------------------------------------------- FakeProcesses

PID_FILE = Path("/home/spark-llm/.velogb10.pid")
MARKER = "/home/spark-llm/velogb10/velogb10/gb10_inference"


def test_fake_processes_launch_records_and_runs() -> None:
    processes = FakeProcesses()
    env = Environment.inherit({"PATH": "/usr/bin"})
    argv = [MARKER, "--port", "8000"]

    processes.launch(argv, cwd=Path("/srv"), env=env, pid_file=PID_FILE, log=Path("/logs/vg.log"))

    assert processes.launches == [
        Launch(argv=argv, cwd=Path("/srv"), env=env, pid_file=PID_FILE, log=Path("/logs/vg.log"))
    ]
    pid = processes.pid_of(PID_FILE, MARKER)
    assert pid is not None
    assert processes.alive(pid)
    assert processes.pid_of(PID_FILE, "auth-proxy.py --listen") is None  # the marker must be in its argv
    assert processes.pid_of(Path("/home/spark-llm/.strata.pid"), MARKER) is None
    assert processes.session_members(pid) == [pid]
    assert processes.pid_files() == [PID_FILE]


def test_fake_processes_marker_matches_the_command_line_as_bash_reads_it() -> None:
    processes = FakeProcesses()
    processes.running(PID_FILE, ["python3", "-I", "-u", "/x/auth-proxy.py", "--listen", "0.0.0.0:8000"])

    assert processes.pid_of(PID_FILE, "auth-proxy.py --listen") is not None  # NULs read as spaces, across arguments


def test_fake_processes_stop_ends_our_process() -> None:
    processes = FakeProcesses()
    pid = processes.running(PID_FILE, [MARKER], pid=777)

    processes.stop(PID_FILE, "veloGB10", MARKER)

    assert pid == 777
    assert processes.stops == [StopCall(pid_file=PID_FILE, label="veloGB10", marker=MARKER)]
    assert not processes.alive(777)
    assert processes.pid_of(PID_FILE, MARKER) is None
    assert processes.session_members(777) == []
    assert processes.pid_files() == []


def test_fake_processes_stale_pid_file_is_removed_and_survivors_left() -> None:
    processes = FakeProcesses()
    processes.stale(PID_FILE, pid=555, session=[556, 557])

    assert processes.pid_of(PID_FILE, MARKER) is None
    assert processes.session_members(555) == [556, 557]
    processes.stop(PID_FILE, "veloGB10", MARKER)
    assert processes.pid_files() == []
    assert processes.session_members(555) == [556, 557]  # reported by the caller, never killed


def test_fake_processes_an_unrelated_process_under_our_pid_is_left_alone() -> None:
    processes = FakeProcesses()
    pid = processes.running(PID_FILE, ["/usr/bin/sshd"])

    assert processes.pid_of(PID_FILE, MARKER) is None
    processes.stop(PID_FILE, "veloGB10", MARKER)
    assert processes.alive(pid)
    assert processes.pid_files() == []


def test_fake_processes_exit_leaves_a_stale_pid_file() -> None:
    processes = FakeProcesses()
    processes.launch([MARKER], cwd=None, env=Environment(), pid_file=PID_FILE, log=Path("/logs/vg.log"))

    processes.exit(PID_FILE)

    assert processes.pid_of(PID_FILE, MARKER) is None
    assert processes.pid_files() == [PID_FILE]
    with pytest.raises(ValueError, match="no process"):
        processes.exit(Path("/home/spark-llm/.strata.pid"))


def test_fake_processes_pids_are_distinct_and_ports_are_scripted() -> None:
    processes = FakeProcesses()
    first = processes.running(PID_FILE, [MARKER])
    second = processes.running(Path("/home/spark-llm/.velogb10-proxy.pid"), ["auth-proxy.py", "--listen"])
    processes.listening.add(8000)

    assert first != second
    assert processes.port_listening(8000)
    assert not processes.port_listening(8001)
    with pytest.raises(ValueError, match="in use"):
        processes.running(Path("/x.pid"), ["x"], pid=first)


# ---------------------------------------------------------------- FakeHttp


def test_fake_http_answers_scripted_requests_and_records_them() -> None:
    http = FakeHttp()
    key = secrets.token_hex(16)
    http.answer("GET", "http://127.0.0.1:8000/v1/models", 401)
    http.answer("GET", "http://127.0.0.1:8000/v1/models", 200, '{"data": []}', key=key)
    http.answer("POST", "http://127.0.0.1:8000/v1/chat/completions", 0)  # a refused connection

    assert http.get("http://127.0.0.1:8000/v1/models", timeout=2) == HttpResponse(status=401, body="")
    assert http.get("http://127.0.0.1:8000/v1/models", key=key, timeout=2).status == 200
    response = http.post_json("http://127.0.0.1:8000/v1/chat/completions", "{}", headers={"X-Probe": "1"}, timeout=5)
    assert response == HttpResponse(status=0, body="")
    assert http.requests == [
        Request(method="GET", url="http://127.0.0.1:8000/v1/models", key=None, body=None, headers={}, timeout=2),
        Request(method="GET", url="http://127.0.0.1:8000/v1/models", key=key, body=None, headers={}, timeout=2),
        Request(
            method="POST",
            url="http://127.0.0.1:8000/v1/chat/completions",
            key=None,
            body="{}",
            headers={"X-Probe": "1"},
            timeout=5,
        ),
    ]
    assert http.unused() == []


def test_fake_http_unscripted_request_fails() -> None:
    http = FakeHttp()
    http.answer("POST", "http://127.0.0.1:8000/v1/models", 200)

    with pytest.raises(UNSCRIPTED, match=r"unscripted request: GET http://127.0.0.1:8000/v1/models"):
        http.get("http://127.0.0.1:8000/v1/models", timeout=1)
    assert http.unused() == [("POST", "http://127.0.0.1:8000/v1/models", None)]


CHAT = "http://127.0.0.1:8000/v1/chat/completions"
WRONG_KEY = "spark-llm-probe-wrong-key"  # spark-llm.sh noauth_status


def test_fake_http_matches_the_key_exactly() -> None:
    key = secrets.token_hex(16)
    http = FakeHttp()
    http.answer("POST", CHAT, 200, '{"choices": []}', key=key)  # readiness, with the key
    http.answer("POST", CHAT, 401)  # the probe without a key
    http.answer("POST", CHAT, 401, key=WRONG_KEY)  # the probe with a wrong key

    # in another order than scripted, each request still gets its own answer
    assert http.post_json(CHAT, "{}", key=WRONG_KEY, timeout=60).status == 401
    assert http.post_json(CHAT, "{}", timeout=60).status == 401
    assert http.post_json(CHAT, "{}", key=key, timeout=600).status == 200
    assert http.unused() == []


def test_fake_http_a_keyed_request_never_takes_a_keyless_answer() -> None:
    key = secrets.token_hex(16)
    http = FakeHttp()
    http.answer("POST", CHAT, 401)
    http.answer("GET", "http://127.0.0.1:8000/v1/models", 200, key=key)

    with pytest.raises(UNSCRIPTED, match=r"unscripted request: POST .*/v1/chat/completions with a key"):
        http.post_json(CHAT, "{}", key=key, timeout=60)
    http.answer("POST", CHAT, 401, key=WRONG_KEY)
    with pytest.raises(UNSCRIPTED, match=r"scripted for this URL: without a key, with another key$") as raised:
        http.post_json(CHAT, "{}", key=key, timeout=60)
    assert key not in str(raised.value)  # a key is described, never printed
    http.post_json(CHAT, "{}", key=WRONG_KEY, timeout=60)
    with pytest.raises(UNSCRIPTED, match=r"unscripted request: GET .*/v1/models without a key"):
        http.get("http://127.0.0.1:8000/v1/models", timeout=5)
    assert http.unused() == [("POST", CHAT, None), ("GET", "http://127.0.0.1:8000/v1/models", key)]


def test_fake_http_refuses_a_bearer_value_in_headers() -> None:
    http = FakeHttp()

    with pytest.raises(ValueError, match="key="):
        http.post_json(CHAT, "{}", headers={"authorization": f"Bearer {WRONG_KEY}"}, timeout=60)
    assert http.requests == []


def test_fake_http_repeating_answer() -> None:
    http = FakeHttp()
    http.answer("GET", "http://h/health", 0, repeat=True)

    assert [http.get("http://h/health", timeout=1).status for _ in range(3)] == [0, 0, 0]


# ---------------------------------------------------------------- FakeClock


def test_fake_clock_sleep_advances() -> None:
    clock = FakeClock()

    assert clock.monotonic() == 0.0
    start = clock.now()
    clock.sleep(1.5)
    clock.sleep(2)

    assert clock.monotonic() == 3.5
    assert clock.now() - start == timedelta(seconds=3.5)
    assert clock.sleeps == [1.5, 2]


def test_fake_clock_now_is_timezone_aware() -> None:
    assert FakeClock().now().tzinfo is not None
    start = datetime(2026, 12, 3, 9, 30, tzinfo=UTC)
    assert FakeClock(start=start).now() == start
    with pytest.raises(ValueError, match="timezone"):
        FakeClock(start=datetime(2026, 12, 3, 9, 30))  # naive on purpose


def test_fake_clock_advance_is_not_a_sleep_and_time_never_goes_back() -> None:
    clock = FakeClock()

    clock.advance(10)

    assert clock.monotonic() == 10.0
    assert clock.sleeps == []
    with pytest.raises(ValueError):
        clock.sleep(-1)
    with pytest.raises(ValueError):
        clock.advance(-1)


# ---------------------------------------------------------------- FakeConsole


def test_fake_console_records_every_call() -> None:
    console = FakeConsole()
    console.script_ask("Level [1-4]: ", "4")
    console.script_confirm("Proceed with cleanup level 'all'? This cannot be undone.", True)

    console.say("Stopping llm-qwen")
    console.info("  no models installed")
    console.warn("careful")
    level = console.ask("Level [1-4]: ")
    proceed = console.confirm("Proceed with cleanup level 'all'? This cannot be undone.")

    assert (level, proceed) == ("4", True)
    assert console.lines == [
        ConsoleLine("say", "Stopping llm-qwen"),
        ConsoleLine("info", "  no models installed"),
        ConsoleLine("warn", "careful"),
        ConsoleLine("ask", "Level [1-4]: "),
        ConsoleLine("confirm", "Proceed with cleanup level 'all'? This cannot be undone."),
    ]
    assert console.texts("say", "info") == ["Stopping llm-qwen", "  no models installed"]
    assert console.unused() == []


def test_fake_console_unscripted_prompt_fails() -> None:
    console = FakeConsole()

    with pytest.raises(UNSCRIPTED, match=r"unscripted confirm: 'Delete it\?'"):
        console.confirm("Delete it?")
    with pytest.raises(UNSCRIPTED, match="unscripted ask: '> '"):
        console.ask("> ")


def test_fake_console_prompt_must_match_the_script() -> None:
    console = FakeConsole()
    console.script_confirm("Delete the weights?", False)

    with pytest.raises(UNSCRIPTED, match=r"'Delete everything\?'.*'Delete the weights\?'"):
        console.confirm("Delete everything?")
    with pytest.raises(UNSCRIPTED, match="ask"):
        console.ask("Delete the weights?")  # the script holds a confirm, not an ask


def test_fake_console_yes_confirms_without_a_script() -> None:
    console = FakeConsole(yes=True)
    console.script_confirm("Unused?", False)

    assert console.confirm("Delete it?") is True
    assert console.lines == [ConsoleLine("confirm", "Delete it?")]
    assert console.unused() == [ConsoleLine("confirm", "Unused?")]


def test_fake_console_ask_can_meet_the_end_of_input() -> None:
    console = FakeConsole()
    console.script_ask("> ", None)

    with pytest.raises(EOFError):
        console.ask("> ")
    assert console.lines == [ConsoleLine("ask", "> ")]


# ---------------------------------------------------------------- fakes sharing one MemoryFiles: one machine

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
    with pytest.raises(FileNotFoundError):
        commands.query(["ls"], cwd=HOME / "missing")
    files.add_file(HOME / "notes.txt")
    with pytest.raises(NotADirectoryError):
        commands.run(["make"], cwd=HOME / "notes.txt")
    with pytest.raises(FileNotFoundError):
        commands.run(["make"], log=HOME / "no-logs" / "build.log")  # make_dirs was forgotten
    with pytest.raises(IsADirectoryError):
        commands.run(["make"], log=HOME / "logs")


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
