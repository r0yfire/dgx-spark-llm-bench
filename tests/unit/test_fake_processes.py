"""FakeProcesses: native servers simulated, found by PID file and marker."""

from pathlib import Path

import pytest

from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from tests.fakes import ConsoleLine, FakeConsole, FakeProcesses, Launch, MemoryFiles, StopCall
from tests.unit.test_dry_run import MARKER as TF_MARKER
from tests.unit.test_dry_run import ROOT, SERVER, machine, seed_process

PID_FILE = Path("/home/spark-llm/.velogb10.pid")
MARKER = "/home/spark-llm/velogb10/velogb10/gb10_inference"
HOME = Path("/home/spark-llm")
PID = HOME / ".velogb10.pid"
STALE = HOME / ".velogb10-proxy.pid"
LOG = HOME / "logs" / "velogb10.log"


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
    processes.listening.add("8000")

    assert first != second
    assert processes.port_listening("8000")
    assert not processes.port_listening("8001")
    with pytest.raises(ValueError, match="in use"):
        processes.running(Path("/x.pid"), ["x"], pid=first)


# ---------------------------------------------------------------- dry run, and the fake beside LinuxProcesses


def test_fake_processes_launch_under_dry_run_is_refused() -> None:
    files = MemoryFiles()
    files.add_dir(HOME / "logs")
    processes = FakeProcesses(files=files, dry_run=True)

    with pytest.raises(SparkLlmError) as raised:
        processes.launch([MARKER, "--port", "8000"], cwd=None, env=Environment(), pid_file=PID, log=LOG)

    assert str(raised.value) == f"internal: launching {MARKER} under --dry-run"  # every start returns before
    assert (processes.launches, processes.pid_files()) == ([], [])
    assert not files.exists(LOG)


def test_fake_processes_stop_under_dry_run_only_says_what_it_would_do() -> None:
    console = FakeConsole()
    processes = FakeProcesses(console=console, dry_run=True)
    pid = processes.running(PID, [MARKER], pid=4242)
    processes.stale(STALE, pid=555, session=[556])

    processes.stop(PID, "veloGB10", MARKER)
    processes.stop(STALE, "veloGB10 proxy", "auth-proxy.py")

    assert console.texts("say") == [
        "(dry run: would stop veloGB10, pid 4242, and every process in its session)",
        "veloGB10 proxy: its server is gone, but processes of its session 555 are still running (556). "
        "Check: ps -o pid,args -s 555",
        f"veloGB10 proxy: not running (dry run: would remove the stale PID file {STALE})",
    ]
    assert processes.alive(pid)
    assert processes.pid_of(PID, MARKER) == pid
    assert processes.pid_files() == [STALE, PID]  # sorted: "-" comes before "."
    assert processes.stops == [StopCall(PID, "veloGB10", MARKER), StopCall(STALE, "veloGB10 proxy", "auth-proxy.py")]


type Scenario = str
SCENARIOS: list[Scenario] = ["running", "stale with survivors", "stale alone", "reused pid", "no pid file"]
REAL_PID_FILE = ROOT / ".tensorfold.pid"


def stop_on_linux_processes(scenario: Scenario, *, dry_run: bool) -> tuple[list[ConsoleLine], bool]:
    """native_stop by the real adapter on stand-ins: what it says, and whether the PID file is left."""
    m = machine(dry_run=dry_run)
    if scenario == "running":
        seed_process(m.files, 4242, 777, SERVER)
        m.commands.answer(["pkill", "-TERM", "-s", "4242"])
        m.commands.answer(["pgrep", "-s", "4242"], returncode=1)
    elif scenario == "stale with survivors":
        m.commands.answer(["pgrep", "-s", "4242"], "4300\n4301\n")
    elif scenario == "stale alone":
        m.commands.answer(["pgrep", "-s", "4242"], returncode=1)
    elif scenario == "reused pid":
        seed_process(m.files, 4242, 999, ["/usr/bin/other"])
    if scenario != "no pid file":
        m.files.write_text(REAL_PID_FILE, "4242 777\n")
    m.processes.stop(REAL_PID_FILE, "TensorFold", TF_MARKER)
    return m.console.lines, m.files.exists(REAL_PID_FILE)


def stop_on_fake_processes(scenario: Scenario, *, dry_run: bool) -> tuple[list[ConsoleLine], bool]:
    files, console = MemoryFiles(), FakeConsole()
    processes = FakeProcesses(files=files, console=console, dry_run=dry_run)
    if scenario == "running":
        processes.running(REAL_PID_FILE, SERVER, pid=4242)
    elif scenario == "stale with survivors":
        processes.stale(REAL_PID_FILE, pid=4242, session=[4300, 4301])
    elif scenario == "stale alone":
        processes.stale(REAL_PID_FILE, pid=4242)
    elif scenario == "reused pid":
        processes.running(REAL_PID_FILE, ["/usr/bin/other"], pid=4242)
    processes.stop(REAL_PID_FILE, "TensorFold", TF_MARKER)
    return console.lines, files.exists(REAL_PID_FILE)


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_fake_processes_stop_says_and_does_what_linux_processes_does(scenario: Scenario, dry_run: bool) -> None:
    real = stop_on_linux_processes(scenario, dry_run=dry_run)

    assert stop_on_fake_processes(scenario, dry_run=dry_run) == real


def test_fake_processes_launch_under_dry_run_refuses_as_linux_processes_does() -> None:
    m = machine(dry_run=True)
    fake = FakeProcesses(files=m.files, dry_run=True)
    log = ROOT / "logs" / "tf.log"

    with pytest.raises(SparkLlmError) as real:
        m.processes.launch(SERVER, cwd=None, env=Environment(), pid_file=REAL_PID_FILE, log=log)
    with pytest.raises(SparkLlmError) as faked:
        fake.launch(SERVER, cwd=None, env=Environment(), pid_file=REAL_PID_FILE, log=log)

    assert str(faked.value) == str(real.value)
    assert (m.files.exists(REAL_PID_FILE), m.files.exists(log)) == (False, False)
