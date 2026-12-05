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
    assert processes.pid_files() == []


def test_fake_processes_stale_pid_file_is_removed_and_survivors_left() -> None:
    console = FakeConsole()
    processes = FakeProcesses(console=console)
    processes.stale(PID_FILE, pid=555, session=[556, 557])

    assert processes.pid_of(PID_FILE, MARKER) is None
    processes.stop(PID_FILE, "veloGB10", MARKER)
    processes.stop(PID_FILE, "veloGB10", MARKER)  # nothing left to stop: the survivors were reported, never killed
    assert processes.pid_files() == []
    assert console.texts("say") == [
        "veloGB10: its server is gone, but processes of its session 555 are still running (556 557). "
        "Check: ps -o pid,args -s 555",
        f"veloGB10: not running (removing the stale PID file {PID_FILE})",
    ]


def test_fake_processes_an_unrelated_process_under_our_pid_is_left_alone() -> None:
    processes = FakeProcesses()
    pid = processes.running(PID_FILE, ["/usr/bin/sshd"], pid_file_start="1")  # it took the PID of a server now gone

    assert processes.pid_of(PID_FILE, MARKER) is None
    processes.stop(PID_FILE, "veloGB10", MARKER)
    assert processes.alive(pid)
    assert processes.pid_files() == []


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
def test_fake_processes_our_process_without_the_marker_is_kept_and_the_stop_fails(dry_run: bool) -> None:
    # The PID file's START is the process's: it is the process the file was written for, so the file is not stale
    # even though the marker is not in its command line (a home spelled another way): nothing is stopped or removed
    # (checkpoint 3, F1).
    files, console = MemoryFiles(), FakeConsole()
    processes = FakeProcesses(files=files, console=console, dry_run=dry_run)
    pid = processes.running(PID, ["spark-llm/velogb10/velogb10/gb10_inference", "--server"], pid=4242)

    with pytest.raises(SparkLlmError) as raised:
        processes.stop(PID, "veloGB10", MARKER)

    assert str(raised.value) == (
        f"veloGB10: PID 4242 is the process its PID file was written for, but its command line does not name {MARKER}: "
        "left running; stop it by hand"
    )
    assert (console.lines, processes.alive(pid), processes.pid_files()) == ([], True, [PID])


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
SCENARIOS: list[Scenario] = [
    "running",
    "stale with survivors",
    "stale alone",
    "reused pid",
    "no pid file",
    "started at another time",
    "ignores SIGTERM",
    "survives SIGKILL",
    # PID files the fake did not write itself, laid out on the shared files as a test or another tool leaves them
    # (checkpoint 2 review, F3): the fake reads them as the adapter does
    "PID file written directly",
    "garbage",
    "no START field",
    # the state folder spelled another way by the tool that started the server, or by the marker (checkpoint 3, F1)
    "home spelled with //",
    "home spelled with /./",
    "marker spelled with //",
    "our process, marker missing",  # its START matches: kept, nothing stopped, the stop fails
    "no START field, marker missing",  # an older PID file: the marker decides alone, so it is stale
    "a folder at the PID file",  # [ -s ] is true for a folder: stale, and its removal fails (checkpoint 3, F5)
]
REAL_PID_FILE = ROOT / ".tensorfold.pid"
# What each scenario's PID file holds (every other scenario's: "4242 777\n"; none for "no pid file")
PID_FILE_TEXT = {"garbage": "garbage\n", "no START field": "4242\n", "no START field, marker missing": "4242\n"}
# The server's command line in each scenario (every other running one's: SERVER), and the marker a stop is given
# (every other scenario's: TF_MARKER)
SPELLED = {
    "home spelled with //": "/home/ada/spark-llm//tensorfold/",  # SPARK_LLM_HOME=/home/ada/spark-llm/
    "home spelled with /./": "/home/ada/./spark-llm/tensorfold/",  # SPARK_LLM_HOME=/home/ada/./spark-llm
    "our process, marker missing": "spark-llm/tensorfold/",  # SPARK_LLM_HOME=spark-llm, from /home/ada
    "no START field, marker missing": "spark-llm/tensorfold/",
}
MARKERS = {"marker spelled with //": "/home/ada/spark-llm//tensorfold/"}


def server_argv(scenario: Scenario) -> list[str]:
    return [SERVER[0].replace(TF_MARKER, SPELLED.get(scenario, TF_MARKER), 1), *SERVER[1:]]


def outcome(
    console: list[ConsoleLine], files: MemoryFiles, error: Exception | None
) -> tuple[list[ConsoleLine], bool, str]:
    return console, files.exists(REAL_PID_FILE), "" if error is None else f"{type(error).__name__}: {error}"


def stop_on_linux_processes(scenario: Scenario, *, dry_run: bool) -> tuple[list[ConsoleLine], bool, str]:
    """native_stop by the real adapter on stand-ins: what it says, whether the PID file is left, and the error."""
    m = machine(dry_run=dry_run)
    if scenario == "running":
        seed_process(m.files, 4242, 777, SERVER)
        m.commands.answer(["pkill", "-TERM", "-s", "4242"])
        m.commands.answer(["pgrep", "-s", "4242"], returncode=1)
    elif scenario == "started at another time":  # PID 4242 runs our server's command line, but started later
        seed_process(m.files, 4242, 999, SERVER)
    elif scenario == "ignores SIGTERM":
        seed_process(m.files, 4242, 777, SERVER)
        m.commands.answer(["pkill", "-TERM", "-s", "4242"])
        m.commands.answer(["pkill", "-KILL", "-s", "4242"])
        for _ in range(61):
            m.commands.answer(["pgrep", "-s", "4242"], "4242\n")
        m.commands.answer(["pgrep", "-s", "4242"], returncode=1)
    elif scenario == "survives SIGKILL":
        seed_process(m.files, 4242, 777, SERVER)
        m.commands.answer(["pkill", "-TERM", "-s", "4242"])
        m.commands.answer(["pkill", "-KILL", "-s", "4242"])
        m.commands.answer(["pgrep", "-s", "4242"], "4242\n", repeat=True)
    elif scenario == "stale with survivors":
        m.commands.answer(["pgrep", "-s", "4242"], "4300\n4301\n")
    elif scenario == "stale alone":
        m.commands.answer(["pgrep", "-s", "4242"], returncode=1)
    elif scenario == "reused pid":
        seed_process(m.files, 4242, 999, ["/usr/bin/other"])
    elif scenario == "PID file written directly":  # nothing at /proc/4242, and pgrep finds no session
        m.commands.answer(["pgrep", "-s", "4242"], returncode=1)
    elif scenario in ("no START field", "home spelled with //", "home spelled with /./", "marker spelled with //"):
        seed_process(m.files, 4242, 777, server_argv(scenario))  # found: the marker decides alone without START
        m.commands.answer(["pkill", "-TERM", "-s", "4242"])
        m.commands.answer(["pgrep", "-s", "4242"], returncode=1)
    elif scenario in ("our process, marker missing", "no START field, marker missing"):
        seed_process(m.files, 4242, 777, server_argv(scenario))  # /proc/4242 exists: no pgrep either way
    if scenario == "a folder at the PID file":
        m.files.add_dir(REAL_PID_FILE)
    elif scenario != "no pid file":
        m.files.write_text(REAL_PID_FILE, PID_FILE_TEXT.get(scenario, "4242 777\n"))
    try:
        m.processes.stop(REAL_PID_FILE, "TensorFold", MARKERS.get(scenario, TF_MARKER))
    except (SparkLlmError, OSError) as error:
        return outcome(m.console.lines, m.files, error)
    return outcome(m.console.lines, m.files, None)


def stop_on_fake_processes(scenario: Scenario, *, dry_run: bool) -> tuple[list[ConsoleLine], bool, str]:
    files, console = MemoryFiles(), FakeConsole()
    processes = FakeProcesses(files=files, console=console, dry_run=dry_run)
    if scenario == "running":
        processes.running(REAL_PID_FILE, SERVER, pid=4242)
    elif scenario == "started at another time":
        processes.running(REAL_PID_FILE, SERVER, pid=4242, pid_file_start="777")  # the process started at 999
    elif scenario == "ignores SIGTERM":
        processes.running(REAL_PID_FILE, SERVER, pid=4242, ignores_term=True)
    elif scenario == "survives SIGKILL":
        processes.running(REAL_PID_FILE, SERVER, pid=4242, survives_kill=True)
    elif scenario == "stale with survivors":
        processes.stale(REAL_PID_FILE, pid=4242, session=[4300, 4301])
    elif scenario == "stale alone":
        processes.stale(REAL_PID_FILE, pid=4242)
    elif scenario == "reused pid":  # the PID file's START is not the process's: another process took the PID
        processes.running(REAL_PID_FILE, ["/usr/bin/other"], pid=4242, pid_file_start="777")
    elif scenario in (
        "home spelled with //",
        "home spelled with /./",
        "marker spelled with //",
        "our process, marker missing",
    ):
        processes.running(REAL_PID_FILE, server_argv(scenario), pid=4242)  # the fake writes the process's own START
    elif scenario in ("no START field", "no START field, marker missing"):
        # the fake's own PID file, then rewritten on the files without its START
        processes.running(REAL_PID_FILE, server_argv(scenario), pid=4242)
        files.write_text(REAL_PID_FILE, PID_FILE_TEXT[scenario])
    if scenario in ("PID file written directly", "garbage"):  # written on the files only: the fake never saw them
        files.add_file(REAL_PID_FILE, PID_FILE_TEXT.get(scenario, "4242 777\n"))
    elif scenario == "a folder at the PID file":
        files.add_dir(REAL_PID_FILE)
    try:
        processes.stop(REAL_PID_FILE, "TensorFold", MARKERS.get(scenario, TF_MARKER))
    except (SparkLlmError, OSError) as error:
        return outcome(console.lines, files, error)
    return outcome(console.lines, files, None)


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_fake_processes_stop_says_and_does_what_linux_processes_does(scenario: Scenario, dry_run: bool) -> None:
    real = stop_on_linux_processes(scenario, dry_run=dry_run)

    assert stop_on_fake_processes(scenario, dry_run=dry_run) == real


OURS_KEPT = (
    "SparkLlmError: TensorFold: PID 4242 is the process its PID file was written for, but its command line does not "
    f"name {TF_MARKER}: left running; stop it by hand"
)


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
def test_linux_processes_find_a_server_under_another_spelling_of_the_home(dry_run: bool) -> None:
    # A marker and a command line are compared with runs of `/` and `/./` parts collapsed in both, so a server the
    # oracle started with SPARK_LLM_HOME=/home/ada/spark-llm/ (or ./ in it) is the package's to stop, and the other
    # way round; one whose command line names the home another way still (a relative home) is kept, PID file and
    # all, and the stop fails, since its START says it is the server the file was written for (checkpoint 3, F1).
    stopping = (
        "(dry run: would stop TensorFold, pid 4242, and every process in its session)"
        if dry_run
        else "Stopping TensorFold"
    )
    for scenario in ("home spelled with //", "home spelled with /./", "marker spelled with //"):
        assert stop_on_linux_processes(scenario, dry_run=dry_run) == ([ConsoleLine("say", stopping)], dry_run, "")
    assert stop_on_linux_processes("our process, marker missing", dry_run=dry_run) == ([], True, OURS_KEPT)
    stale = (
        f"would remove the stale PID file {REAL_PID_FILE}"
        if dry_run
        else f"removing the stale PID file {REAL_PID_FILE}"
    )
    assert stop_on_linux_processes("no START field, marker missing", dry_run=dry_run) == (
        [ConsoleLine("say", f"TensorFold: not running ({'dry run: ' if dry_run else ''}{stale})")],
        dry_run,
        "",
    )


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "real run"])
def test_linux_processes_take_a_folder_at_the_pid_file_for_a_stale_one(dry_run: bool) -> None:
    # native_stop's `[ -s "$1" ]` is true for a folder: native_pid finds no PID in it, so the oracle says the PID file
    # is stale and its `rm -f` fails (checkpoint 3, F5); the package's Files.remove raises IsADirectoryError there.
    removing = "dry run: would remove" if dry_run else "removing"
    said = f"TensorFold: not running ({removing} the stale PID file {REAL_PID_FILE})"
    error = "" if dry_run else f"IsADirectoryError: [Errno 21] Is a directory: '{REAL_PID_FILE}'"

    assert stop_on_linux_processes("a folder at the PID file", dry_run=dry_run) == (
        [ConsoleLine("say", said)],
        True,
        error,
    )


# (the marker, the server's first argument, found): a marker and a command line are compared with runs of `/` and
# `/./` parts collapsed in both (checkpoint 3, F1); `..`, a hidden name and a relative path stay what they are.
SPELLINGS = [
    ("/srv/x/velogb10/velogb10/gb10_inference", "/srv/x//velogb10/velogb10/gb10_inference", True),  # home /srv/x/
    ("/srv/x//velogb10/velogb10/gb10_inference", "/srv/x/velogb10/velogb10/gb10_inference", True),  # the other way
    ("/srv/x/velogb10/velogb10/gb10_inference", "/srv///x/././/velogb10/velogb10/gb10_inference", True),
    ("/srv/./x/tensorfold/", "/srv/x/tensorfold/tensorfold-1.3.6-linux-aarch64/bin/tensorfold-native", True),
    ("/srv/x/tensorfold/", "/srv/x/./tensorfold/bin/tensorfold-native", True),
    ("/srv/x/tensorfold/", "/srv/y/../x/tensorfold/bin/tensorfold-native", False),
    ("/srv/x/tensorfold/", "srv/x/tensorfold/bin/tensorfold-native", False),  # a relative home
    ("/srv/x/tensorfold/", "/srv/x/.tensorfold/bin/tensorfold-native", False),  # a hidden name is not a `.` part
    ("/srv/x/tensorfold/", "/srv/x/tensorfold.d/bin", False),
    ("auth-proxy.py --listen", "/x//auth-proxy.py", True),  # the next argument is --listen
]


@pytest.mark.parametrize(("marker", "program", "found"), SPELLINGS)
def test_fake_processes_match_a_marker_spelled_as_linux_processes_does(marker: str, program: str, found: bool) -> None:
    m = machine(dry_run=False)
    seed_process(m.files, 4242, 777, [program, "--listen", "0.0.0.0:8000"])
    m.files.write_text(REAL_PID_FILE, "4242 777\n")
    fake = FakeProcesses(files=MemoryFiles())
    pid = fake.running(REAL_PID_FILE, [program, "--listen", "0.0.0.0:8000"])

    assert m.processes.pid_of(REAL_PID_FILE, marker) == (4242 if found else None)
    assert fake.pid_of(REAL_PID_FILE, marker) == (pid if found else None)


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


def test_fake_processes_a_pid_file_whose_start_differs_is_not_ours() -> None:
    # native_pid: `[ -z "$st" ] || [ "$st" = "$cur" ] || return 1`; an older PID file without a start time is judged
    # by the marker alone.
    files = MemoryFiles()
    processes = FakeProcesses(files=files)
    pid = processes.running(PID, [MARKER], pid=4242, pid_file_start="1")

    assert processes.alive(pid)
    assert processes.pid_of(PID, MARKER) is None
    files.write_text(PID, f"{pid}\n")
    assert processes.pid_of(PID, MARKER) == pid
    files.write_text(PID, f"{pid} {processes.start_of(pid)}\n")
    assert processes.pid_of(PID, MARKER) == pid


def test_fake_processes_a_process_that_survives_sigkill_fails_the_stop() -> None:
    console = FakeConsole()
    processes = FakeProcesses(files=MemoryFiles(), console=console)
    pid = processes.running(PID, [MARKER], pid=4242, survives_kill=True)

    with pytest.raises(SparkLlmError, match=r"^veloGB10 \(session 4242\) is still running after SIGKILL"):
        processes.stop(PID, "veloGB10", MARKER)

    assert console.texts("say") == ["Stopping veloGB10", "veloGB10 did not exit within 60 s; sending SIGKILL"]
    assert processes.alive(pid)
    assert processes.pid_files() == [PID]  # die comes before rm -f


def test_fake_processes_match_the_marker_after_the_launchs_own_env() -> None:
    # The server's /proc/PID/cmdline is the program `env` execs, not `env` and its options and assignments: a marker
    # found only in that part is not found, as on the machine.
    processes = FakeProcesses()
    argv = ["env", "-C", "/srv/velogb10", "-u", "X", "TF_CHUNK=8192", MARKER, "--server"]
    processes.launch(argv, cwd=None, env=Environment(), pid_file=PID, log=LOG)

    assert processes.pid_of(PID, MARKER) is not None
    assert processes.pid_of(PID, f"{MARKER} --server") is not None
    for marker in ("env -C", "/srv/velogb10", "TF_CHUNK=8192", "-u X"):
        assert processes.pid_of(PID, marker) is None, marker
    assert processes.launches[0].argv == argv  # what was launched is recorded as given
