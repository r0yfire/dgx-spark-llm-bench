"""KeyProxySidecar: the key proxy in front of a server with no usable key option (spark-llm.sh kp_start 911-915,
port_free_or_die 916-920, its liveness, stop and log tail in wait_ready and vg_stop/sg_stop_proxy)."""

import hashlib
import secrets
from pathlib import Path

import pytest

from spark_llm.core.allowlists import native_env
from spark_llm.core.engine import Identity
from spark_llm.core.proxy import SCRIPT, KeyProxySidecar
from spark_llm.core.pythons import PACKAGE_BIN
from spark_llm.errors import EngineExited, SparkLlmError
from tests.fakes import ConsoleLine, StopCall
from tests.parity import materialize, trace
from tests.unit.machine import HOME, Machine, machine
from tests.unit.oracle_shell import ORACLE

PID_FILE = HOME / ".velogb10-proxy.pid"
LOG = HOME / "logs" / "velogb10-proxy.log"


def sidecar(env: dict[str, str] | None = None, *, dry_run: bool = False) -> tuple[KeyProxySidecar, Machine]:
    m = machine(env, dry_run=dry_run)
    return KeyProxySidecar(m.ctx, pid_name=".velogb10-proxy.pid", log_name="velogb10-proxy.log", upstream_port=8011), m


def test_proxy_argv_isolated_unbuffered() -> None:
    env = {"PATH": "/usr/bin:/bin", "PORT": "8010", "BIND": "127.0.0.1", "HF_TOKEN": secrets.token_hex(8), "LANG": "C"}
    proxy, m = sidecar(env)

    proxy.start()

    [launch] = m.processes.launches
    # kp_start: native_launch "$1" "$2" python3 -I -u "$(vg_proxy)" --listen "$BIND:$PORT" --upstream
    #   "http://127.0.0.1:$3" --key-file "$KEYFILE"
    assert launch.argv == [
        "python3", "-I", "-u", str(SCRIPT), "--listen", "127.0.0.1:8010",
        "--upstream", "http://127.0.0.1:8011", "--key-file", str(HOME / ".api_key"),
    ]  # fmt: skip
    assert (launch.pid_file, launch.log, launch.cwd) == (PID_FILE, LOG, None)
    assert launch.env == native_env(m.ctx.settings.env)  # scrub_env: the key only through its file
    assert launch.env.names() == ["HOME", "LANG", "PATH"]  # no HF_TOKEN, PORT, BIND or SPARK_LLM_HOME
    assert proxy.alive()


def test_proxy_argv_keeps_the_upstream_port_as_given() -> None:
    m = machine({"PATH": "/usr/bin"})
    proxy = KeyProxySidecar(m.ctx, pid_name=".sglang-proxy.pid", log_name="sglang-proxy.log", upstream_port="08012")

    proxy.start()

    [launch] = m.processes.launches
    assert launch.argv[4:8] == ["--listen", "0.0.0.0:8000", "--upstream", "http://127.0.0.1:08012"]
    assert (launch.pid_file, launch.log) == (HOME / ".sglang-proxy.pid", HOME / "logs" / "sglang-proxy.log")


def test_proxy_runs_on_the_python3_outside_the_package_environment() -> None:
    if PACKAGE_BIN is None:
        pytest.skip("the tests run outside a virtual environment")
    proxy, m = sidecar({"PATH": f"{PACKAGE_BIN}:/usr/bin:/bin"})

    proxy.start()

    [launch] = m.processes.launches
    assert launch.argv[0] == "python3"
    assert launch.env.as_dict()["PATH"] == "/usr/bin:/bin"


def test_proxy_marker_is_the_oracles() -> None:
    assert KeyProxySidecar.MARKER == "auth-proxy.py --listen"  # VG_PROXY_MARK, spark-llm.sh 785


def test_proxy_alive_and_stop() -> None:
    proxy, m = sidecar({"PATH": "/usr/bin"})
    proxy.start()

    proxy.stop("veloGB10's key proxy")

    assert not proxy.alive()
    assert m.processes.stops == [StopCall(PID_FILE, "veloGB10's key proxy", "auth-proxy.py --listen")]
    assert m.console.lines == [ConsoleLine("say", "Stopping veloGB10's key proxy")]


def test_proxy_not_alive_when_the_pid_file_names_another_program() -> None:
    proxy, m = sidecar()
    m.processes.running(PID_FILE, ["python3", "-m", "http.server"])

    assert not proxy.alive()


def test_proxy_alive_for_one_the_bash_tool_started() -> None:
    proxy, m = sidecar()
    m.processes.running(PID_FILE, ["python3", "-I", "-u", "/srv/repo/auth-proxy.py", "--listen", "0.0.0.0:8000"])

    assert proxy.alive()


def test_proxy_show_log_tail_is_tail_itself_on_the_terminal() -> None:
    # `tail -20 "$BASE/logs/velogb10-proxy.log"` (spark-llm.sh 1434): tail prints it, exactly as it prints it, and
    # says so itself when the log is missing (serving.show_log_tail)
    proxy, m = sidecar()
    m.commands.answer(["tail", "-20", str(LOG)], "a\nb", stderr="")
    m.commands.answer(["tail", "-20", str(LOG)], stderr=f"tail: cannot open '{LOG}' for reading: No such file or "
                      "directory\n", returncode=1)  # fmt: skip

    proxy.show_log_tail(20)
    proxy.show_log_tail(20)

    assert [(c.argv, c.show_stdout, c.show_stderr) for c in m.commands.queries] == [
        (["tail", "-20", str(LOG)], True, True)
    ] * 2
    assert m.console.lines == [
        ConsoleLine("out", "a\nb"),
        ConsoleLine("err", f"tail: cannot open '{LOG}' for reading: No such file or directory\n"),
    ]


def test_proxy_check_alive_is_the_proxy_half_of_either_gone() -> None:
    # wait_ready for a server behind the proxy (spark-llm.sh 1434, 1443-1444): `native_alive <proxy pid file>
    # "$VG_PROXY_MARK" || { tail -20 <proxy log>; <stop both>; die "auth-proxy.py exited"; }`. The check shows and
    # stops nothing itself: the tail is the EngineExited's, and the cleanup is the engine's (both halves stopped)
    proxy, m = sidecar({"PATH": "/usr/bin"})
    proxy.start()
    stopped: list[str] = []

    proxy.check_alive(lambda: stopped.append("both"))
    m.processes.exit(PID_FILE)
    with pytest.raises(EngineExited) as raised:
        proxy.check_alive(lambda: stopped.append("both"))
    assert (raised.value.message, m.commands.queries, m.console.lines, stopped) == ("auth-proxy.py exited", [], [], [])
    assert raised.value.show_tail is not None and raised.value.cleanup is not None
    m.commands.answer(["tail", "-20", str(LOG)], "the end\n")
    raised.value.show_tail()
    raised.value.cleanup()

    assert m.console.lines == [ConsoleLine("out", "the end\n")]
    assert stopped == ["both"] and m.processes.stops == []


def test_proxy_script_and_its_sha256() -> None:
    proxy, m = sidecar()
    m.files.add_file(SCRIPT, (ORACLE / "auth-proxy.py").read_bytes())

    assert proxy.script() == SCRIPT
    assert SCRIPT.name == "auth-proxy.py"  # the marker needs this name
    assert proxy.sha256() == hashlib.sha256((ORACLE / "auth-proxy.py").read_bytes()).hexdigest()


def test_proxy_start_under_dry_run_launches_nothing() -> None:
    proxy, m = sidecar(dry_run=True)

    with pytest.raises(SparkLlmError, match="internal: launching python3 under --dry-run"):
        proxy.start()
    assert m.processes.launches == []


def test_ensure_port_free_returns_at_once_for_a_free_port() -> None:
    proxy, m = sidecar()

    proxy.ensure_port_free(8001, "veloGB10's own port")

    assert m.clock.sleeps == []


def test_ensure_port_free_waits_up_to_10_s_then_fails_as_port_free_or_die() -> None:
    proxy, m = sidecar()
    m.processes.listening.add("8001")

    with pytest.raises(SparkLlmError, match=r"^port 8001 \(veloGB10's own port\) is in use by another program "):
        proxy.ensure_port_free(8001, "veloGB10's own port")
    assert m.clock.sleeps == [1] * 10


def test_ensure_port_free_message_is_the_oracles() -> None:
    proxy, m = sidecar()
    m.processes.listening.add("8001")

    with pytest.raises(SparkLlmError) as raised:
        proxy.ensure_port_free("8001", "veloGB10's own port")
    assert str(raised.value) == "port 8001 (veloGB10's own port) is in use by another program (ss -ltnp)"


def test_ensure_port_free_returns_once_the_port_is_freed() -> None:
    proxy, m = sidecar()
    m.processes.listening.add("8001")
    real_sleep = m.clock.sleep

    def sleep(seconds: float) -> None:
        real_sleep(seconds)
        if len(m.clock.sleeps) == 3:
            m.processes.listening.discard("8001")

    m.clock.sleep = sleep
    proxy.ensure_port_free("8001", "veloGB10's own port")

    assert m.clock.sleeps == [1, 1, 1]


def test_parity_normalizes_the_package_copy_to_the_oracles_path(tmp_path: Path) -> None:
    # The oracle's kp_start names {REPO}/auth-proxy.py (beside spark-llm.sh); the package names its own copy. The
    # parity harness shows both as {REPO}/auth-proxy.py (carry-forward from Task 7, concern 3).
    oracle_side = materialize.Side(tmp_path / "bash")
    package_side = materialize.Side(tmp_path / "package", repo=Path("/somewhere/else"))
    argv = f"python3 -I -u {SCRIPT} --listen 0.0.0.0:8000"

    assert trace.Tokens.of(package_side).normalize(argv) == "python3 -I -u {REPO}/auth-proxy.py --listen 0.0.0.0:8000"
    oracle_argv = f"python3 -I -u {oracle_side.repo / 'auth-proxy.py'} --listen 0.0.0.0:8000"
    assert trace.Tokens.of(oracle_side).normalize(oracle_argv) == trace.Tokens.of(package_side).normalize(argv)


@pytest.mark.parametrize("state", ["there", "empty", "absent"])
def test_proxy_missing_is_missing_fors_item(state: str) -> None:
    # missing_for 1335 (velogb10) and 1352 (sglang), the same line (engine map S1): `[ -s "$(vg_proxy)" ] || echo
    # "auth-proxy.py (beside this script: $(vg_proxy))"`
    proxy, m = sidecar()
    if state != "absent":
        m.files.add_file(SCRIPT, b"" if state == "empty" else (ORACLE / "auth-proxy.py").read_bytes())
    item = '[ -s "$(vg_proxy)" ] || echo "auth-proxy.py (beside this script: $(vg_proxy))"'
    lines = (ORACLE / "spark-llm.sh").read_text().splitlines()
    assert [line.strip().removesuffix(" ;;") for line in lines if 'echo "auth-proxy.py' in line] == [item, item]
    assert proxy.missing() == ([] if state == "there" else [f"auth-proxy.py (beside this script: {SCRIPT})"])


def test_proxy_identity_is_its_pid_file_the_marker_and_the_label() -> None:
    # the PID file the proxy's native_launch writes, VG_PROXY_MARK, and the name native_stop and native_status say
    proxy, _ = sidecar()

    label = "veloGB10's key proxy"
    assert proxy.identity(label) == Identity(PID_FILE, "auth-proxy.py --listen", label)
