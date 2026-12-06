"""Readiness and the key check (spark-llm.sh probe_host/public_host 1388-1389, chat_body/probe_body/noauth_status
1391-1398, auth_check 1402-1421, wait_ready 1423-1458).

The messages and the order of the probes are checked against the oracle's own functions, run in bash with their
side effects replaced (oracle_shell): kcurl, noauth_status, hostname and sleep record what they were asked and answer
from a plan, so both sides answer the same questions the same way."""

import secrets
from collections.abc import Callable
from pathlib import Path

import pytest

from spark_llm.core import serving
from spark_llm.core.serving import ROUTE, auth_check, lan_address, probe_host, public_host, wait_ready
from spark_llm.errors import CommandFailed, EngineExited, SparkLlmError
from tests.fakes import ConsoleLine
from tests.fakes.http import HiddenKey
from tests.unit.machine import HOME, Machine, machine, registry
from tests.unit.oracle_shell import oracle_calls, oracle_engines, run_bash

WRONG = "spark-llm-probe-wrong-key"
SERVED = "Qwen3.8-Flash-Next-Uncensored"
MODEL = "flashnext-abl"
KEY_FILE = HOME / ".api_key"

# The oracle's side effects, replaced. Functions with a `case` live here: bash 3.2 cannot parse one inside $(...).
PRELUDE = r"""
served(){ printf '%s' "$SERVED"; }
hostname(){ printf '%s\n' "$HOST_I"; }
api_key(){ printf 'k'; }
native_alive(){ case " $DEAD " in *" $1 "*) return 1;; esac; return 0; }
tail(){ printf '%s' "$TAIL"; }
vg_stop(){ say "Stopping veloGB10's key proxy"; say "Stopping veloGB10"; }
stop_all(){ say "(stop_all)"; }
record(){
  local a; printf '%s' "$1" >> "$CALLS"; shift
  for a in "$@"; do printf '\037%s' "$a" >> "$CALLS"; done; printf '\n' >> "$CALLS"
}
kn=0
kcurl(){   # answers from the plan KCURL (ok or fail per call), then KCURL_REST
  local plan r; kn=$((kn + 1)); record kcurl "$@"
  IFS=, read -ra plan <<<"$KCURL"; r=${plan[$((kn - 1))]:-$KCURL_REST}; [ "$r" = ok ]
}
t=0
sleep(){ record sleep "$1"; t=$((t + $1)); SECONDS=$t; }   # time passes only here, as with FakeClock
noauth_status(){
  record probe "$1" "$2"
  case "$2" in *"$BAD_ROUTE") printf '%s' "$BAD_CODE";; *) printf '%s' "$CODE";; esac
}
"""


def render(lines: list[ConsoleLine], error: str | None = None) -> str:
    """The package's console lines as the terminal shows them (say is bold; what a program wrote, as written),
    stdout and stderr in order, and the error line cli prints: what the oracle's call prints with 2>&1 (`$(...)`,
    so without its trailing newlines)."""
    text = ""
    for line in lines:
        if line.kind in ("out", "err"):
            text += line.text
        else:
            text += (f"\033[1m{line.text}\033[0m" if line.kind == "say" else line.text) + "\n"
    return (text + (f"error: {error}\n" if error is not None else "")).rstrip("\n")


def run_oracle(call: str, env: dict[str, str], tmp_path: Path) -> tuple[int, str, list[list[str]]]:
    """`call` after the oracle's definitions and PRELUDE: its status, its output (2>&1) and the recorded calls."""
    calls = tmp_path / "calls"
    calls.write_text("")
    defaults = {"SERVED": SERVED, "HOST_I": "192.0.2.10 10.0.0.5 ", "CODE": "401", "BAD_ROUTE": "/none", "BAD_CODE": ""}
    defaults |= {"KCURL": "", "KCURL_REST": "fail", "DEAD": "", "TAIL": "", "CALLS": str(calls)}
    [(status, output)] = oracle_calls([f"SECONDS=0; t=0; {call}"], env={**defaults, **env}, prelude=PRELUDE)
    records = [line.split("\x1f") for line in calls.read_text().splitlines()]
    return status, output, records


def probes_of(m: Machine) -> list[list[str]]:
    """The package's requests in the shape the oracle's recorded probes and kcurl calls have."""
    found = []
    for request in m.http.requests:
        if request.key is None or request.key == WRONG:
            found.append(["probe", "none" if request.key is None else "wrong", request.url])
        else:
            found.append(["kcurl", f"{request.timeout:g}", request.url, request.body or ""])
    return found


def oracle_shape(records: list[list[str]]) -> list[list[str]]:
    """The oracle's probes and kcurl calls (its sleeps dropped) as probes_of shows the package's."""
    found = []
    for record in records:
        if record[0] == "probe":
            found.append(record)
        elif record[0] == "kcurl":
            args = record[1:]
            timeout = args[args.index("--max-time") + 1]
            body = args[args.index("--data-raw") + 1] if "--data-raw" in args else ""
            found.append(["kcurl", timeout, args[-1], body])
    return found


# ---------------------------------------------------------------- hosts


def test_probe_host() -> None:
    assert probe_host("0.0.0.0") == "127.0.0.1"
    assert probe_host("127.0.0.1") == "127.0.0.1"
    assert probe_host("192.0.2.7") == "192.0.2.7"


@pytest.mark.parametrize(
    ("bind", "output", "status"),
    [("0.0.0.0", "192.0.2.10 10.0.0.5 \n", 0), ("0.0.0.0", "", 1), ("0.0.0.0", "  \t198.51.100.4\n", 0)],
)
def test_public_host_of_every_interface_is_the_first_address(bind: str, output: str, status: int) -> None:
    m = machine({"BIND": bind})
    m.commands.answer(["hostname", "-I"], stdout=output, returncode=status)
    [(_, oracle)] = oracle_calls(['hostname(){ printf "%s" "$OUT"; return "$RC"; }; public_host "$B"'],
                                 env={"OUT": output, "RC": str(status), "B": bind})  # fmt: skip

    assert public_host(m.ctx) == oracle


def test_public_host_leaves_hostnames_stderr_on_the_terminal() -> None:
    # `hostname -I | awk '{print $1}'` (spark-llm.sh 1389): its stdout is read, its stderr is not
    m = machine()
    m.commands.answer(["hostname", "-I"], stdout="192.0.2.10 \n", stderr="hostname: warning\n")

    assert public_host(m.ctx) == "192.0.2.10"
    assert m.commands.queries[0].show_stderr
    assert m.console.lines == [ConsoleLine("err", "hostname: warning\n")]


# The LAN address a benchmark's container reaches the server by (spark-llm.sh write_env 1735, aider-polyglot.sh host_ip
# 165): one helper for both callers, run here against the two lines both scripts hold, word for word.
LAN_LINES = """set -euo pipefail
ip(){ printf '%s' "$ROUTED"; return "$RRC"; }
hostname(){ printf '%s' "$HOSTS"; return "$HRC"; }
b=$(ip -4 route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \\([0-9.]*\\).*/\\1/p')
b=${b:-$(hostname -I | awk '{print $1}')}
printf '%s' "$b"
"""
ROUTED = "1.1.1.1 via 192.0.2.1 dev enP7s7 src 192.0.2.10 uid 1000 \n    cache \n"


@pytest.mark.parametrize(
    ("routed", "route_status", "hosts", "hosts_status"),
    [
        (ROUTED, 0, "", 0),
        ("1.1.1.1 dev lo\n", 0, "192.0.2.11 10.0.0.2\n192.0.2.12\n", 0),  # no src: hostname -I's first words
        ("1.1.1.1 src 10.1.1.1 src 10.2.2.2 x\nsrc 9.9.9.9\n", 0, "", 0),  # sed's last ` src ` of each line
        ("", 2, "192.0.2.11\n", 0),  # ip fails: set -e and pipefail end the run with its status
        ("1.1.1.1 dev lo\n", 0, "", 4),  # hostname fails: the same
        ("1.1.1.1 dev lo\n", 0, "\n", 0),  # nothing at all
    ],
)
def test_lan_address_is_the_oracles(routed: str, route_status: int, hosts: str, hosts_status: int) -> None:
    oracle = run_bash(LAN_LINES, {"ROUTED": routed, "RRC": str(route_status), "HOSTS": hosts, "HRC": str(hosts_status)})
    m = machine()
    m.commands.answer(ROUTE, routed, returncode=route_status)
    m.commands.answer(["hostname", "-I"], hosts, returncode=hosts_status)

    if oracle.returncode != 0:
        with pytest.raises(CommandFailed) as failed:
            lan_address(m.ctx)
        assert (failed.value.returncode, failed.value.shown) == (oracle.returncode, True)
        return
    assert lan_address(m.ctx) == oracle.stdout
    assert [q.show_stderr for q in m.commands.queries] == [False, True][: len(m.commands.queries)]


def test_public_host_of_one_address_is_that_address() -> None:
    m = machine({"BIND": "127.0.0.1"})

    assert public_host(m.ctx) == "127.0.0.1"
    assert m.commands.queries == []


# ---------------------------------------------------------------- auth_check


def must_refuse(engine: str) -> list[str]:
    return list(registry().engines[engine].must_refuse_extra)


@pytest.mark.parametrize("engine", oracle_engines())
def test_auth_check_route_lists_match_oracle(engine: str, tmp_path: Path) -> None:
    m = machine()
    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for key in (None, WRONG):
            m.http.answer("POST", f"http://h:1{route}", 401, key=key)

    auth_check(m.ctx, served=SERVED, engine_name=engine, must_refuse=must_refuse(engine), base_url="http://h:1",
               on_fail=lambda: pytest.fail("on_fail ran"))  # fmt: skip
    status, output, records = run_oracle(f"auth_check {engine} {MODEL} http://h:1", {}, tmp_path)

    assert status == 0
    assert probes_of(m) == oracle_shape(records)  # the same routes, the same order, none then wrong
    assert render(m.console.lines) == output
    if engine in ("vllm", "vllm-flash", "vllm-myllmbox"):
        assert must_refuse(engine) == ["/invocations"]
        assert "/invocations and other inference paths" in output
    bodies = {request.body for request in m.http.requests}
    assert bodies == {serving.probe_body(SERVED)}
    assert {request.timeout for request in m.http.requests} == {60}


def test_probe_and_chat_bodies_are_the_oracles() -> None:
    answers = oracle_calls([f"probe_body {SERVED}", f"chat_body {SERVED}"])

    assert answers == [(0, serving.probe_body(SERVED)), (0, serving.chat_body(SERVED))]


@pytest.mark.parametrize(
    ("engine", "bad_route", "bad_code"),
    [
        ("velogb10", "/v1/chat/completions", "200"),
        ("vllm", "/invocations", "404"),  # a must route that is not there: refused only by 401/403
        ("sglang", "/v1/embeddings", "500"),
        ("llamacpp", "/completion", "000"),  # no answer at all
        ("tensorfold", "/invocations", "405"),  # a may route may be missing: fine
    ],
)
def test_auth_check_fails_on_200_and_calls_on_fail(engine: str, bad_route: str, bad_code: str, tmp_path: Path) -> None:
    m = machine()
    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for key in (None, WRONG):
            code = int(bad_code) if route == bad_route else 401
            m.http.answer("POST", f"http://h:1{route}", code, key=key)
    stopped: list[str] = []

    def on_fail() -> None:
        stopped.append("stop_all")
        m.console.say("(stop_all)")

    error = None
    try:
        auth_check(m.ctx, served=SERVED, engine_name=engine, must_refuse=must_refuse(engine), base_url="http://h:1",
                   on_fail=on_fail)  # fmt: skip
    except SparkLlmError as raised:
        error = str(raised)
    status, output, records = run_oracle(
        f"auth_check {engine} {MODEL} http://h:1", {"BAD_ROUTE": bad_route, "BAD_CODE": bad_code}, tmp_path
    )

    assert render(m.console.lines, error) == output
    assert probes_of(m) == oracle_shape(records)
    assert (status != 0) == (error is not None) == (stopped == ["stop_all"])
    if error is not None:
        assert error == f"stopped the {engine} server: it served requests without a valid key"
        assert m.console.texts("warn")[-1].startswith(f"error: the {engine} server did not refuse")


# ---------------------------------------------------------------- wait_ready


def ready(m: Machine, *, models: int = 200, chat: int = 200, incomplete: bool = False, times: int = 1) -> None:
    """Script one round of the readiness probes with the key m's ApiKey made."""
    key = m.files.read_text(KEY_FILE).split()[0]
    for _ in range(times):
        m.http.answer("GET", "http://127.0.0.1:8000/v1/models", models, key=key)
        if models < 400:
            m.http.answer("POST", "http://127.0.0.1:8000/v1/chat/completions", chat, key=key, incomplete=incomplete)


def refuse_everything(m: Machine) -> None:
    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for key in (None, WRONG):
            m.http.answer("POST", f"http://127.0.0.1:8000{route}", 401, key=key)


def keyed_machine(env: dict[str, str] | None = None) -> Machine:
    m = machine(env)
    m.files.add_file(KEY_FILE, f"sk-local-{secrets.token_hex(16)}\n", mode=0o600)
    return m


def wait(
    m: Machine,
    check_alive: Callable[[], None] = lambda: None,
    on_fail: Callable[[], None] | None = None,
    engine: str = "velogb10",
    **kwargs: float,
) -> str | None:
    """Run wait_ready; the error it ended with, if any."""
    stop = on_fail or (lambda: pytest.fail("on_fail ran"))
    try:
        wait_ready(m.ctx, model=MODEL, served=SERVED, engine_name=engine, must_refuse=must_refuse(engine),
                   check_alive=check_alive, on_fail=stop, **kwargs)  # fmt: skip
    except SparkLlmError as raised:
        return str(raised)
    return None


def test_wait_ready_waits_for_models_then_a_completion_then_checks_the_key(tmp_path: Path) -> None:
    m = keyed_machine()
    m.commands.answer(["hostname", "-I"], stdout="192.0.2.10 10.0.0.5 \n")
    key = m.files.read_text(KEY_FILE).split()[0]
    m.http.answer("GET", "http://127.0.0.1:8000/v1/models", 0, key=key)  # not listening yet
    ready(m, models=503)  # listening, not serving
    ready(m, chat=500)  # lists its models before the engine has loaded
    ready(m)
    refuse_everything(m)

    error = wait(m)
    status, output, records = run_oracle(f"wait_ready velogb10 {MODEL} llm-x", {"KCURL": "fail,fail,ok,fail,ok,ok"},
                                         tmp_path)  # fmt: skip

    assert (error, status) == (None, 0)
    assert render(m.console.lines) == output
    assert m.console.texts("say")[-1] == f"Ready: http://192.0.2.10:8000/v1  (model: {SERVED}, engine: velogb10)"
    assert probes_of(m) == oracle_shape(records)
    assert m.clock.sleeps == [float(r[1]) for r in records if r[0] == "sleep"] == [10, 10, 10]
    assert m.http.unused() == []


@pytest.mark.parametrize(
    ("models", "chat", "incomplete", "is_ready"),
    [
        (200, 200, False, True),
        (302, 301, False, True),  # curl -f without -L: a redirect is a success, and is not followed
        (399, 204, False, True),
        (200, 200, True, False),  # the body was cut short: curl fails (18, 28 or 56)
        (400, 200, False, False),
        (200, 404, False, False),
        (200, 0, False, False),  # no answer at all
    ],
)
def test_wait_ready_follows_curl_fail(models: int, chat: int, incomplete: bool, is_ready: bool) -> None:
    m = keyed_machine({"BIND": "127.0.0.1"})
    ready(m, models=models, chat=chat, incomplete=incomplete)
    if is_ready:
        refuse_everything(m)
    else:
        key = m.files.read_text(KEY_FILE).split()[0]
        m.http.answer("GET", "http://127.0.0.1:8000/v1/models", 0, key=key, repeat=True)

    error = wait(m)

    assert (error is None) == is_ready
    if is_ready:
        assert m.console.texts("say")[-1] == f"Ready: http://127.0.0.1:8000/v1  (model: {SERVED}, engine: velogb10)"
    else:
        assert m.clock.sleeps[0] == 10


def test_wait_ready_probes_with_the_key_in_the_key_file() -> None:
    m = keyed_machine({"BIND": "127.0.0.1", "PORT": "8123"})
    key = m.files.read_text(KEY_FILE).split()[0]
    m.http.answer("GET", "http://127.0.0.1:8123/v1/models", 200, key=key)
    m.http.answer("POST", "http://127.0.0.1:8123/v1/chat/completions", 200, key=key)
    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for probe in (None, WRONG):
            m.http.answer("POST", f"http://127.0.0.1:8123{route}", 403, key=probe)

    assert wait(m) is None
    models, chat = m.http.requests[:2]
    sent = [(models.method, models.timeout, models.key), (chat.method, chat.timeout, chat.key, chat.body)]
    assert sent == [("GET", 5, HiddenKey(key)), ("POST", 600, HiddenKey(key), serving.chat_body(SERVED))]


def test_wait_ready_times_out(tmp_path: Path) -> None:
    m = keyed_machine({"BIND": "127.0.0.1"})
    key = m.files.read_text(KEY_FILE).split()[0]
    m.http.answer("GET", "http://127.0.0.1:8000/v1/models", 0, key=key, repeat=True)

    error = wait(m)
    status, output, records = run_oracle(f"wait_ready velogb10 {MODEL} llm-x", {"BIND": "127.0.0.1"}, tmp_path)

    assert error == f"timed out waiting for {MODEL} on velogb10"
    assert render(m.console.lines, error) == output
    assert status == 1
    assert m.clock.sleeps == [10] * 180 == [float(r[1]) for r in records if r[0] == "sleep"]
    assert m.clock.monotonic() == 1800


def test_wait_ready_timeout_and_poll_are_settable() -> None:
    m = keyed_machine({"BIND": "127.0.0.1"})
    key = m.files.read_text(KEY_FILE).split()[0]
    m.http.answer("GET", "http://127.0.0.1:8000/v1/models", 0, key=key, repeat=True)

    assert wait(m, timeout_s=30, poll_s=4) == f"timed out waiting for {MODEL} on velogb10"
    assert m.clock.sleeps == [4] * 8


LOG = HOME / "logs" / f"velogb10-{MODEL}.log"


def test_show_log_tail_runs_tail_with_its_output_on_the_terminal() -> None:
    # `tail -40 "$BASE/logs/velogb10-$m.log"` (spark-llm.sh 1433): the program itself prints the end of the log, so it
    # comes out exactly as tail prints it (a last line without a newline stays without one, bytes that are not UTF-8
    # stay as they are) and a missing log gets tail's own message on stderr.
    m = machine()
    m.commands.answer(["tail", "-40", str(LOG)], "loading\nCUDA error")
    m.commands.answer(["tail", "-20", str(LOG)], stderr=f"tail: cannot open '{LOG}' for reading: No such file or "
                      "directory\n", returncode=1)  # fmt: skip

    serving.show_log_tail(m.ctx, LOG, 40)
    serving.show_log_tail(m.ctx, LOG, 20)

    assert [(call.argv, call.show_stdout, call.show_stderr) for call in m.commands.queries] == [
        (["tail", "-40", str(LOG)], True, True),
        (["tail", "-20", str(LOG)], True, True),
    ]
    assert m.console.lines == [
        ConsoleLine("out", "loading\nCUDA error"),
        ConsoleLine("err", f"tail: cannot open '{LOG}' for reading: No such file or directory\n"),
    ]


@pytest.mark.parametrize("tail", ["loading weights\nCUDA error: out of memory\n", "loading\nno newline at the end"])
def test_exited_engine_prints_tail_before_cleanup(tmp_path: Path, tail: str) -> None:
    m = keyed_machine({"BIND": "127.0.0.1"})
    m.commands.answer(["tail", "-40", str(LOG)], tail)
    cleanups: list[str] = []

    def cleanup() -> None:
        cleanups.append("vg_stop")
        m.console.say("Stopping veloGB10's key proxy")
        m.console.say("Stopping veloGB10")

    def check_alive() -> None:
        raise EngineExited("veloGB10 exited", lambda: serving.show_log_tail(m.ctx, LOG, 40), cleanup)

    error = wait(m, check_alive)
    status, output, _ = run_oracle(
        f'DEAD="$VG_PID"; wait_ready velogb10 {MODEL} llm-x', {"BIND": "127.0.0.1", "TAIL": tail}, tmp_path
    )

    assert error == "veloGB10 exited"
    assert render(m.console.lines, error) == output  # the tail as tail prints it, the cleanup's lines, the error
    assert m.console.lines[1:] == [
        ConsoleLine("out", tail),
        ConsoleLine("say", "Stopping veloGB10's key proxy"),
        ConsoleLine("say", "Stopping veloGB10"),
    ]
    assert cleanups == ["vg_stop"]
    assert status == 1
    assert m.http.requests == []  # liveness comes first in each round


def test_exited_engine_without_cleanup_or_tail() -> None:
    m = keyed_machine({"BIND": "127.0.0.1"})

    def check_alive() -> None:
        raise EngineExited("container llm-x exited")

    assert wait(m, check_alive) == "container llm-x exited"
    assert m.console.lines == [ConsoleLine("say", serving.WAITING)]


def test_exited_engine_found_on_a_later_round() -> None:
    m = keyed_machine({"BIND": "127.0.0.1"})
    key = m.files.read_text(KEY_FILE).split()[0]
    m.http.answer("GET", "http://127.0.0.1:8000/v1/models", 0, key=key, repeat=True)
    rounds: list[int] = []

    def check_alive() -> None:
        rounds.append(1)
        if len(rounds) == 3:
            raise EngineExited("auth-proxy.py exited", lambda: m.console.program_output("out", "Traceback\n"))

    assert wait(m, check_alive) == "auth-proxy.py exited"
    assert m.clock.sleeps == [10, 10]
    assert m.console.lines[-1] == ConsoleLine("out", "Traceback\n")


def test_wait_ready_lets_other_errors_of_check_alive_through() -> None:
    m = keyed_machine({"BIND": "127.0.0.1"})

    def check_alive() -> None:
        raise SparkLlmError("docker: cannot connect")

    assert wait(m, check_alive) == "docker: cannot connect"


def test_wait_ready_stops_the_server_when_the_key_check_fails() -> None:
    m = keyed_machine({"BIND": "127.0.0.1"})
    ready(m)
    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for key in (None, WRONG):
            m.http.answer("POST", f"http://127.0.0.1:8000{route}", 200, key=key)
    stopped: list[str] = []

    error = wait(m, on_fail=lambda: stopped.append("stop_all"))

    assert error == "stopped the velogb10 server: it served requests without a valid key"
    assert stopped == ["stop_all"]
    assert not any(text.startswith("Ready:") for text in m.console.texts("say"))


def test_wait_ready_under_dry_run_reads_no_key() -> None:
    m = machine({"BIND": "127.0.0.1"}, dry_run=True)

    with pytest.raises(SparkLlmError, match="internal: ensure_key under --dry-run"):
        wait_ready(m.ctx, model=MODEL, served=SERVED, engine_name="velogb10", must_refuse=[],
                   check_alive=lambda: None, on_fail=lambda: None)  # fmt: skip
    assert m.http.requests == []
