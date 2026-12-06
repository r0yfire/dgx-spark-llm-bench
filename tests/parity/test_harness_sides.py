"""The two sides of the harness against each other: the package side's recording adapters must produce the records the
oracle side's stubs and overrides produce for the same call (each pair driven by both producers' real output), both
sides must keep everything inside the case folder, and a fault in the harness's own code must fail the case, never
pass for a parity difference. Like test_harness.py, these need the Spark (tools/gate.sh --spark).
"""

from collections.abc import Callable
from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.adapters import LinuxProcesses, SubprocessCommands, SystemClock, TerminalConsole
from spark_llm.core.allowlists import native_env
from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed
from spark_llm.ports import HttpHead, HttpResponse, Quiet
from spark_llm.settings import Settings
from tests.parity import cases, harness, materialize, package_runner, trace
from tests.parity.stubs import helpers

IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda13"
TF_DIR = "{BASE}/tensorfold"
TARBALL = "tensorfold-1.3.6-linux-aarch64.tar.gz"
PIN = "7f9790480e0a0f4baef73eaf0a5168ffee6d0ddb0e8f11102908f7894d14eb32"
CHAT = '{"model":"x","messages":[{"role":"user","content":"ping"}],"max_tokens":1}'
PROBE = (
    '{"model":"x","messages":[{"role":"user","content":"ping"}],"prompt":"ping","input":"ping","max_tokens":1,'
    '"n_predict":1}'
)
URL = "http://127.0.0.1:8000"

type Body = Callable[[cli.Ports, Settings, materialize.Side], None]


def oracle(script: str, tmp_path: Path, *, locale: str = "en_US.UTF-8") -> trace.Result:
    """`script` run in the oracle's shell (its functions defined, its overrides in place) on `installed`."""
    case = cases.Case(scenario="installed", action="eval", args=(script,), locale=locale)
    return harness.run_bash(case, tmp_path / "oracle").check()


def package(
    body: Body, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, locale: str = "en_US.UTF-8"
) -> trace.Result:
    """`body` given the package side's ports, as a command of the package would get them, on `installed`."""

    def main(argv: list[str], *, env: dict[str, str], ports: cli.PortsFactory) -> int:
        settings = Settings.from_env(env, yes=False, dry_run=False)
        side = materialize.Side(settings.home.parent, settings.home.name, package_runner.PACKAGE_REPO)
        body(ports(settings), settings, side)
        return 0

    monkeypatch.setattr(package_runner, "_main", main)
    case = cases.Case(scenario="installed", action="list", locale=locale)
    return package_runner.run(case, tmp_path / "pkg").check()


def key_of(settings: Settings) -> str:
    return (settings.home / ".api_key").read_text().split()[0]


# ---------------------------------------------------------------- the same call, the same record


def test_http_records_agree_between_the_curl_stub_and_world_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bash = oracle(
        f"kcurl -fs --max-time 5 -o /dev/null {URL}/v1/models\n"
        f"noauth_status wrong {URL}/v1/chat/completions '{PROBE}' >/dev/null\n"
        f"kcurl -fs --max-time 600 -o /dev/null -H 'Content-Type: application/json' --data-raw '{CHAT}' "
        f"{URL}/v1/chat/completions\n"
        f"noauth_status none {URL}/invocations '{PROBE}' >/dev/null\n",
        tmp_path,
    )

    def body(ports: cli.Ports, settings: Settings, side: materialize.Side) -> None:
        key = key_of(settings)
        models = ports.http.get(f"{URL}/v1/models", key=key, timeout=5)  # in a name: a failure shows no key
        assert models.status == 200
        assert ports.http.post_json(f"{URL}/v1/chat/completions", PROBE, key="spark-llm-probe-wrong-key",
                                    timeout=60).status == 401  # fmt: skip
        chat = ports.http.post_json(f"{URL}/v1/chat/completions", CHAT, key=key, timeout=600)
        assert chat.status == 200
        assert ports.http.post_json(f"{URL}/invocations", PROBE, timeout=60).status == 401

    pkg = package(body, tmp_path, monkeypatch)

    assert len(bash.records) == 4
    assert pkg.records == bash.records


def test_a_head_request_is_recorded_as_a_get_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # pins check's manifest HEAD (ruling R25-6): WorldHttp records it as it records a GET; no case asks one, so the
    # world has no answer for it (status 0, an unanswered call); a bearer value in headers is refused as the port says
    url = f"{URL}/v2/x/manifests/1"
    found: list[object] = []

    def body(ports: cli.Ports, settings: Settings, side: materialize.Side) -> None:
        found.append(ports.http.head(url, key="spark-llm-probe-wrong-key", headers={"Accept": "a/b"}, timeout=5))
        with pytest.raises(ValueError, match="key"):
            ports.http.head(url, headers={"Authorization": "Bearer x"}, timeout=5)
        found.append(ports.http.get(url, key="spark-llm-probe-wrong-key", timeout=5))

    pkg = package(body, tmp_path, monkeypatch)

    assert found == [HttpHead(0, {}), HttpResponse(0, "")]
    head, get = pkg.records
    assert head == {**get, "method": "HEAD"}
    assert [error.split(" (")[0] for error in pkg.errors] == [f"no world answer for http HEAD {url}",
                                                             f"no world answer for http GET {url}"]  # fmt: skip


def test_sleep_records_agree_between_the_sleep_stub_and_the_world_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bash = oracle("sleep 10; sleep 1", tmp_path)

    def body(ports: cli.Ports, settings: Settings, side: materialize.Side) -> None:
        ports.clock.sleep(10)
        ports.clock.sleep(1.0)

    pkg = package(body, tmp_path, monkeypatch)

    assert bash.records == [{"kind": "sleep", "seconds": "10"}, {"kind": "sleep", "seconds": "1"}]
    assert pkg.records == bash.records


@pytest.mark.parametrize("locale", ["en_US.UTF-8", "C"])
def test_launch_records_agree_between_native_launch_and_recording_processes(
    locale: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = "env -C {BASE}/velogb10/velogb10 {BASE}/velogb10/velogb10/gb10_inference --server --port 8001"
    bash = oracle(
        "cd {BASE}/velogb10/velogb10 && "
        f"STRATA_API_KEY=$(api_key) native_launch {{BASE}}/.velogb10.pid {{BASE}}/logs/velogb10-x.log {argv}",
        tmp_path,
        locale=locale,
    )

    def body(ports: cli.Ports, settings: Settings, side: materialize.Side) -> None:
        env = native_env(settings.env, STRATA_API_KEY=key_of(settings))
        ports.processes.launch(
            [side.resolve(arg) for arg in argv.split()],
            cwd=side.base / "velogb10/velogb10",
            env=env,
            pid_file=side.base / ".velogb10.pid",
            log=side.base / "logs/velogb10-x.log",
        )

    pkg = package(body, tmp_path, monkeypatch, locale=locale)

    assert [r["kind"] for r in bash.records] == ["launch"]
    assert "LC_CTYPE" not in bash.records[0]["env"]  # what the server gets, not what Python adds to itself
    assert bash.records[0]["env_values"]["STRATA_API_KEY"] == "{KEY}"
    assert pkg.records == bash.records
    assert pkg.tree == bash.tree  # the PID file and the truncated log


def test_exec_records_agree_between_the_oracles_calls_and_subprocess_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bash = oracle(
        f"x=$(docker image inspect -f '{{{{.Id}}}}' {IMAGE} 2>/dev/null)\n"
        f"run docker pull {IMAGE}\n"
        "run -q docker rm -f llm-cybertiel\n"
        f"y=$( cd {TF_DIR} && printf '%s  %s\\n' {PIN} {TARBALL} | sha256sum -c --quiet - 2>&1 )\n"
        "docker build -t img:x {BASE}/blazux > {BASE}/logs/build.log 2>&1\n",
        tmp_path,
    )

    def body(ports: cli.Ports, settings: Settings, side: materialize.Side) -> None:
        ports.commands.query(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE])
        ports.commands.run(["docker", "pull", IMAGE])
        ports.commands.run(["docker", "rm", "-f", "llm-cybertiel"], quiet=Quiet.STDOUT)
        ports.commands.query(
            ["sha256sum", "-c", "--quiet", "-"], cwd=Path(side.resolve(TF_DIR)), input=f"{PIN}  {TARBALL}\n"
        )
        ports.commands.run(
            ["docker", "build", "-t", "img:x", str(side.base / "blazux")], log=side.base / "logs/build.log"
        )

    pkg = package(body, tmp_path, monkeypatch)

    assert [" ".join(r["argv"][:2]) for r in bash.records] == [
        "docker image", "docker pull", "docker rm", "sha256sum -c", "docker build"
    ]  # fmt: skip
    assert pkg.records == bash.records


# ---------------------------------------------------------------- containment on the package side


def guarded_processes(tmp_path: Path) -> tuple[package_runner.RecordingProcesses, materialize.Side]:
    side = materialize.Side(tmp_path / "package")
    for folder in (side.base / "logs", side.work, side.trace):
        folder.mkdir(parents=True)
    commands = SubprocessCommands(Environment({"PATH": "/nonexistent"}))
    inner = LinuxProcesses(commands, package_runner.GuardedFiles(side), SystemClock(), TerminalConsole(yes=True),
                           dry_run=False)  # fmt: skip
    return package_runner.RecordingProcesses(inner, side, dry_run=False), side


@pytest.mark.parametrize("outside", ["pid_file", "log", "cwd"])
def test_package_launch_refuses_a_path_outside_the_case(outside: str, tmp_path: Path) -> None:
    processes, side = guarded_processes(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    kept = elsewhere / "kept"
    kept.write_text("the real server's file")
    where = {"pid_file": side.base / "x.pid", "log": side.base / "logs/x.log", "cwd": side.work}
    where[outside] = elsewhere if outside == "cwd" else kept

    with pytest.raises(PermissionError):
        processes.launch(["{BASE}/velogb10/velogb10/gb10_inference"], cwd=where["cwd"], env=Environment(),
                         pid_file=where["pid_file"], log=where["log"])  # fmt: skip

    assert kept.read_text() == "the real server's file"
    assert list(side.trace.iterdir()) == []  # nothing recorded, nothing started
    assert "harness: " in side.errors.read_text() and str(elsewhere) in side.errors.read_text()


@pytest.mark.parametrize("program", ["/usr/bin/touch", "touch-not-on-path"])
def test_package_commands_refuse_a_program_outside_the_case(program: str, tmp_path: Path) -> None:
    side = materialize.Side(tmp_path / "package")
    side.stubs.mkdir(parents=True)
    side.tools.mkdir(parents=True)
    ran = tmp_path / "ran"
    env = Environment({"PATH": f"{side.stubs}:{side.tools}"})
    commands = package_runner.GuardedCommands(SubprocessCommands(env), env, side)

    result = commands.query([program, str(ran)])
    status = commands.run([program, str(ran)], check=False)

    assert (result.returncode, status) == (126, 126)
    assert not ran.exists()  # nothing ran
    assert side.errors.read_text().count("harness: ") == 2


def guarded_commands(tmp_path: Path) -> tuple[package_runner.GuardedCommands, materialize.Side]:
    """GuardedCommands on a case folder holding the harness's own tools, and `mark`, a program recorded as the
    harness's that writes its operand UNguarded (to see whether it ran)."""
    side = materialize.Side(tmp_path / "package")
    side.work.mkdir(parents=True)
    harness.write_tools(side)
    (side.tools / "mark").write_text('#!/bin/sh\n: > "$1"\n')
    (side.tools / "mark").chmod(0o755)
    helpers.register_file(side.root, side.tools / "mark")
    env = Environment({"PATH": str(side.tools)})
    return package_runner.GuardedCommands(SubprocessCommands(env), env, side), side


@pytest.mark.parametrize("append", [False, True])
def test_package_commands_refuse_a_log_outside_the_case(append: bool, tmp_path: Path) -> None:
    commands, side = guarded_commands(tmp_path)
    log = tmp_path / "server.log"
    log.write_text("the real server's log\n")

    with pytest.raises(CommandFailed):
        commands.run(["true"], log=log, append=append)
    assert commands.run(["true"], log=log, append=append, check=False) == 126

    assert log.read_text() == "the real server's log\n"  # neither truncated nor appended to
    assert side.errors.read_text().count("harness: ") == 2


def test_package_commands_refuse_a_folder_outside_the_case(tmp_path: Path) -> None:
    commands, side = guarded_commands(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    assert commands.query(["mark", "ran"], cwd=elsewhere).returncode == 126
    with pytest.raises(CommandFailed):
        commands.run(["mark", "ran"], cwd=elsewhere)

    assert list(elsewhere.iterdir()) == []  # nothing ran there
    assert side.errors.read_text().count("harness: ") == 2


def test_package_commands_run_what_resolves_inside_the_case(tmp_path: Path) -> None:
    side = materialize.Side(tmp_path / "package")
    harness.write_tools(side)  # the harness's own tool links, recorded as made by it
    env = Environment({"PATH": str(side.tools)})
    commands = package_runner.GuardedCommands(SubprocessCommands(env), env, side)
    assert commands.query(["true"]).returncode == 0
    assert not side.errors.exists()


def test_env_stub_refuses_to_run_a_program_outside_the_case(tmp_path: Path) -> None:
    # The `env` and `timeout` stubs run another program: it must resolve inside the case too (both sides use them).
    ran = tmp_path / "ran"
    case = cases.Case(scenario="empty-home", action="eval", args=(f"env /usr/bin/touch {ran}",))
    with pytest.raises(harness.HarnessError, match="outside the case"):
        harness.run_bash(case, tmp_path / "work").check()
    assert not ran.exists()


# ---------------------------------------------------------------- a harness fault fails the case


INNER = """
import pytest
from spark_llm.settings import Settings
from tests.parity import cases, package_runner, world
from tests.parity import scenario as scenarios
from tests.parity.compare import ParityMismatch
from tests.parity.test_parity import run_case

# cleanup containers, marked here as Case.mark marks a case whose owner has not landed (a strict xfail that only a
# ParityMismatch satisfies), so the test needs no case that is still unlanded (Task 22 landed this one): the
# oracle's cleanup (with --yes) reaches stop_all's `docker ps -a --format {{.Names}}`, which STUB_FAULT answers with
# an effect outside the case, and the package side's adapter is broken by PACKAGE_FAULT
CASE = cases.Case(scenario="installed", action="cleanup", args=("containers",))
NOT_LANDED = pytest.mark.xfail(strict=True, raises=ParityMismatch, reason="marked as not landed")


@pytest.mark.parametrize("case", [pytest.param(CASE, marks=NOT_LANDED)])
def test_case(case, monkeypatch):
    {setup}
    run_case(case)
"""

PACKAGE_FAULT = """
    def boom(*args, **kwargs):
        raise RuntimeError("a broken world table")

    def main(argv, *, env, ports):
        ports(Settings.from_env(env, yes=False, dry_run=False)).http.get("http://127.0.0.1:8000/v1/models", timeout=5)
        return 0

    monkeypatch.setattr(world, "http_answer", boom)
    monkeypatch.setattr(package_runner, "_main", main)
"""

STUB_FAULT = """
    original = cases.Case.scenario_spec

    def spec(self):
        found = original(self)
        bad = scenarios.Answer(
            argv=["docker", "ps", "-a", "--format", "{{.Names}}"],
            responses=[scenarios.Response(create=[scenarios.Entry(path="{BASE}/../../escape", content="x")])],
        )
        return found.model_copy(update={"answers": [*found.answers, bad]})

    monkeypatch.setattr(cases.Case, "scenario_spec", spec)
"""


@pytest.mark.parametrize("setup", [PACKAGE_FAULT, STUB_FAULT], ids=["package-side-adapter", "bash-stub-effects"])
def test_a_fault_in_the_harness_fails_the_case_rather_than_xfailing(setup: str, pytester: pytest.Pytester) -> None:
    pytester.makepyfile(test_inner=INNER.replace("{setup}", setup.strip()))
    outcome = pytester.runpytest_inprocess("-p", "no:cacheprovider")
    outcome.assert_outcomes(failed=1)
    outcome.stdout.fnmatch_lines(["*HarnessError*harness: *"])


def test_the_oracles_launch_recorder_refuses_a_path_outside_the_case(tmp_path: Path) -> None:
    # the bash side's launch helper keeps the same containment: a refusal there is recorded and fails the case
    kept = tmp_path / "kept.pid"
    kept.write_text("4242 1\n")
    case = cases.Case(
        scenario="installed",
        action="eval",
        args=(f"native_launch {kept} {{BASE}}/logs/x.log env -C {{BASE}} /bin/true || true",),
    )
    with pytest.raises(harness.HarnessError, match=r"harness: .*outside the case"):
        harness.run_bash(case, tmp_path / "work").check()
    assert kept.read_text() == "4242 1\n"
