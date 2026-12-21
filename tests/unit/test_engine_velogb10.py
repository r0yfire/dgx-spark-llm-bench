"""The veloGB10 engine (spark-llm.sh velogb10: the CTX check 1528-1530, check_options 1364-1369, missing_for
1332-1336, vg_install 922-938, vg_start 951-965, vg_stop 966, vg_served_ctx and vg_check_ctx 969-979, wait_ready
1432-1434, write_active 1603-1604, status 1636; engine map 1.4), driven with the build the real model file declares
and checked against the oracle's own functions on the same tree."""

import hashlib
import json
import secrets
from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core.engine import Launch, Prepared
from spark_llm.core.proxy import SCRIPT
from spark_llm.core.state import ActiveState
from spark_llm.engines.velogb10.engine import VeloGB10
from spark_llm.errors import EngineExited, SparkLlmError
from tests.fakes import ConsoleLine, StopCall
from tests.unit.machine import Machine, machine, registry
from tests.unit.oracle_shell import ORACLE, call, oracle_calls

BUILD = next(build for build in registry().builds() if build.engine == "velogb10")
EXTRA = "--a 'b c'  x*  \"*\""
PROXY = "auth-proxy.py --listen"

# The oracle's programs, replaced: native_launch records the launch, ss answers (busy BUSY times), kcurl prints the
# models list ANSWER gives, curl and sha256sum are there. vg_proxy names the oracle's auth-proxy.py, beside the
# script in tests/oracle/ (oracle_shell runs the script from a copy elsewhere).
PRELUDE = (
    f"vg_proxy(){{ echo {ORACLE}/auth-proxy.py; }}\n"
    + r"""
native_launch(){ printf 'launch %s %s:' "$1" "$2"; shift 2; printf ' <%s>' "$@"; printf '\n'; }
ss(){   # busy for the first BUSY checks (a count in a file: each check runs in a pipeline's subshell)
  local n; n=$(cat "$SPARK_LLM_HOME.busy" 2>/dev/null || echo "${BUSY:-0}")
  if [ "$n" -gt 0 ]; then echo $((n - 1)) > "$SPARK_LLM_HOME.busy"; echo "LISTEN 0 4096 127.0.0.1:x"; fi
}
sleep(){ :; }
kcurl(){ [ -n "${ANSWER:-}" ] || return 22; printf "%s" "$ANSWER"; }
need(){ :; }
date(){ echo 2026-12-04T10:00:00+0000; }
"""
)


def home_machine(
    tmp_path: Path, env: dict[str, str] | None = None, *, dry_run: bool = False, which: dict[str, str] | None = None
) -> Machine:
    """A machine whose state folder is `tmp_path`/spark-llm, the oracle's BASE here, with python3 on its PATH."""
    m = machine({"SPARK_LLM_HOME": str(tmp_path / "spark-llm"), "PATH": "/usr/bin", **(env or {})}, dry_run=dry_run,
                which=which)  # fmt: skip
    m.files.add_file(Path("/usr/bin/python3"), mode=0o755)
    m.files.add_dir(tmp_path / "spark-llm" / "logs")
    return m


def base(tmp_path: Path) -> Path:
    return tmp_path / "spark-llm"


VERSION = registry().engines["velogb10"].pins["version"]


def tarball(tmp_path: Path, version: str = VERSION) -> Path:
    """VG_TARBALL, which the install keeps beside the release it unpacked."""
    return base(tmp_path) / "velogb10" / f"velogb10-{version}-gb10-sm121.tar.gz"


def install(m: Machine, tmp_path: Path, *, weights: bool = True, engine: bool = True, proxy: bool = True) -> None:
    """The build's weights and the release (its binary, and its tarball beside it, as the install leaves them), on
    disk (for the oracle) and in the fakes (the package)."""
    files = []
    if weights:
        files.append((base(tmp_path) / "models" / BUILD.folder / "config.json", b"{}", 0o644))
    if engine:
        files.append((base(tmp_path) / "velogb10" / "velogb10" / "gb10_inference", b"elf", 0o755))
        files.append((tarball(tmp_path), b"tgz", 0o644))
    for path, data, mode in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)
        m.files.add_file(path, data, mode=mode)
    if proxy:
        m.files.add_file(SCRIPT, (ORACLE / "auth-proxy.py").read_bytes())


def engine(m: Machine) -> VeloGB10:
    found = app.engine_class(registry().engines["velogb10"])(m.ctx, registry().engines["velogb10"])
    assert isinstance(found, VeloGB10)
    return found


def oracle_env(tmp_path: Path, env: dict[str, str] | None = None) -> dict[str, str]:
    return {"SPARK_LLM_HOME": str(base(tmp_path)), **(env or {})}


def package_path(text: str) -> str:
    """The oracle's text with its auth-proxy.py (beside the script) named as the package's own copy."""
    return text.replace(str(ORACLE / "auth-proxy.py"), str(SCRIPT))


def rendered(lines: list[ConsoleLine]) -> str:
    text = ""
    for line in lines:
        text += (
            line.text
            if line.kind in ("out", "err")
            else (f"\033[1m{line.text}\033[0m\n" if line.kind == "say" else f"{line.text}\n")
        )
    return text.rstrip("\n")


def test_the_engine_is_found_by_its_folder() -> None:
    assert app.engine_class(registry().engines["velogb10"]) is VeloGB10
    assert (BUILD.model, BUILD.folder) == ("flashnext-abl", "flashnext-abl-exl3-3bpw")


# ---------------------------------------------------------------- CTX and settings


@pytest.mark.parametrize("ctx", ["262144", "131072", "0262144", "262145", "abc", "1048577"])
def test_context_is_the_oracles_check(ctx: str, tmp_path: Path) -> None:
    m = home_machine(tmp_path, {"CTX": ctx})
    [(status, oracle)] = oracle_calls(
        ['if [ "$e" = velogb10 ]; then [[ "$CTX" =~ ^[0-9]+$ ]] && [ "$CTX" -le "$VG_MAX_CTX" ] || die "CTX=$CTX: '
         'veloGB10 serves at most $VG_MAX_CTX tokens of this model"; fi; printf "%s" "$CTX"'],
        {"CTX": ctx, "e": "velogb10"},
    )  # fmt: skip

    try:
        package = (0, engine(m).context(BUILD))
    except SparkLlmError as error:
        package = (1, f"error: {error}")
    assert package == (status, oracle)


def test_a_bad_ctx_is_refused_before_the_settings_are_checked(tmp_path: Path) -> None:
    # start_model checks CTX (1528) before check_options (1376): with both wrong, the CTX message is the one printed
    m = home_machine(tmp_path, {"CTX": "abc", "VG_PREFIX_CACHE": "maybe"})
    [(status, oracle)] = oracle_calls(["start_model flashnext-abl velogb10"], oracle_env(tmp_path, {"CTX": "abc",
                                      "VG_PREFIX_CACHE": "maybe"}), prelude=PRELUDE)  # fmt: skip

    with pytest.raises(SparkLlmError) as raised:
        app.lifecycle(m.ctx).start("flashnext-abl", "velogb10")

    assert (status, oracle) == (1, f"error: {raised.value}")
    assert str(raised.value) == "CTX=abc: veloGB10 serves at most 262144 tokens of this model"


# ---------------------------------------------------------------- missing


@pytest.mark.parametrize("case", ["installed", "no weights", "no engine", "no proxy", "no python3", "nothing"])
def test_missing_is_missing_for(case: str, tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    install(m, tmp_path, weights=case not in ("no weights", "nothing"), engine=case not in ("no engine", "nothing"),
            proxy=case not in ("no proxy", "nothing"))  # fmt: skip
    if case in ("no python3", "nothing"):
        m.files.remove(Path("/usr/bin/python3"))
    prelude = PRELUDE + ("vg_proxy(){ echo /nonexistent/auth-proxy.py; }\n" if case in ("no proxy", "nothing") else "")
    hide = (
        'command(){ [ "$2" = python3 ] && return 1; builtin command "$@"; }; '
        if case in ("no python3", "nothing")
        else ""
    )
    [(status, oracle)] = oracle_calls([hide + call("missing_for", "flashnext-abl", "velogb10")], oracle_env(tmp_path),
                                      prelude=prelude)  # fmt: skip

    assert status == 0
    expected = (
        [] if oracle == "" else package_path(oracle).replace("/nonexistent/auth-proxy.py", str(SCRIPT)).split("\n")
    )
    assert engine(m).missing(BUILD) == expected


# ---------------------------------------------------------------- install


@pytest.mark.parametrize("installed", [True, False], ids=["installed", "fresh"])
def test_install_is_vg_install(installed: bool, tmp_path: Path) -> None:
    m = home_machine(tmp_path, dry_run=True, which={"curl": "/usr/bin/curl", "sha256sum": "/usr/bin/sha256sum"})
    if installed:
        install(m, tmp_path, weights=False)
    [(status, oracle)] = oracle_calls(["DRY=1; vg_install"], oracle_env(tmp_path), prelude=PRELUDE)

    engine(m).install(BUILD)

    assert status == 0
    assert rendered(m.console.lines) == oracle


@pytest.mark.parametrize("left", ["another release", "no tarball"])
def test_a_binary_another_release_left_is_not_the_pinned_release(left: str, tmp_path: Path) -> None:
    # differences.toml, velogb10-release-version: the binary's path names no version, so the oracle reads any binary
    # there as VG_VERSION's; the package reads it as the pinned release only beside that release's tarball, so a
    # bumped version (Task 31) is installed over the Bash tool's, and a start never runs the old one as the new
    m = home_machine(tmp_path, dry_run=True, which={"curl": "/usr/bin/curl", "sha256sum": "/usr/bin/sha256sum"})
    install(m, tmp_path)
    m.files.remove(tarball(tmp_path))
    if left == "another release":
        m.files.add_file(tarball(tmp_path, "v0.8.1"), b"tgz")
    folder = base(tmp_path) / "velogb10"

    assert engine(m).missing(BUILD) == [f"veloGB10 {VERSION}"]
    engine(m).install(BUILD)

    assert m.console.texts("say") == [f"Installing veloGB10 {VERSION} (native, GB10 only)"]
    assert m.console.texts("info")[1:] == [
        f"+ curl -fsSL -o {tarball(tmp_path)} {registry().engines['velogb10'].pins['releases']}/{VERSION}/"
        f"{tarball(tmp_path).name}",
        f"+ check sha256 of {tarball(tmp_path)} is {registry().engines['velogb10'].pins['tarball_sha256']}",
        f"+ tar -xzf {tarball(tmp_path)} -C {folder}",
    ]


def test_the_pinned_release_beside_its_tarball_is_installed(tmp_path: Path) -> None:
    m = home_machine(tmp_path, dry_run=True, which={"curl": "/usr/bin/curl", "sha256sum": "/usr/bin/sha256sum"})
    install(m, tmp_path, weights=False)
    m.files.add_file(tarball(tmp_path, "v0.8.1"), b"tgz")  # an older release's tarball changes nothing

    assert engine(m).missing(BUILD) == [f"weights ({base(tmp_path) / 'models' / BUILD.folder})"]
    engine(m).install(BUILD)

    assert m.console.texts("say") == [f"veloGB10 {VERSION} already installed"]


def test_install_needs_curl_and_sha256sum(tmp_path: Path) -> None:
    m = home_machine(tmp_path)

    with pytest.raises(SparkLlmError, match=r"^missing: curl$"):
        engine(m).install(BUILD)


# ---------------------------------------------------------------- the start


@pytest.mark.parametrize(
    "env",
    [{}, {"CTX": "131072"}, {"VG_PREFIX_CACHE": "off"}, {"VG_PORT": "9001"}, {"BIND": "127.0.0.1", "PORT": "8100"}],
    ids=["default", "ctx", "prefix-cache-off", "vg-port", "bind-port"],
)
@pytest.mark.parametrize("installed", [True, False], ids=["installed", "empty"])
def test_dry_run_start_is_the_oracles(installed: bool, env: dict[str, str], tmp_path: Path) -> None:
    m = home_machine(tmp_path, env, dry_run=True)
    install(m, tmp_path, weights=installed, engine=installed)  # auth-proxy.py is the package's own: always there

    app.lifecycle(m.ctx).start("flashnext-abl", "velogb10")
    [(status, oracle)] = oracle_calls(["DRY=1; start_model flashnext-abl velogb10"], oracle_env(tmp_path, env),
                                      prelude=PRELUDE + "need_docker(){ :; }\n")  # fmt: skip

    assert status == 0
    assert rendered(m.console.lines) == package_path(oracle)
    assert m.processes.launches == []  # (dry run: would serve ...): neither launch


@pytest.mark.parametrize(
    "env",
    [{}, {"CTX": "131072", "VG_PREFIX_CACHE": "off"}, {"VG_PORT": "9001", "VG_EXTRA": EXTRA},
     {"BIND": "127.0.0.1", "PORT": "8100", "HF_TOKEN": "canary"}],
    ids=["default", "ctx-cache", "port-extra", "bind-port-token"],
)  # fmt: skip
def test_launch_starts_the_engine_then_its_proxy_as_the_oracle_does(env: dict[str, str], tmp_path: Path) -> None:
    m = home_machine(tmp_path, env)
    install(m, tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    for name in ("x1.txt", "x2.txt"):
        (work / name).write_text("")
        m.files.add_file(work / name)
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"cwd": work}))
    m.processes.listening.add(env.get("VG_PORT", "8001"))  # busy for its first two checks, then free
    checks = [True, True, False]
    m.processes.port_listening = lambda port: checks.pop(0)  # type: ignore[method-assign]

    launch = engine(m).launch(BUILD, Prepared(env.get("CTX", "262144")))
    oracle_settings = oracle_env(tmp_path, env | {"BUSY": "2"})
    [(status, oracle)] = oracle_calls([f"cd {work} && vg_start flashnext-abl"], oracle_settings, prelude=PRELUDE)

    assert (status, launch) == (0, Launch())
    lines = package_path(oracle).split("\n")
    assert [line for line in lines if not line.startswith("launch ")] == [
        f"\033[1m{text}\033[0m" for text in m.console.texts("say")
    ]
    launched = [f"launch {x.pid_file} {x.log}:" + "".join(f" <{a}>" for a in x.argv) for x in m.processes.launches]
    assert launched == [line for line in lines if line.startswith("launch ")]
    assert m.clock.sleeps == [1, 1]
    engine_env, proxy_env = (launch.env.names() for launch in m.processes.launches)
    assert engine_env == proxy_env == ["HOME", "PATH"]  # scrub_env: no HF_TOKEN, no SPARK_LLM_HOME


def test_launch_dies_when_vg_port_stays_busy(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    install(m, tmp_path)
    m.processes.listening.add("8001")

    with pytest.raises(SparkLlmError) as raised:
        engine(m).launch(BUILD, Prepared("262144"))

    assert str(raised.value) == "port 8001 (VG_PORT, veloGB10's own) is in use by another program (ss -ltnp)"
    assert m.processes.launches == [] and m.clock.sleeps == [1] * 10


# ---------------------------------------------------------------- liveness, stop and status


def started(tmp_path: Path) -> tuple[Machine, VeloGB10]:
    m = home_machine(tmp_path)
    install(m, tmp_path)
    velogb10 = engine(m)
    velogb10.launch(BUILD, Prepared("262144"))
    return m, velogb10


@pytest.mark.parametrize("gone", ["engine", "proxy"])
def test_check_alive_shows_the_tail_then_stops_the_other_half(gone: str, tmp_path: Path) -> None:
    m, velogb10 = started(tmp_path)
    logs = base(tmp_path) / "logs"
    m.processes.exit(base(tmp_path) / (".velogb10.pid" if gone == "engine" else ".velogb10-proxy.pid"))
    log, lines = (logs / "velogb10-flashnext-abl.log", 40) if gone == "engine" else (logs / "velogb10-proxy.log", 20)
    m.commands.answer(["tail", f"-{lines}", str(log)], "the end")

    with pytest.raises(EngineExited) as raised:
        velogb10.check_alive(BUILD, Launch())
    assert raised.value.message == ("veloGB10 exited" if gone == "engine" else "auth-proxy.py exited")
    assert m.processes.stops == []  # the check stops nothing itself
    assert raised.value.show_tail is not None and raised.value.cleanup is not None
    raised.value.show_tail()
    raised.value.cleanup()

    assert m.console.lines[1] == ConsoleLine("out", "the end")
    assert [stop.label for stop in m.processes.stops] == ["veloGB10's key proxy", "veloGB10"]  # vg_stop: proxy first


def test_stop_is_vg_stop_and_status_is_engine_then_proxy(tmp_path: Path) -> None:
    m, velogb10 = started(tmp_path)
    engine_pid = m.processes.pid_of(
        base(tmp_path) / ".velogb10.pid", str(base(tmp_path) / "velogb10/velogb10/gb10_inference")
    )
    proxy_pid = m.processes.pid_of(base(tmp_path) / ".velogb10-proxy.pid", PROXY)

    assert velogb10.status_lines() == [f"veloGB10: running (pid {engine_pid})",
                                       f"veloGB10's key proxy: running (pid {proxy_pid})"]  # fmt: skip
    velogb10.stop()

    assert m.processes.stops == [
        StopCall(base(tmp_path) / ".velogb10-proxy.pid", "veloGB10's key proxy", PROXY),
        StopCall(
            base(tmp_path) / ".velogb10.pid", "veloGB10", str(base(tmp_path) / "velogb10/velogb10/gb10_inference")
        ),
    ]
    assert velogb10.status_lines() == ["veloGB10: not running", "veloGB10's key proxy: not running"]
    assert velogb10.owned_dirs() == [base(tmp_path) / "velogb10"]
    assert (velogb10.images(), velogb10.weight_dirs()) == ({}, [])


# ---------------------------------------------------------------- after ready, and the run configuration

MODELS_ANSWERS = {
    "served less": '{"data": [{"id": "x", "max_model_len": 131072}]}',
    "served all": '{"data": [{"id": "x", "max_model_len": 262144}]}',
    "no field": '{"data": [{"id": "x"}]}',
    "a string": '{"data": [{"max_model_len": "100"}]}',
    "not json": "<html>",
    "no answer": "",
}


def answer_models(m: Machine, key: str, body: str, *, times: int = 1) -> None:
    for _ in range(times):
        m.http.answer("GET", "http://127.0.0.1:8000/v1/models", 200 if body else 0, body, key=key)


@pytest.mark.parametrize("case", list(MODELS_ANSWERS))
def test_after_ready_warns_when_veloGB10_serves_less_than_ctx(case: str, tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    key = f"sk-local-{secrets.token_hex(16)}"
    m.files.add_file(base(tmp_path) / ".api_key", f"{key}\n", mode=0o600)
    answer_models(m, key, MODELS_ANSWERS[case])
    [(status, oracle)] = oracle_calls(["vg_check_ctx flashnext-abl"], oracle_env(tmp_path, {"ANSWER":
                                      MODELS_ANSWERS[case]}), prelude=PRELUDE)  # fmt: skip

    engine(m).after_ready(BUILD, Prepared("262144"))

    assert status == 0
    assert rendered(m.console.lines) == oracle
    assert ("WARNING" in oracle) == (case in ("served less", "a string"))


@pytest.mark.parametrize("env", [{}, {"VG_EXTRA": EXTRA, "VG_PORT": "9001", "VG_PREFIX_CACHE": "off"}],
                         ids=["default", "settings"])  # fmt: skip
@pytest.mark.parametrize("case", ["served less", "no answer"])
def test_active_json_is_write_actives(case: str, env: dict[str, str], tmp_path: Path) -> None:
    m = home_machine(tmp_path, env)
    key = f"sk-local-{secrets.token_hex(16)}"
    m.files.add_file(base(tmp_path) / ".api_key", f"{key}\n", mode=0o600)
    m.files.add_file(SCRIPT, (ORACLE / "auth-proxy.py").read_bytes())
    answer_models(m, key, MODELS_ANSWERS[case])
    oracle_state = tmp_path / "oracle-state"
    velogb10 = engine(m)

    ActiveState(m.ctx).write(BUILD, "262144", lambda: velogb10.run_config(BUILD, Prepared("262144"), Launch()))
    [(status, _)] = oracle_calls(
        [f"ACTIVE={oracle_state}/a; ACTIVE_META={oracle_state}/a.json; mkdir -p {oracle_state}; "
         "write_active flashnext-abl velogb10 x"],
        oracle_env(tmp_path, env | {"ANSWER": MODELS_ANSWERS[case]}),
        prelude=PRELUDE,
    )  # fmt: skip

    assert status == 0
    package = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    oracle = json.loads((oracle_state / "a.json").read_text())
    assert package == oracle | {"started": package["started"]}
    assert package["proxy_sha256"] == hashlib.sha256((ORACLE / "auth-proxy.py").read_bytes()).hexdigest()


def test_the_build_from_the_model_file_drives_a_real_start(tmp_path: Path) -> None:
    # The whole real start through the Lifecycle, on the declared build: launch, readiness through the proxy, the
    # served-context check, then .active and .active.json.
    m = home_machine(tmp_path, {"BIND": "127.0.0.1"})
    install(m, tmp_path)
    key = f"sk-local-{secrets.token_hex(16)}"
    m.files.add_file(base(tmp_path) / ".api_key", f"{key}\n", mode=0o600)
    url = "http://127.0.0.1:8000"
    m.http.answer("GET", f"{url}/v1/models", 200, '{"data": []}', key=key)
    m.http.answer("POST", f"{url}/v1/chat/completions", 200, "{}", key=key)
    from spark_llm.core import serving

    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for sent in (None, serving.WRONG_KEY):
            m.http.answer("POST", f"{url}{route}", 401, key=sent)
    answer_models(m, key, MODELS_ANSWERS["served all"], times=2)  # vg_check_ctx, then write_active's served_ctx

    app.lifecycle(m.ctx).start(BUILD.model, "velogb10")

    assert [Path(launch.argv[0]).name for launch in m.processes.launches] == ["env", "python3"]
    meta = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    assert (meta["served_ctx"], meta["engine_port"], meta["ctx"]) == ("262144", "127.0.0.1:8001", "262144")
    assert m.http.unused() == []
