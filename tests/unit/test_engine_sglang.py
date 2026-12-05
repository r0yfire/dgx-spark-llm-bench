"""The SGLang engine (spark-llm.sh sglang: SG_IMAGE and SG_PORT 168-172, sg_stop_proxy 967, sg_flags and sg_max_ctx
1253-1263, sg_install 1265, sg_start 1267-1279, the CTX check 1538-1540, check_options 1370-1372, missing_for
1349-1352, wait_ready 1440-1444, write_active 1600-1602, status 1637; engine map 1.8), driven with the build the real
model file declares and checked against the oracle's own functions on the same tree.

SGLang takes its key only on its command line, so the container publishes 127.0.0.1:SG_PORT and auth-proxy.py serves
BIND:PORT; either one gone, both are stopped."""

import hashlib
import json
import secrets
from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core import serving
from spark_llm.core.engine import Launch, Prepared
from spark_llm.core.proxy import SCRIPT
from spark_llm.core.state import ActiveState
from spark_llm.engines.sglang.engine import SGLang
from spark_llm.errors import EngineExited, SparkLlmError
from spark_llm.ports import Quiet
from tests.fakes import ConsoleLine, StopCall
from tests.unit.machine import Machine, machine, registry
from tests.unit.oracle_shell import ORACLE, call, oracle_calls, oracle_variables

BUILD = next(build for build in registry().builds() if build.engine == "sglang")
NAME = f"llm-{BUILD.model}"
IMAGE = oracle_variables(["SG_IMAGE"])["SG_IMAGE"]
EXTRA = "--a 'b c'  x*  \"*\""
PROXY = "auth-proxy.py --listen"
PROXY_LABEL = "SGLang's key proxy"
PS_ALL = ["docker", "ps", "-a", "--format", "{{.Names}}"]
PS_LABELED = ["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"]
RUNNING = ["docker", "inspect", "--type", "container", "-f", "{{.State.Running}}", NAME]

# The oracle's programs, replaced: docker answers from HAVE_IMAGE and RUNNING, prints the argv of a `docker run`, and
# notes a `docker rm -f` in <state folder>.calls; native_launch prints the launch; ss answers busy BUSY times; vg_proxy
# names the oracle's auth-proxy.py, beside the script in tests/oracle/ (oracle_shell runs the script from a copy).
# sg_start reads sg_flags with `mapfile -t`, which the Mac's bash 3.2 does not have (bash 4 and later, the Spark's 5.2
# among them, do): where it is missing, a function reads the lines into the array the same way.
PRELUDE = (
    f"vg_proxy(){{ echo {ORACLE}/auth-proxy.py; }}\n"
    + r"""
type mapfile >/dev/null 2>&1 || mapfile(){   # mapfile -t NAME: stdin's lines, without their newlines
  local _line; eval "$2=()"
  while IFS= read -r _line; do eval "$2+=(\"\$_line\")"; done
}
docker(){
  case "$1 $2" in
    "image inspect") [ "${HAVE_IMAGE:-1}" = 1 ] || return 1; [ "$3" = -f ] && echo "sha256:feed"; return 0 ;;
    "ps -a") return 0 ;;
    "inspect --type") [ "${RUNNING:-1}" = 1 ] && echo true || echo false ;;
    "logs --tail") printf 'loading\nCUDA error' ;;
    "rm -f") echo "rm $3" >> "$SPARK_LLM_HOME.calls" ;;
    "run -d") printf 'docker:'; printf ' <%s>' "$@"; printf '\n' ;;
  esac
}
native_launch(){ printf 'launch %s %s:' "$1" "$2"; shift 2; printf ' <%s>' "$@"; printf '\n'; }
ss(){   # busy for the first BUSY checks (a count in a file: each check runs in a pipeline's subshell)
  local n; n=$(cat "$SPARK_LLM_HOME.busy" 2>/dev/null || echo "${BUSY:-0}")
  if [ "$n" -gt 0 ]; then echo $((n - 1)) > "$SPARK_LLM_HOME.busy"; echo "LISTEN 0 4096 127.0.0.1:x"; fi
}
sleep(){ :; }
pgrep(){ return 1; }
need_docker(){ :; }
date(){ echo 2026-12-04T10:00:00+0000; }
"""
)


def home_machine(tmp_path: Path, env: dict[str, str] | None = None, *, dry_run: bool = False) -> Machine:
    """A machine whose state folder is `tmp_path`/spark-llm, the oracle's BASE here, with Docker and python3, and
    the package's own auth-proxy.py."""
    m = machine({"SPARK_LLM_HOME": str(base(tmp_path)), "PATH": "/usr/bin", **(env or {})}, dry_run=dry_run,
                which={"docker": "/usr/bin/docker"})  # fmt: skip
    m.files.add_file(Path("/usr/bin/python3"), mode=0o755)
    m.files.add_dir(base(tmp_path) / "logs")
    m.files.add_file(SCRIPT, (ORACLE / "auth-proxy.py").read_bytes())
    return m


def base(tmp_path: Path) -> Path:
    return tmp_path / "spark-llm"


def install(m: Machine, tmp_path: Path, text: str = "{}") -> None:
    """The build's config.json (`text`), on disk for the oracle and in the fakes for the package."""
    path = base(tmp_path) / "models" / BUILD.folder / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    m.files.add_file(path, text)


def engine(m: Machine) -> SGLang:
    found = app.engine_class(registry().engines["sglang"])(m.ctx, registry().engines["sglang"])
    assert isinstance(found, SGLang)
    return found


def oracle_env(tmp_path: Path, env: dict[str, str] | None = None) -> dict[str, str]:
    return {"SPARK_LLM_HOME": str(base(tmp_path)), **(env or {})}


def package_path(text: str) -> str:
    """The oracle's text with its auth-proxy.py (beside the script) named as the package's own copy."""
    return text.replace(str(ORACLE / "auth-proxy.py"), str(SCRIPT))


def rendered(lines: list[ConsoleLine]) -> str:
    """The console as the terminal shows it (say bold), without the trailing newline `$(...)` drops."""
    text = ""
    for line in lines:
        text += (
            line.text
            if line.kind in ("out", "err")
            else (f"\033[1m{line.text}\033[0m\n" if line.kind == "say" else f"{line.text}\n")
        )
    return text.rstrip("\n")


def work_folder(m: Machine, tmp_path: Path) -> Path:
    """The run's folder, with two files an unquoted x* matches (SG_EXTRA)."""
    work = tmp_path / "work"
    work.mkdir()
    for name in ("x1.txt", "x2.txt"):
        (work / name).write_text("")
        m.files.add_file(work / name)
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"cwd": work}))
    return work


def test_the_engine_is_found_by_its_folder() -> None:
    assert app.engine_class(registry().engines["sglang"]) is SGLang
    assert (BUILD.model, BUILD.folder) == ("inkling2mini-heretic", "inkling2mini-heretic")


def test_model_args_are_set_model_args(tmp_path: Path) -> None:
    # set_model_args sglang:* -> MODEL_ARGS=() (1294): the flags are sg_flags', passed by the start itself
    [(status, count)] = oracle_calls([f'set_model_args sglang {BUILD.model}; printf "%s" "${{#MODEL_ARGS[@]}}"'])

    assert (status, count) == (0, "0")
    assert engine(home_machine(tmp_path)).model_args(BUILD) == []


# ---------------------------------------------------------------- CTX and settings


@pytest.mark.parametrize("ctx", ["1048576", "131072", "262145", "01048576", "1048577", "abc"])
def test_context_is_the_oracles_check(ctx: str, tmp_path: Path) -> None:
    # 1538-1540: the model's own limit (sg_max_ctx: the build's model_max_ctx), in a message that names the model
    m = home_machine(tmp_path, {"CTX": ctx})
    [(status, oracle)] = oracle_calls(
        ['[[ "$CTX" =~ ^[0-9]+$ ]] && [ "$CTX" -le "$(sg_max_ctx "$m")" ] || die "CTX=$CTX: $m takes at most '
         '$(sg_max_ctx "$m") tokens"; printf "%s" "$CTX"'],
        {"CTX": ctx, "m": BUILD.model},
    )  # fmt: skip

    try:
        package = (0, engine(m).context(BUILD))
    except SparkLlmError as error:
        package = (1, f"error: {error}")
    assert package == (status, oracle)


def test_a_bad_ctx_is_refused_before_the_settings_are_checked(tmp_path: Path) -> None:
    # start_model checks CTX (1538) before check_options (1376): with both wrong, the CTX message is the one printed
    env = {"CTX": "abc", "SG_PORT": "abc"}
    m = home_machine(tmp_path, env)
    [(status, oracle)] = oracle_calls([call("start_model", BUILD.model, "sglang")], oracle_env(tmp_path, env),
                                      prelude=PRELUDE)  # fmt: skip

    with pytest.raises(SparkLlmError) as raised:
        app.lifecycle(m.ctx).start(BUILD.model, "sglang")

    assert (status, oracle) == (1, f"error: {raised.value}")
    assert str(raised.value) == "CTX=abc: inkling2mini-heretic takes at most 1048576 tokens"


SG_PORTS = {
    "is-port": {"SG_PORT": "8000"},
    "not-a-number": {"SG_PORT": "abc"},
    "both-moved": {"SG_PORT": "9100", "PORT": "9100"},
    "port-on-default": {"PORT": "8002"},
    "empty": {"SG_PORT": ""},  # ${SG_PORT:-8002}
    "own": {"SG_PORT": "9002"},
    "leading-zero": {"SG_PORT": "08000"},  # a number, and not PORT's text
}


@pytest.mark.parametrize("env", list(SG_PORTS.values()), ids=list(SG_PORTS))
def test_sg_port_must_differ_from_port(env: dict[str, str], tmp_path: Path) -> None:
    # check_options 1370-1372: only when SGLang is the target, SG_PORT must be digits and not PORT's text. Every
    # engine's settings are checked on every start, in registry order; a refused start stops nothing.
    checked = {}
    for model, target in ((BUILD.model, "sglang"), ("cybertiel", "llamacpp")):
        m = home_machine(tmp_path / target, env)
        build = registry().resolve(model, target)
        [oracle] = oracle_calls([call("check_options", model, target)], env)
        try:
            for each in app.engines(m.ctx):
                each.check_settings(build)
            checked[target] = (0, "")
        except SparkLlmError as error:
            checked[target] = (1, f"error: {error}")
        assert checked[target] == oracle
    assert checked["llamacpp"] == (0, "")  # SG_PORT is not checked on another engine's start
    refused = env not in (SG_PORTS["empty"], SG_PORTS["own"], SG_PORTS["leading-zero"])
    assert checked["sglang"][0] == int(refused)
    if not refused:
        return

    m = home_machine(tmp_path, env)
    m.commands.answer(["docker", "info"])
    [(status, oracle)] = oracle_calls([call("start_model", BUILD.model, "sglang")], oracle_env(tmp_path, env),
                                      prelude=PRELUDE)  # fmt: skip
    with pytest.raises(SparkLlmError) as raised:
        app.lifecycle(m.ctx).start(BUILD.model, "sglang")
    assert (status, oracle) == (1, f"error: {raised.value}")
    assert str(raised.value).startswith("SG_PORT must be a port number other than PORT (")
    assert (m.commands.runs, m.processes.launches, m.commands.unused()) == ([], [], [])


# ---------------------------------------------------------------- missing


@pytest.mark.parametrize("proxy", [True, False], ids=["proxy", "no-proxy"])
@pytest.mark.parametrize("image", [True, False], ids=["image", "no-image"])
@pytest.mark.parametrize("weights", ["config", "empty", "none"])
def test_missing_is_missing_for(weights: str, image: bool, proxy: bool, tmp_path: Path) -> None:
    # 1349-1352: the weights, the image, auth-proxy.py (and, unlike veloGB10's, no python3 item)
    m = home_machine(tmp_path, {"PATH": "/nonexistent"})
    if weights != "none":
        install(m, tmp_path, "" if weights == "empty" else "{}")  # [ -s ]: an empty file is missing
    if not proxy:
        m.files.remove(SCRIPT)
    m.files.remove(Path("/usr/bin/python3"))
    m.commands.answer(["docker", "image", "inspect", IMAGE], returncode=0 if image else 1)
    prelude = PRELUDE + ("" if proxy else "vg_proxy(){ echo /nonexistent/auth-proxy.py; }\n")
    oracle_settings = oracle_env(tmp_path, {"HAVE_IMAGE": str(int(image))})
    [(status, oracle)] = oracle_calls([call("missing_for", BUILD.model, "sglang")], oracle_settings, prelude=prelude)

    assert status == 0
    expected = package_path(oracle).replace("/nonexistent/auth-proxy.py", str(SCRIPT)).split("\n") if oracle else []
    assert engine(m).missing(BUILD) == expected
    assert not any(item.startswith("python3") for item in expected)


# ---------------------------------------------------------------- install


@pytest.mark.parametrize("pulled", [True, False], ids=["pulled", "fresh"])
def test_install_is_sg_install(pulled: bool, tmp_path: Path) -> None:
    # 1265: `Image <image> already pulled`, or `run docker pull <image>`
    m = home_machine(tmp_path, dry_run=True)
    m.commands.answer(["docker", "image", "inspect", IMAGE], returncode=0 if pulled else 1)
    [(status, oracle)] = oracle_calls(["DRY=1; sg_install"], oracle_env(tmp_path, {"HAVE_IMAGE": str(int(pulled))}),
                                      prelude=PRELUDE)  # fmt: skip

    engine(m).install(BUILD)

    assert status == 0
    assert rendered(m.console.lines) == oracle
    assert engine(m).images() == {IMAGE: "pulled"}


# ---------------------------------------------------------------- the start, as a dry run prints it

START_ENVS = {
    "default": {},
    "ctx": {"CTX": "131072"},
    "sg-port": {"SG_PORT": "9002"},
    "sg-extra": {"SG_EXTRA": EXTRA},
    "bind-port": {"BIND": "127.0.0.1", "PORT": "8100"},
}


@pytest.mark.parametrize("env", list(START_ENVS.values()), ids=list(START_ENVS))
@pytest.mark.parametrize("installed", [True, False], ids=["installed", "empty"])
def test_dry_run_start_is_the_oracles(installed: bool, env: dict[str, str], tmp_path: Path) -> None:
    # The whole dry run of a start (1521-1562): the missing verdict, stop_all's lines, then sg_start's dry run: no
    # SG_PORT check (1270), its say line, the `+ docker run ...`, then the proxy's line instead of the proxy (1277).
    m = home_machine(tmp_path, env, dry_run=True)
    work = work_folder(m, tmp_path)
    if installed:
        install(m, tmp_path)
    m.processes.listening.add(env.get("SG_PORT", "8002"))  # busy: a dry run never asks
    m.commands.answer(["docker", "info"])
    m.commands.answer(["docker", "image", "inspect", IMAGE], returncode=0 if installed else 1)
    m.commands.answer(PS_ALL)
    m.commands.answer(PS_LABELED)

    app.lifecycle(m.ctx).start(BUILD.model, "sglang")
    [(status, oracle)] = oracle_calls(
        [f"cd {work} && DRY=1 && start_model {BUILD.model} sglang"],
        oracle_env(tmp_path, {**env, "HAVE_IMAGE": str(int(installed))}),
        prelude=PRELUDE,
    )

    assert status == 0
    assert rendered(m.console.lines) == oracle
    assert (m.processes.launches, m.clock.sleeps) == ([], [])
    assert not m.files.exists(base(tmp_path) / ".api_key")  # a dry run never reads (or makes) the key
    assert m.commands.unused() == []


# ---------------------------------------------------------------- a real start


@pytest.mark.parametrize(
    "env",
    [{}, {"CTX": "131072", "SG_PORT": "9002"}, {"SG_EXTRA": EXTRA},
     {"BIND": "127.0.0.1", "PORT": "8100", "HF_TOKEN": "canary"}],
    ids=["default", "ctx-port", "extra", "bind-port-token"],
)  # fmt: skip
def test_launch_is_sg_start(env: dict[str, str], tmp_path: Path) -> None:
    # sg_start in a real run (1267-1279): SG_PORT free (busy twice here: two 1 s waits), the say line, `docker run -d`
    # with the model's flags on 127.0.0.1:SG_PORT (the docker client gets the run's own environment: no key is
    # involved), then the key proxy on BIND:PORT in the native servers' environment
    m = home_machine(tmp_path, env)
    install(m, tmp_path)
    work = work_folder(m, tmp_path)
    checks = [True, True, False]
    m.processes.port_listening = lambda port: checks.pop(0)  # type: ignore[method-assign]
    sglang = engine(m)

    launch = sglang.launch(BUILD, Prepared(env.get("CTX", "262144")))
    [(status, oracle)] = oracle_calls([f"cd {work} && sg_start {BUILD.model} {NAME}"],
                                      oracle_env(tmp_path, env | {"BUSY": "2"}), prelude=PRELUDE)  # fmt: skip

    assert (status, launch) == (0, Launch(container=NAME))
    lines = package_path(oracle).split("\n")
    assert [line for line in lines if line.startswith("\033[1m")] == [
        f"\033[1m{text}\033[0m" for text in m.console.texts("say")
    ]
    [run] = m.commands.runs
    assert [line for line in lines if line.startswith("docker:")] == [
        "docker:" + "".join(f" <{a}>" for a in run.argv[1:])
    ]
    assert run.env is None  # the run's own environment (and, while the lock is held, SPARK_LLM_LOCK_HELD)
    launched = [f"launch {x.pid_file} {x.log}:" + "".join(f" <{a}>" for a in x.argv) for x in m.processes.launches]
    assert launched == [line for line in lines if line.startswith("launch ")]
    assert m.clock.sleeps == [1, 1]
    [proxy] = m.processes.launches
    assert proxy.env.names() == ["HOME", "PATH"]  # scrub_env: no HF_TOKEN, no SPARK_LLM_HOME


def test_launch_dies_when_sg_port_stays_busy(tmp_path: Path) -> None:
    # port_free_or_die "$SG_PORT" "SG_PORT, SGLang's own": 10 s, then the error, before anything starts
    m = home_machine(tmp_path)
    install(m, tmp_path)
    m.processes.listening.add("8002")

    with pytest.raises(SparkLlmError) as raised:
        engine(m).launch(BUILD, Prepared("262144"))

    assert str(raised.value) == "port 8002 (SG_PORT, SGLang's own) is in use by another program (ss -ltnp)"
    assert (m.commands.runs, m.processes.launches, m.clock.sleeps) == ([], [], [1] * 10)


def real_start_machine(tmp_path: Path, env: dict[str, str]) -> tuple[Machine, str]:
    """A machine where the build is installed, a container of ours (llm-old) runs, and the new server answers through
    the proxy with the key on BIND:PORT; with the key."""
    m = home_machine(tmp_path, env)
    install(m, tmp_path)
    key = f"sk-local-{secrets.token_hex(16)}"
    m.files.add_file(base(tmp_path) / ".api_key", f"{key}\n", mode=0o600)
    m.commands.answer(["docker", "info"])
    m.commands.answer(["docker", "image", "inspect", IMAGE])
    m.commands.answer(PS_ALL, "llm-old\n")
    m.commands.answer(PS_LABELED, "llm-old\n")
    m.commands.answer(RUNNING, "true\n")
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:feed\n")
    url = f"http://{serving.probe_host(env.get('BIND', '0.0.0.0'))}:{env.get('PORT', '8000')}"
    m.http.answer("GET", f"{url}/v1/models", 200, '{"data": []}', key=key)
    m.http.answer("POST", f"{url}/v1/chat/completions", 200, "{}", key=key)
    for route in serving.MUST_ROUTES + serving.MAY_ROUTES:
        for sent in (None, serving.WRONG_KEY):
            m.http.answer("POST", f"{url}{route}", 401, key=sent)
    if env.get("BIND", "0.0.0.0") == "0.0.0.0":
        m.commands.answer(["hostname", "-I"], "192.0.2.7 172.17.0.1 \n")
    return m, key


@pytest.mark.parametrize(
    "env", [{}, {"BIND": "127.0.0.1", "PORT": "8100", "SG_PORT": "9002"}], ids=["default", "moved"]
)
def test_engine_on_loopback_proxy_on_bind(env: dict[str, str], tmp_path: Path) -> None:
    # The whole real start through the Lifecycle, on the build the model file declares: SGLang's container publishes
    # its port on 127.0.0.1:SG_PORT only (never BIND), and the key proxy, started after it, serves BIND:PORT in front
    # of it; the key is in no argv (the proxy reads the key file). Then readiness through the proxy and .active.json.
    m, key = real_start_machine(tmp_path, env)
    bind, port, sg_port = env.get("BIND", "0.0.0.0"), env.get("PORT", "8000"), env.get("SG_PORT", "8002")
    launched_at_run: list[int] = []
    run = ["docker", "run", "-d", "--name", NAME, "--label", "spark-llm=1", "--gpus", "all", "--ipc=host",
           "-p", f"127.0.0.1:{sg_port}:8000", "-v", f"{base(tmp_path)}/models/{BUILD.folder}:/model:ro",
           "--entrypoint", "python3", IMAGE, "-m", "sglang.launch_server", "--model-path", "/model",
           "--served-model-name", BUILD.served, *BUILD.options["server_args"],  # type: ignore[misc]
           "--context-length", "262144", "--host", "0.0.0.0", "--port", "8000"]  # fmt: skip
    m.commands.run_returns(run, 0, effect=lambda: launched_at_run.append(len(m.processes.launches)))

    app.lifecycle(m.ctx).start(BUILD.model, "sglang")

    assert [call.argv for call in m.commands.runs] == [["docker", "rm", "-f", "llm-old"], run]
    assert launched_at_run == [0]  # the container first, then its proxy
    [proxy] = m.processes.launches
    assert proxy.argv == ["python3", "-I", "-u", str(SCRIPT), "--listen", f"{bind}:{port}",
                          "--upstream", f"http://127.0.0.1:{sg_port}", "--key-file",
                          str(base(tmp_path) / ".api_key")]  # fmt: skip
    assert (proxy.pid_file, proxy.log) == (base(tmp_path) / ".sglang-proxy.pid",
                                           base(tmp_path) / "logs" / "sglang-proxy.log")  # fmt: skip
    argvs = [call.argv for call in m.commands.calls if hasattr(call, "argv")] + [proxy.argv]
    assert not any(key in word for argv in argvs for word in argv)
    assert m.console.texts("say")[:2] == [
        "Stopping llm-old",
        f"Starting {BUILD.title} on SGLang (262144 ctx, on 127.0.0.1:{sg_port}), key check by auth-proxy.py",
    ]
    meta = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    assert (meta["engine"], meta["bind"], meta["engine_port"]) == ("sglang", bind, f"127.0.0.1:{sg_port}")
    assert m.http.unused() == [] and m.commands.unused() == []


# ---------------------------------------------------------------- liveness: either gone, both stopped


@pytest.mark.parametrize("gone", ["container", "proxy"])
def test_either_half_gone_shows_its_tail_then_stops_both_as_wait_ready_does(gone: str, tmp_path: Path) -> None:
    # 1440-1444: the container not running: its last 60 log lines, `docker rm -f` (silent), sg_stop_proxy, `container
    # <name> exited (removed)`; the proxy gone: tail -20 of its log, the same two stops, `auth-proxy.py exited`. The
    # proxy's PID file names a process that is gone in both (the oracle's /proc check fails on this machine).
    m = home_machine(tmp_path)
    log = base(tmp_path) / "logs" / "sglang-proxy.log"
    pid_file = base(tmp_path) / ".sglang-proxy.pid"
    sglang = engine(m)
    sglang.proxy().start()
    m.processes.exit(pid_file)
    log.parent.mkdir(parents=True)
    pid_file.write_text("4242 777\n")
    log.write_text("listening\nupstream gone\n")
    m.commands.answer(RUNNING, "false\n" if gone == "container" else "true\n")
    if gone == "container":
        m.commands.answer(["docker", "logs", "--tail", "60", NAME], "loading\nCUDA error")
    else:
        m.commands.answer(["tail", "-20", str(log)], "listening\nupstream gone\n")
    stops_at_rm: list[int] = []
    m.commands.run_returns(["docker", "rm", "-f", NAME], 0, effect=lambda: stops_at_rm.append(len(m.processes.stops)))

    with pytest.raises(SparkLlmError) as raised:
        serving.wait_ready(m.ctx, model=BUILD.model, served=BUILD.served, engine_name="sglang", must_refuse=[],
                           check_alive=lambda: sglang.check_alive(BUILD, Launch(NAME)),
                           on_fail=lambda: None)  # fmt: skip
    running = "0" if gone == "container" else "1"
    [(status, oracle)] = oracle_calls([call("wait_ready", "sglang", BUILD.model, NAME)],
                                      oracle_env(tmp_path, {"RUNNING": running}), prelude=PRELUDE)  # fmt: skip

    assert status == 1
    assert f"{rendered(m.console.lines)}\nerror: {raised.value}" == oracle
    assert (base(tmp_path).parent / "spark-llm.calls").read_text() == f"rm {NAME}\n"
    assert [(r.argv, r.quiet, r.check) for r in m.commands.runs] == [(["docker", "rm", "-f", NAME], Quiet.ALL, False)]
    assert stops_at_rm == [0]  # the container is removed first, then the proxy stopped
    assert m.processes.stops == [StopCall(pid_file, PROXY_LABEL, PROXY)]


def test_check_alive_passes_while_both_run_and_stops_nothing_itself(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    sglang = engine(m)
    sglang.proxy().start()
    m.commands.answer(RUNNING, "true\n")
    m.commands.answer(RUNNING, "false\n")
    m.commands.answer(RUNNING, "true\n")

    sglang.check_alive(BUILD, Launch(NAME))
    with pytest.raises(EngineExited) as container_gone:
        sglang.check_alive(BUILD, Launch(NAME))
    m.processes.exit(base(tmp_path) / ".sglang-proxy.pid")
    with pytest.raises(EngineExited) as proxy_gone:
        sglang.check_alive(BUILD, Launch(NAME))

    assert container_gone.value.message == f"container {NAME} exited (removed)"
    assert proxy_gone.value.message == "auth-proxy.py exited"
    assert (m.commands.runs, m.processes.stops, m.console.lines) == ([], [], [])


# ---------------------------------------------------------------- stop and status


def test_stop_is_sg_stop_proxy_and_status_is_its_line(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    sglang = engine(m)
    sglang.proxy().start()
    pid_file = base(tmp_path) / ".sglang-proxy.pid"
    pid = m.processes.pid_of(pid_file, PROXY)

    assert sglang.status_lines() == [f"{PROXY_LABEL}: running (pid {pid})"]
    sglang.stop()

    assert m.processes.stops == [StopCall(pid_file, PROXY_LABEL, PROXY)]  # the container: stop_all's sweep
    assert m.commands.runs == []
    assert sglang.status_lines() == [f"{PROXY_LABEL}: not running"]
    assert [(i.pid_file, i.marker, i.label) for i in sglang.identities()] == [(pid_file, PROXY, PROXY_LABEL)]
    assert (sglang.owned_dirs(), sglang.weight_dirs(), sglang.images()) == ([], [], {IMAGE: "pulled"})


@pytest.mark.parametrize("dry_run", [0, 1], ids=["real", "dry"])
def test_stop_all_stops_a_stale_proxy_pid_file_as_the_oracle_does(dry_run: int, tmp_path: Path) -> None:
    # The proxy's PID file as another tool left it, its process gone: native_stop's line, the file removed (or, in a
    # dry run, said to be), as the oracle's stop_all does (docker not installed, pgrep finding no session)
    folder = tmp_path / "sl"
    folder.mkdir()
    (folder / ".sglang-proxy.pid").write_text("4242 777\n")
    prelude = "\n".join(
        [
            "say(){ printf '%s\\n' \"$*\"; }",
            'command(){ if [ "$*" = "-v docker" ]; then return 1; fi; builtin command "$@"; }',
            "pgrep(){ return 1; }",
            "ss(){ :; }",
        ]
    )
    [(status, oracle)] = oracle_calls([f"DRY={dry_run}; stop_all"], {"SPARK_LLM_HOME": str(folder)}, prelude)
    m = machine({"SPARK_LLM_HOME": str(folder)}, dry_run=bool(dry_run))
    m.files.add_file(folder / ".sglang-proxy.pid", "4242 777\n")

    app.lifecycle(m.ctx).stop_all()

    assert status == 0
    assert m.console.texts("say") == oracle.split("\n")
    assert m.files.exists(folder / ".sglang-proxy.pid") == (folder / ".sglang-proxy.pid").exists()


# ---------------------------------------------------------------- the run configuration


@pytest.mark.parametrize(
    "env",
    [{}, {"SG_PORT": "9002", "SG_EXTRA": EXTRA, "CTX": "131072", "BIND": "127.0.0.1"}],
    ids=["default", "settings"],
)
def test_active_json_is_write_actives(env: dict[str, str], tmp_path: Path) -> None:
    # 1600-1602: the image and its ID, sg_flags joined by spaces, the engine's own port, SG_EXTRA as text, and the
    # proxy's SHA-256
    m = home_machine(tmp_path, env)
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:feed\n", repeat=True)
    oracle_state = tmp_path / "oracle-state"
    sglang = engine(m)
    prepared = Prepared(sglang.context(BUILD), sglang.model_args(BUILD))

    ActiveState(m.ctx).write(BUILD, prepared.context, lambda: sglang.run_config(BUILD, prepared, Launch(NAME)))
    [(status, _)] = oracle_calls(
        [f"ACTIVE={oracle_state}/a; ACTIVE_META={oracle_state}/a.json; mkdir -p {oracle_state}; "
         f"write_active {BUILD.model} sglang {NAME}"],
        oracle_env(tmp_path, env),
        prelude=PRELUDE,
    )  # fmt: skip

    assert status == 0
    package = json.loads(m.files.read_text(base(tmp_path) / ".active.json"))
    oracle = json.loads((oracle_state / "a.json").read_text())
    assert package == oracle | {"started": package["started"]}
    assert list(sglang.run_config(BUILD, prepared, Launch(NAME))) == [
        "image", "image_id", "engine_args", "engine_port", "extra", "proxy_sha256",
    ]  # fmt: skip
    assert package["proxy_sha256"] == hashlib.sha256((ORACLE / "auth-proxy.py").read_bytes()).hexdigest()
