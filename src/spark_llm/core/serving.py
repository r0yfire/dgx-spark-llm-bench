"""Readiness and the key check: wait until a started server answers, then prove it refuses requests without the key
(spark-llm.sh probe_host, public_host, chat_body, probe_body, noauth_status, auth_check, wait_ready: 1388-1458); and
where other machines and the benchmarks' containers reach the server (public_host; lan_address, which Cybench's
write_env, 1735, and aider-polyglot.sh's host_ip, 165, share).

These work over plain values (the served name, the engine's name, the routes it must refuse, its liveness check); the
engines are wired into them by the start (Task 13)."""

import re
from collections.abc import Callable, Sequence
from pathlib import Path

from spark_llm.core.apikey import ApiKey
from spark_llm.core.context import Ctx
from spark_llm.core.shellwords import lines, words
from spark_llm.errors import CommandFailed, EngineExited, SparkLlmError
from spark_llm.ports import CommandResult, HttpResponse

WAITING = "Waiting for the server (first start can take 10+ minutes: weights load, kernels compile)"
# The key the probes send as a wrong one (noauth_status); not a secret.
WRONG_KEY = "spark-llm-probe-wrong-key"
# Routes that must refuse a request without a valid key on every engine; an engine adds its own (EngineSpec
# .must_refuse_extra: /invocations on the vLLM engines).
MUST_ROUTES = ("/v1/chat/completions",)
# Other inference routes: each must refuse, or not exist. /invocations is one unless the engine must refuse it.
MAY_ROUTES = (
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/embeddings",
    "/completion",
    "/completions",
    "/invocations",
)
REFUSED = (401, 403)
ABSENT = (404, 405)
PROBE_TIMEOUT_S = 60  # noauth_status: curl --max-time 60
MODELS_TIMEOUT_S = 5  # kcurl --max-time 5 .../v1/models
CHAT_TIMEOUT_S = 600  # kcurl --max-time 600 .../v1/chat/completions
ROUTE = ["ip", "-4", "route", "get", "1.1.1.1"]  # the route out, whose `src` is this host's LAN address
HOSTNAME_I = ["hostname", "-I"]
_SOURCE = re.compile(r".* src ([0-9.]*).*")  # sed -n 's/.* src \([0-9.]*\).*/\1/p': the last ` src ` of a line


def probe_host(bind: str) -> str:
    """Where to reach a server listening on `bind` from this machine."""
    return "127.0.0.1" if bind == "0.0.0.0" else bind


def public_host(ctx: Ctx) -> str:
    """Where other machines reach the server: BIND, or for every interface the first address `hostname -I` prints
    (`hostname -I | awk '{print $1}'`: the first field of each line, the trailing newlines dropped). hostname's stderr
    stays on the terminal, and its status is not looked at (the oracle prints it inside say's argument)."""
    if ctx.settings.bind != "0.0.0.0":
        return ctx.settings.bind
    return _first_fields(_hostname_addresses(ctx).stdout)


def lan_address(ctx: Ctx) -> str:
    """This host's LAN address, where a benchmark's container reaches a server listening on every interface
    (Cybench's write_env, aider-polyglot.sh's host_ip): `$(ip -4 route get 1.1.1.1 2>/dev/null | sed -n 's/.* src
    \\([0-9.]*\\).*/\\1/p')`, else, when that printed nothing, `$(hostname -I | awk '{print $1}')`, each as `$(...)`
    keeps it (every line's match or first field, the trailing newlines dropped); "" when neither gives one. Either
    failing ends the run with its status (CommandFailed, shown), as set -e and pipefail end both scripts in that
    assignment: ip's message dropped, hostname's on the terminal."""
    routed = ctx.cmd.query(ROUTE)
    if routed.returncode != 0:
        raise CommandFailed(ROUTE, routed.returncode, "", shown=True)
    sources = [match.group(1) for line in lines(routed.stdout) if (match := _SOURCE.fullmatch(line))]
    found = "\n".join(sources).rstrip("\n")
    if found:
        return found
    listed = _hostname_addresses(ctx)
    if listed.returncode != 0:
        raise CommandFailed(HOSTNAME_I, listed.returncode, "", shown=True)
    return _first_fields(listed.stdout)


def _hostname_addresses(ctx: Ctx) -> CommandResult:
    """`hostname -I`, its stderr on the terminal."""
    return ctx.cmd.query(HOSTNAME_I, show_stderr=True)


def _first_fields(output: str) -> str:
    """`| awk '{print $1}'` in `$(...)`: the first field of each line (blanks around fields dropped; "" for a blank
    line), the trailing newlines dropped."""
    return "\n".join((words(line) or [""])[0] for line in lines(output)).rstrip("\n")


def show_log_tail(ctx: Ctx, log: Path, lines: int) -> None:
    """`tail -<lines> <log>` as the oracle runs it when a server it waits for is gone (spark-llm.sh 1429-1434, 1444):
    the program writes the end of the log to the terminal itself, so it comes out exactly as tail prints it (a last
    line without a newline stays so, bytes that are not UTF-8 stay as they are), and a missing log gets tail's own
    message on stderr. Its status is not looked at: the run fails next anyway."""
    ctx.cmd.query(["tail", f"-{lines}", str(log)], show_stdout=True, show_stderr=True)


def chat_body(served: str) -> str:
    """A one-token chat completion for the served model `served` (chat_body)."""
    return f'{{"model":"{served}","messages":[{{"role":"user","content":"ping"}}],"max_tokens":1}}'


def probe_body(served: str) -> str:
    """One body valid on every inference route probed, so an open route shows up as 200 (probe_body)."""
    return (
        f'{{"model":"{served}","messages":[{{"role":"user","content":"ping"}}],"prompt":"ping","input":"ping",'
        '"max_tokens":1,"n_predict":1}'
    )


def auth_check(
    ctx: Ctx,
    *,
    served: str,
    engine_name: str,
    must_refuse: Sequence[str],
    base_url: str,
    on_fail: Callable[[], None],
) -> None:
    """Prove the key is enforced: POST without a key, then with a wrong one, to /v1/chat/completions and the routes
    in `must_refuse` (each must answer 401 or 403), then to every other inference route (each must refuse, or answer
    404 or 405). Anything else is listed on stderr, `on_fail` stops the server (the oracle's stop_all), and the run
    fails."""
    must = list(dict.fromkeys([*MUST_ROUTES, *must_refuse]))
    may = [route for route in MAY_ROUTES if route not in must]
    body = probe_body(served)
    bad = []
    for route in must + may:
        for sent in ("none", "wrong"):
            key = WRONG_KEY if sent == "wrong" else None
            status = ctx.http.post_json(base_url + route, body, key=key, timeout=PROBE_TIMEOUT_S).status
            if status in REFUSED or (route in may and status in ABSENT):
                continue
            bad.append(f"POST {route} with {sent} key -> HTTP {status:03d}")
    if bad:
        for line in bad:
            ctx.console.warn(f"  {line}")
        ctx.console.warn(
            f"error: the {engine_name} server did not refuse requests without a valid key (expected 401/403); "
            "stopping it"
        )
        on_fail()
        raise SparkLlmError(f"stopped the {engine_name} server: it served requests without a valid key")
    ctx.console.say(
        f"Auth check passed: requests without a valid key are refused ({' '.join(must)} and other inference paths)"
    )


def answered(response: HttpResponse) -> bool:
    """What `curl -fs` takes for a success: a status below 400 (a redirect too: it is not followed) and the whole
    body (a body cut short fails curl, with 18, 28 or 56)."""
    return 0 < response.status < 400 and not response.incomplete


def _serving(ctx: Ctx, url: str, served: str, api_key: ApiKey) -> bool:
    """One readiness round's probes, each kcurl -fs with the key: listening first (the models list), then one real
    one-token completion, asked only once the list came."""
    models = ctx.http.get(f"{url}/v1/models", key=api_key.read(), timeout=MODELS_TIMEOUT_S)
    if not answered(models):
        return False
    chat = ctx.http.post_json(
        f"{url}/v1/chat/completions", chat_body(served), key=api_key.read(), timeout=CHAT_TIMEOUT_S
    )
    return answered(chat)


def wait_ready(
    ctx: Ctx,
    *,
    model: str,
    served: str,
    engine_name: str,
    must_refuse: Sequence[str],
    check_alive: Callable[[], None],
    on_fail: Callable[[], None],
    timeout_s: float = 1800,
    poll_s: float = 10,
) -> None:
    """Wait for the server on PORT to answer, then check the key (auth_check, with `must_refuse` and `on_fail`) and
    say where it is ready. Each round, every `poll_s` seconds for up to `timeout_s`: `check_alive` first, then
    /v1/models, then a one-token chat completion of `served` (a front end can list models before its engine has
    loaded), both with the key. `check_alive` raises EngineExited when the server is gone: the tail of its log is
    shown, its cleanup runs, then the run fails with its message (the oracle's order, spark-llm.sh 1428-1444).
    `model` and `engine_name` name the build in the messages."""
    url = f"http://{probe_host(ctx.settings.bind)}:{ctx.settings.port}"
    api_key = ApiKey(ctx)
    ctx.console.say(WAITING)
    deadline = ctx.clock.monotonic() + timeout_s
    while ctx.clock.monotonic() < deadline:
        try:
            check_alive()
        except EngineExited as exited:
            if exited.show_tail is not None:
                exited.show_tail()
            if exited.cleanup is not None:
                exited.cleanup()
            raise SparkLlmError(exited.message) from None
        if _serving(ctx, url, served, api_key):
            auth_check(
                ctx, served=served, engine_name=engine_name, must_refuse=must_refuse, base_url=url, on_fail=on_fail
            )
            ctx.console.say(
                f"Ready: http://{public_host(ctx)}:{ctx.settings.port}/v1  (model: {served}, engine: {engine_name})"
            )
            return
        ctx.clock.sleep(poll_s)
    raise SparkLlmError(f"timed out waiting for {model} on {engine_name}")
