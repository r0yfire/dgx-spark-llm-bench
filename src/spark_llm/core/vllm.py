"""The pieces the three vLLM engines share (vllm, vllm-flash, vllm-myllmbox): their base (VllmEngine, whose real
start writes the middleware), the key-checking middleware every vLLM server here loads, the image's own PYTHONPATH kept
behind it and the server's version for the run config (spark-llm.sh vllm_auth_module 984-1035, image_pythonpath
1036-1038, the `vllm_version` of write_active 1576/1595/1599); and the config.json correction of RedHatAI's NVFP4
build, which only the vllm engine uses (vllm_config_fix 1045-1067).

vLLM's own key check (VLLM_API_KEY) guards only /v1, /v2, /inference and /cohere, so POST /invocations would serve
inference without the key. The middleware below, written into the state folder, mounted read-only into the container
and loaded with `--middleware spark_llm_auth.RequireApiKey`, requires it on every route but the health probes."""

import json
from pathlib import Path

from spark_llm.core.apikey import ApiKey
from spark_llm.core.context import Ctx
from spark_llm.core.engine import Engine, Prepared
from spark_llm.core.serving import probe_host
from spark_llm.errors import SparkLlmError
from spark_llm.schema import Build

# Where the middleware is mounted in the container, the module it is loaded as, and the variable it reads the key from
# (`-e VLLM_API_KEY` copies it from the environment of the docker run).
MOUNT = "/opt/spark-llm-auth"
MIDDLEWARE = "spark_llm_auth.RequireApiKey"
KEY_VARIABLE = "VLLM_API_KEY"
VERSION_TIMEOUT_S = 5  # kcurl --max-time 5 .../version

# What vllm_auth_module writes, byte for byte (its here-document, spark-llm.sh 986-1034). It is kept here as text, not
# as a .py file of the package: the package never imports it, and as a module of its own it would be linted and
# type-checked as package code, which it is not (tests/unit/test_vllm.py compares it with what the oracle writes).
MODULE = '''\
"""Bearer-key gate in front of every vLLM route (written by spark-llm.sh, loaded with --middleware).

vLLM's own key check covers only /v1, /v2, /inference and /cohere; POST /invocations (the SageMaker
route) serves inference without it. This ASGI middleware requires "Authorization: Bearer $VLLM_API_KEY"
on every HTTP and WebSocket request except the health probes /health and /ping, and CORS preflights
(OPTIONS, which reach no handler). It refuses to load without a key.
"""
import hmac
import os

OPEN_PATHS = frozenset({"/health", "/ping"})


class RequireApiKey:
    def __init__(self, app):
        key = os.environ.get("VLLM_API_KEY", "")
        if not key:
            raise RuntimeError("spark_llm_auth: VLLM_API_KEY is empty; refusing to serve without a key")
        self.app = app
        self.key = key.encode()

    def _authorized(self, scope):
        for name, value in scope.get("headers") or ():
            if name.lower() == b"authorization":
                scheme, _, token = value.strip().partition(b" ")
                return scheme.lower() == b"bearer" and hmac.compare_digest(token.strip(), self.key)
        return False

    async def __call__(self, scope, receive, send):
        kind = scope.get("type")
        if kind not in ("http", "websocket") or (kind == "http" and scope.get("method") == "OPTIONS"):
            return await self.app(scope, receive, send)
        path, root = scope.get("path") or "", scope.get("root_path") or ""
        if root and path.startswith(root):
            path = path[len(root):] or "/"
        if path in OPEN_PATHS or self._authorized(scope):
            return await self.app(scope, receive, send)
        if kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = b'{"error":"Unauthorized"}'
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode()),
                                (b"www-authenticate", b"Bearer")]})
        await send({"type": "http.response.body", "body": body})
'''


def auth_dir(ctx: Ctx) -> Path:
    """The folder the middleware is written to and mounted from: `$BASE/vllm-auth`."""
    return ctx.paths.home / "vllm-auth"


def auth_volume(ctx: Ctx) -> str:
    """The docker `-v` value that mounts the middleware read-only: `$BASE/vllm-auth:/opt/spark-llm-auth:ro`."""
    return f"{auth_dir(ctx)}:{MOUNT}:ro"


def pythonpath_env(image_pythonpath: str) -> str:
    """The docker `-e` value that puts the middleware first on the container's PYTHONPATH, the image's own kept
    behind it: `PYTHONPATH=/opt/spark-llm-auth${pp:+:$pp}`."""
    return f"PYTHONPATH={MOUNT}" + (f":{image_pythonpath}" if image_pythonpath else "")


def key_gate_flags(ctx: Ctx, image_pythonpath: str) -> str:
    """The key gate as one string of Docker flags, for a recipe script that splits its Docker flags on white space
    (vf_start's DOCKER_EXTRA 1145, vm_recipe's docker_args 1197; engine map S9): the middleware's read-only mount, the
    key by name only (copied from the script's environment) and PYTHONPATH with the image's own behind ours, in that
    order: `-v $BASE/vllm-auth:/opt/spark-llm-auth:ro -e VLLM_API_KEY -e PYTHONPATH=/opt/spark-llm-auth${pp:+:$pp}`."""
    return f"-v {auth_volume(ctx)} -e {KEY_VARIABLE} -e {pythonpath_env(image_pythonpath)}"


def write_auth_module(ctx: Ctx) -> None:
    """vllm_auth_module: (re)write the middleware as `$BASE/vllm-auth/spark_llm_auth.py` (`mkdir -p`, then
    `cat >`). A start writes it before stopping what runs, and never under --dry-run."""
    folder = auth_dir(ctx)
    ctx.files.mkdir(folder)
    ctx.files.write_text(folder / "spark_llm_auth.py", MODULE)


class VllmEngine(Engine):
    """A vLLM engine (vllm, vllm-flash, vllm-myllmbox): its container loads the key-checking middleware, which every
    real start of one (re)writes before anything is stopped (spark-llm.sh 1546: `vllm|vllm-flash|vllm-myllmbox)
    vllm_auth_module`; checkpoint 4, F4)."""

    def prepare(self, build: Build, prepared: Prepared) -> Prepared:
        """A real start's step before stop_all: (re)write the key-checking middleware the container mounts, and
        nothing else (a recipe copy or a config fix comes after stop_all, in the launch: G14)."""
        write_auth_module(self.ctx)
        return prepared


def image_pythonpath(ctx: Ctx, image: str) -> str:
    """The PYTHONPATH `image` sets, "" when it sets none (or Docker does not know the image): the first line of
    `docker image inspect -f '{{range .Config.Env}}{{println .}}{{end}}'` that starts with `PYTHONPATH=`, less that
    (`sed -n 's/^PYTHONPATH=//p' | head -1`)."""
    argv = ["docker", "image", "inspect", "-f", "{{range .Config.Env}}{{println .}}{{end}}", image]
    for line in ctx.cmd.query(argv).stdout.split("\n"):
        if line.startswith("PYTHONPATH="):
            return line.removeprefix("PYTHONPATH=")
    return ""


def server_version(ctx: Ctx) -> str:
    """What the server at BIND:PORT answers on /version, with the key, as the run config records it:
    `$(kcurl -fs --max-time 5 "http://$(probe_host "$BIND"):$PORT/version" 2>/dev/null || true)`. curl -f prints
    nothing for a status of 400 or more (or no answer at all), and otherwise what came, a body cut short too; `$(...)`
    drops the trailing newlines. The JSON is unwrapped where the run config is written. Never under --dry-run (the key
    is read)."""
    url = f"http://{probe_host(ctx.settings.bind)}:{ctx.settings.port}/version"
    response = ctx.http.get(url, key=ApiKey(ctx).read(), timeout=VERSION_TIMEOUT_S)
    return response.body.rstrip("\n") if 0 < response.status < 400 else ""


def _clear_actorder(conf: object) -> int:
    """vllm_config_fix's correction, in its own expressions: clear `actorder` "static" or "weight" on every weights
    or input_activations group not quantized by group or tensor_group; how many it cleared."""
    if not isinstance(conf, dict):
        raise TypeError(f"'{type(conf).__name__}' object has no attribute 'get'")
    quant = conf.get("quantization_config") or conf.get("text_config", {}).get("quantization_config") or {}
    cleared = 0
    for group in (quant.get("config_groups") or {}).values():
        for args in (group.get("weights"), group.get("input_activations")):
            if (
                args
                and args.get("actorder") in ("static", "weight")
                and args.get("strategy") not in ("group", "tensor_group")
            ):
                args["actorder"] = None
                cleared += 1
    return cleared


def config_fix(ctx: Ctx, build: Build) -> Path | None:
    """vllm_config_fix for a build on vllm: the path of a corrected copy of its config.json, or None when it needs
    none. The vLLM image's compressed-tensors refuses activation ordering on a group not quantized by group or
    tensor_group; RedHatAI's NVFP4 records `actorder` "static" on its FP8 per-channel group, an option that does not
    change the quantization format. The copy, `$BASE/vllm-config/<model>-config.json`, has those flags cleared and
    nothing else changed (`json.dump(..., indent=2)`), and is mounted over the original, which stays as downloaded.
    Before the download (no config.json) it is None and nothing is touched; with no correction needed an earlier copy is
    removed. Under --dry-run it writes and removes nothing but still returns the path, which the printed docker run
    mounts (spark-llm.sh 1046: the oracle passes $DRY to it; engine map G1). A config.json it cannot open or parse
    fails with `cannot read <path>: <reason>`, where the oracle's python3 prints a traceback (both status 1; listed:
    differences.toml, config-fix-unreadable). Its one caller is the vllm engine's launch (engines/vllm; vllm_start
    1489): the plan keeps it here, beside the other vLLM pieces."""
    source = ctx.paths.models / build.folder / "config.json"
    fixed = ctx.paths.home / "vllm-config" / f"{build.model}-config.json"
    dry = ctx.settings.dry_run
    if not ctx.files.exists(source):  # not downloaded yet (a dry run can get here)
        return None
    try:
        conf = json.loads(ctx.files.read_text(source))
        cleared = _clear_actorder(conf)
    except OSError as error:  # open() fails: a folder there, no permission (the oracle's python3 stops too)
        raise SparkLlmError(f"cannot read {source}: {error.strerror or error}") from None
    except (ValueError, AttributeError, TypeError) as error:  # what the oracle's python3 would stop on
        raise SparkLlmError(f"cannot read {source}: {error}") from None
    if cleared:
        if not dry:
            ctx.files.mkdir(fixed.parent)
            ctx.files.write_text(fixed, json.dumps(conf, indent=2))
        return fixed
    if not dry and ctx.files.exists(fixed):
        ctx.files.remove(fixed)
    return None
