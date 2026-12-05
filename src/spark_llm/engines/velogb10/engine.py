"""veloGB10's native release, behind the key proxy (spark-llm.sh: the CTX check 1528-1530, missing_for 1332-1336,
vg_install 922-938, vg_start 951-965, vg_stop 966, vg_served_ctx and vg_check_ctx 969-979, wait_ready 1432-1434,
write_active 1603-1604, status 1636; engine map 1.4).

The engine has no API-key option, so it listens on 127.0.0.1:VG_PORT only and auth-proxy.py serves BIND:PORT,
refusing any request without the key. The two are one server: either gone, both are stopped (the proxy first)."""

import json
from pathlib import Path

from spark_llm.core.allowlists import native_env
from spark_llm.core.apikey import ApiKey
from spark_llm.core.downloads import Downloads
from spark_llm.core.engine import Engine, Identity, Launch, NativeServer, Prepared, check_max_ctx
from spark_llm.core.proxy import KeyProxySidecar
from spark_llm.core.pythons import system_python3
from spark_llm.core.serving import answered, probe_host, show_log_tail
from spark_llm.errors import EngineExited
from spark_llm.schema import Build

LABEL = "veloGB10"
PROXY_LABEL = "veloGB10's key proxy"
PROXY_LOG = "velogb10-proxy.log"
ENGINE_TAIL = 40  # tail -40 of the engine's log when it is gone
PROXY_TAIL = 20  # tail -20 of the proxy's
MODELS_TIMEOUT_S = 10  # vg_served_ctx: kcurl --max-time 10


class VeloGB10(Engine):
    """veloGB10 (pins: version, tarball_sha256, releases), the engine on 127.0.0.1:VG_PORT and its key proxy."""

    @property
    def version(self) -> str:
        return self.spec.pins["version"]

    @property
    def tarball(self) -> str:
        """VG_TARBALL: velogb10-<version>-gb10-sm121.tar.gz."""
        return f"velogb10-{self.version}-gb10-sm121.tar.gz"

    @property
    def folder(self) -> Path:
        """VG_DIR."""
        return self.path("folder")

    @property
    def binary(self) -> Path:
        """vg_bin: the release's server, which is also the engine's marker (VG_MARK)."""
        return self.folder / "velogb10" / "gb10_inference"

    def port(self) -> str:
        """VG_PORT, as text."""
        return self.setting("VG_PORT")

    def prefix_cache(self) -> str:
        return self.setting("VG_PREFIX_CACHE")

    def engine_identity(self) -> Identity:
        return Identity(self.path("pid_file"), str(self.binary), LABEL)

    def proxy(self) -> KeyProxySidecar:
        return KeyProxySidecar(
            self.ctx, pid_name=self.spec.paths["proxy_pid_file"], log_name=PROXY_LOG, upstream_port=self.port()
        )

    def proxy_identity(self) -> Identity:
        return Identity(self.proxy().pid_file, KeyProxySidecar.MARKER, PROXY_LABEL)

    def log(self, build: Build) -> Path:
        """The engine's log: logs/velogb10-<model>.log."""
        return self.ctx.paths.logs / f"velogb10-{build.model}.log"

    # ---------------------------------------------------------------- the contract

    def context(self, build: Build) -> str:
        """CTX, which veloGB10 must hold: a whole number of at most its native window (VG_MAX_CTX)."""
        context = self.ctx.settings.ctx
        limit = self.spec.max_ctx or 0
        check_max_ctx(context, limit, f"CTX={context}: veloGB10 serves at most {limit} tokens of this model")
        return context

    def missing(self, build: Build) -> list[str]:
        """missing_for: the weights, the release, auth-proxy.py and the python3 it runs on."""
        files = self.ctx.files
        folder = self.model_dir(build)
        script = self.proxy().script()
        found = []
        if not self._has_content(folder / "config.json"):
            found.append(f"weights ({folder})")
        if not files.is_executable(self.binary):
            found.append(f"veloGB10 {self.version}")
        if not self._has_content(script):
            found.append(f"auth-proxy.py (beside this script: {script})")
        if system_python3(self.ctx) is None:
            found.append("python3 (auth-proxy.py runs on it)")
        return found

    def _has_content(self, path: Path) -> bool:
        """`[ -s path ]`."""
        files = self.ctx.files
        return files.exists(path) and (files.is_dir(path) or files.size(path) > 0)

    def install(self, build: Build) -> None:
        """vg_install: nothing when the release is there; else curl and sha256sum must be, and the pinned tarball is
        fetched, checked against its SHA-256 and unpacked (Downloads.release)."""
        console = self.ctx.console
        if self.ctx.files.is_executable(self.binary):
            console.say(f"veloGB10 {self.version} already installed")
            return
        downloads = Downloads(self.ctx)
        downloads.need("curl", "sha256sum")
        console.say(f"Installing veloGB10 {self.version} (native, GB10 only)")
        url = f"{self.spec.pins['releases']}/{self.version}/{self.tarball}"
        downloads.release(
            url, self.spec.pins["tarball_sha256"], self.folder, expect=self.binary, name=LABEL, version=self.version
        )

    def preview(self, build: Build, prepared: Prepared) -> None:
        """vg_start's dry run: one line, neither process started and VG_PORT not checked."""
        settings = self.ctx.settings
        self.ctx.console.say(
            f"(dry run: would serve {self.model_dir(build)} on veloGB10 {self.version} at 127.0.0.1:{self.port()} "
            f"({prepared.context} ctx, prefix cache {self.prefix_cache()}), behind auth-proxy.py on "
            f"{settings.bind}:{settings.port})"
        )

    def launch(self, build: Build, prepared: Prepared) -> Launch:
        """vg_start: VG_PORT must be free (10 s), then the engine from its release folder on 127.0.0.1:VG_PORT with
        the guide's one-GB10 flags, in the native servers' environment, then its key proxy on BIND:PORT."""
        ctx = self.ctx
        proxy = self.proxy()
        proxy.ensure_port_free(self.port(), "VG_PORT, veloGB10's own")
        ctx.console.say(
            f"Starting {build.title} on veloGB10 {self.version} ({prepared.context} ctx, prefix cache "
            f"{self.prefix_cache()}), key check by auth-proxy.py"
        )
        argv = [
            "env", "-C", str(self.folder / "velogb10"), str(self.binary), "--server",
            "--model-dir", str(self.model_dir(build)), "--host", "127.0.0.1", "--port", self.port(),
            "--max-seq-len", prepared.context, "--max-batch", "1", "--mtp", "auto", "--ple-ram", "auto",
            "--prefix-cache", self.prefix_cache(), "--served-model-name", build.served, "--no-update-check",
            *self.words(self.variable("VG_EXTRA")),
        ]  # fmt: skip
        NativeServer(ctx, self.engine_identity()).launch(argv, env=native_env(ctx.settings.env), log=self.log(build))
        proxy.start()
        return Launch()

    def check_alive(self, build: Build, launch: Launch) -> None:
        """Either process gone: its log's tail, then both stopped (vg_stop), then the error."""
        if not NativeServer(self.ctx, self.engine_identity()).alive():
            log = self.log(build)
            raise EngineExited("veloGB10 exited", lambda: show_log_tail(self.ctx, log, ENGINE_TAIL), self.stop)
        proxy = self.proxy()
        if not proxy.alive():
            raise EngineExited("auth-proxy.py exited", lambda: proxy.show_log_tail(PROXY_TAIL), self.stop)

    def served_ctx(self) -> str:
        """vg_served_ctx: `max_model_len` of the first model /v1/models lists, as python's print gives it, or ""
        when the server does not answer or the answer is not that (`kcurl -fs --max-time 10 ... | python3 -c ...
        2>/dev/null || true`)."""
        settings = self.ctx.settings
        url = f"http://{probe_host(settings.bind)}:{settings.port}/v1/models"
        response = self.ctx.http.get(url, key=ApiKey(self.ctx).read(), timeout=MODELS_TIMEOUT_S)
        if not answered(response):
            return ""
        try:
            value = json.loads(response.body)["data"][0].get("max_model_len", "")
        except Exception:  # the oracle's python3 fails, and 2>/dev/null || true leaves nothing
            return ""
        return str(value).rstrip("\n")  # print(...) inside $(...)

    def after_ready(self, build: Build, prepared: Prepared) -> None:
        """vg_check_ctx: veloGB10 serves a shorter context when one lane of CTX does not fit, without refusing."""
        served = self.served_ctx()
        if served.isascii() and served.isdigit() and int(served) < int(prepared.context):
            self.ctx.console.say(
                f"WARNING: veloGB10 serves {served} tokens, not the {prepared.context} asked for: one lane of "
                f"{prepared.context} did not fit (see {self.log(build)})"
            )

    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        """write_active's velogb10 keys, the served context asked again."""
        return {
            "vg_version": self.version,
            "vg_sha256": self.spec.pins["tarball_sha256"],
            "prefix_cache": self.prefix_cache(),
            "served_ctx": self.served_ctx(),
            "engine_port": f"127.0.0.1:{self.port()}",
            "proxy_sha256": self.proxy().sha256(),
            "extra": self.variable("VG_EXTRA"),
        }

    def stop(self) -> None:
        """vg_stop: the proxy first, then the engine."""
        self.proxy().stop(PROXY_LABEL)
        NativeServer(self.ctx, self.engine_identity()).stop()

    def status_lines(self) -> list[str]:
        """native_status of the engine, then of its proxy (the reverse of the stop's order)."""
        return [NativeServer(self.ctx, identity).status_line() for identity in self.identities()]

    def owned_dirs(self) -> list[Path]:
        return [self.folder]

    def identities(self) -> list[Identity]:
        return [self.engine_identity(), self.proxy_identity()]


ENGINE = VeloGB10
