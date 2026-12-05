"""SGLang (the image engine.toml pins), in Docker, behind the key proxy (spark-llm.sh: SG_IMAGE and SG_PORT 168-172,
sg_stop_proxy 967, sg_flags and sg_max_ctx 1253-1263, sg_install 1265, sg_start 1267-1279, the CTX check 1538-1540,
check_options 1370-1372, missing_for 1349-1352, wait_ready 1440-1444, write_active 1600-1602, status 1637; engine map
1.8).

SGLang takes its API key only on its command line, so the container publishes 127.0.0.1:SG_PORT only and
auth-proxy.py serves BIND:PORT, refusing any request without the key. The two are one server: either gone, both are
stopped (the container removed, then the proxy). The flags and the context limit are the build's (its options
server_args and model_max_ctx)."""

from spark_llm.core.containers import LABEL, Containers
from spark_llm.core.engine import (
    Engine,
    Identity,
    ImageRole,
    Launch,
    NativeServer,
    Prepared,
    check_max_ctx,
    weights_missing,
)
from spark_llm.core.proxy import KeyProxySidecar
from spark_llm.ports import has_content
from spark_llm.schema import Build

PROXY_LABEL = "SGLang's key proxy"
PROXY_LOG = "sglang-proxy.log"


class SGLang(Engine):
    """The SGLang image (images.server), one container `llm-<model>` on 127.0.0.1:SG_PORT, and its key proxy."""

    def image(self) -> str:
        """SG_IMAGE, pinned by digest."""
        return self.spec.images["server"]

    def port(self) -> str:
        """SG_PORT, as text."""
        return self.setting("SG_PORT")

    def extra(self) -> str:
        """`${SG_EXTRA:-}`: more server arguments, as text."""
        return self.variable("SG_EXTRA")

    def flags(self, build: Build) -> list[str]:
        """sg_flags: the build's server arguments (the recipe's, less the model path, served name, host, port and
        context)."""
        flags = build.options["server_args"]
        assert isinstance(flags, list)  # the option's declared type (engine.toml), checked when the registry loads
        return [str(flag) for flag in flags]

    def proxy(self) -> KeyProxySidecar:
        return KeyProxySidecar(
            self.ctx, pid_name=self.spec.paths["proxy_pid_file"], log_name=PROXY_LOG, upstream_port=self.port()
        )

    # ---------------------------------------------------------------- the contract

    def context(self, build: Build) -> str:
        """CTX, which the model must take: a whole number of at most its own limit (sg_max_ctx: the build's
        model_max_ctx), in a message that names the model."""
        context = self.ctx.settings.ctx
        limit = build.options["model_max_ctx"]
        assert isinstance(limit, int)  # the option's declared type (engine.toml), checked when the registry loads
        check_max_ctx(context, limit, f"CTX={context}: {build.model} takes at most {limit} tokens")
        return context

    def missing(self, build: Build) -> list[str]:
        """missing_for: the weights, the image and auth-proxy.py (no python3 item, unlike veloGB10's)."""
        script = self.proxy().script()
        found = weights_missing(self.ctx, self.model_dir(build))
        if not Containers(self.ctx).image_present(self.image()):
            found.append(f"image {self.image()}")
        if not has_content(self.ctx.files, script):
            found.append(f"auth-proxy.py (beside this script: {script})")
        return found

    def install(self, build: Build) -> None:
        """sg_install: `Image <image> already pulled`, or `run docker pull <image>`."""
        Containers(self.ctx).pull(self.image(), if_absent=True)

    def run_container(self, build: Build, prepared: Prepared) -> str:
        """sg_start's part both modes share: the say line, then `docker run -d` the server on 127.0.0.1:SG_PORT with
        the weights read-only and the build's flags, through `run` (only printed under --dry-run). The docker client
        gets the run's own environment: no key is involved. Returns the container's name."""
        ctx = self.ctx
        ctx.console.say(
            f"Starting {build.title} on SGLang ({prepared.context} ctx, on 127.0.0.1:{self.port()}), key check by "
            "auth-proxy.py"
        )
        name = self.container_name(build)
        argv = [
            "docker", "run", "-d", "--name", name, "--label", LABEL, "--gpus", "all", "--ipc=host",
            "-p", f"127.0.0.1:{self.port()}:8000", "-v", f"{self.model_dir(build)}:/model:ro",
            "--entrypoint", "python3", self.image(), "-m", "sglang.launch_server",
            "--model-path", "/model", "--served-model-name", build.served, *self.flags(build),
            "--context-length", prepared.context, "--host", "0.0.0.0", "--port", "8000", *self.words(self.extra()),
        ]  # fmt: skip
        ctx.cmd.run(argv)
        return name

    def preview(self, build: Build, prepared: Prepared) -> None:
        """sg_start's dry run: SG_PORT not checked (1270), the say line and the `+ docker run ...`, then the proxy's
        line in place of the proxy (1277)."""
        self.run_container(build, prepared)
        settings = self.ctx.settings
        self.ctx.console.say(
            f"(dry run: would start auth-proxy.py on {settings.bind}:{settings.port} in front of "
            f"127.0.0.1:{self.port()})"
        )

    def launch(self, build: Build, prepared: Prepared) -> Launch:
        """sg_start: SG_PORT must be free (10 s), then the container, then its key proxy on BIND:PORT."""
        proxy = self.proxy()
        proxy.ensure_port_free(self.port(), "SG_PORT, SGLang's own")
        name = self.run_container(build, prepared)
        proxy.start()
        return Launch(container=name)

    def check_alive(self, build: Build, launch: Launch) -> None:
        """Either half gone: the container's last 60 log lines (or the proxy's last 20), then the container removed
        and the proxy stopped, then the error (`container <name> exited (removed)`, `auth-proxy.py exited`)."""
        name = launch.container or self.container_name(build)
        Containers(self.ctx).check_running(name, remove=True, cleanup=self.stop)
        self.proxy().check_alive(lambda: self._stop_both(name))

    def _stop_both(self, name: str) -> None:
        """What wait_ready stops when the proxy is gone: `docker rm -f <name> >/dev/null 2>&1 || true`, then
        sg_stop_proxy."""
        Containers(self.ctx).remove(name, silent=True)
        self.stop()

    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        """write_active's sglang keys: the image and its ID, the flags (sg_flags joined by spaces), the engine's own
        port, the extra arguments and the proxy's SHA-256."""
        image = self.image()
        return {
            "image": image,
            "image_id": Containers(self.ctx).image_id(image),
            "engine_args": " ".join(self.flags(build)),
            "engine_port": f"127.0.0.1:{self.port()}",
            "extra": self.extra(),
            "proxy_sha256": self.proxy().sha256(),
        }

    def stop(self) -> None:
        """sg_stop_proxy: the proxy only (the container goes with stop_all's sweep)."""
        self.proxy().stop(PROXY_LABEL)

    def status_lines(self) -> list[str]:
        """native_status of the proxy (the container is in the shared Containers block)."""
        return [NativeServer(self.ctx, self.proxy_identity()).status_line()]

    def images(self) -> dict[str, ImageRole]:
        return {self.image(): "pulled"}

    def proxy_identity(self) -> Identity:
        return Identity(self.proxy().pid_file, KeyProxySidecar.MARKER, PROXY_LABEL)

    def identities(self) -> list[Identity]:
        return [self.proxy_identity()]


ENGINE = SGLang
