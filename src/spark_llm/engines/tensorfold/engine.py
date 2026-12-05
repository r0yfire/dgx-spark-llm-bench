"""TensorFold's native release (spark-llm.sh: TF_* 129-137, check_options 1366, missing_for 1328-1331, tf_bin and
tf_install 849-869, tf_model_path, tf_env and tf_prompt_cache 871-892, tf_start 894-905, native_stop 1476, wait_ready
1431, write_active 1589-1591, status 1635; engine map 1.3).

One server, started from the release folder's binary on BIND:PORT with the key file as its own option. What a model
needs comes from its build: the subfolder its include names (the model path), the DFlash2 drafter, the prompt cache
size and the engine's own variables, which go through `env` on the command line because the native servers'
environment (scrub_env) passes no TF_* variable."""

from pathlib import Path

from spark_llm.core.allowlists import native_env
from spark_llm.core.downloads import Downloads
from spark_llm.core.engine import (
    Engine,
    ExtraDownload,
    Identity,
    Launch,
    NativeServer,
    Prepared,
    dflash2_drafter,
    weights_missing,
)
from spark_llm.core.serving import show_log_tail
from spark_llm.errors import EngineExited, SparkLlmError
from spark_llm.ports import has_content
from spark_llm.schema import Build

LABEL = "TensorFold"
LOG_TAIL = 40  # tail -40 of its log when it is gone


class TensorFold(Engine):
    """TensorFold (pins: tarball_sha256 of the default TF_VERSION, releases), one native server on BIND:PORT."""

    @property
    def version(self) -> str:
        """TF_VERSION (`${TF_VERSION:-1.3.6}`)."""
        return self.setting("TF_VERSION")

    @property
    def folder(self) -> Path:
        """TF_DIR."""
        return self.path("folder")

    @property
    def release(self) -> str:
        """The release's name, which its tarball and the folder it unpacks to share."""
        return f"tensorfold-{self.version}-linux-aarch64"

    @property
    def binary(self) -> Path:
        """tf_bin: the release's server."""
        return self.folder / self.release / "bin" / "tensorfold-native"

    def sha256(self) -> str:
        """TF_SHA256 in effect: the setting, or, when it is empty and TF_VERSION is its default, the pinned SHA-256
        of that version's tarball; else empty (spark-llm.sh 134)."""
        given = self.setting("TF_SHA256")
        if given or self.version != self.ctx.registry.setting("TF_VERSION").default:
            return given
        return self.spec.pins["tarball_sha256"]

    def extra(self) -> str:
        """`${TF_EXTRA:-}`: more server arguments, as text."""
        return self.variable("TF_EXTRA")

    def model_path(self, build: Build) -> Path:
        """tf_model_path: the build's folder, or, when its include (the patterns joined by commas, as the oracle's
        column holds them) has a `/`, the subfolder named by what comes before the first one."""
        include = ",".join(build.include)
        folder = self.model_dir(build)
        return folder / include.split("/", 1)[0] if "/" in include else folder

    def prompt_cache(self, build: Build) -> str:
        """tf_prompt_cache: the --prompt-cache-gib value, TF_PROMPT_CACHE_GIB when it is set, else the build's
        option prompt_cache_gib; "" for TensorFold's own default."""
        gib = self.setting("TF_PROMPT_CACHE_GIB") or build.options.get("prompt_cache_gib", "")
        return str(gib)

    def engine_env(self, build: Build) -> list[str]:
        """tf_env: the build's engine variables (its option engine_env), as `NAME=VALUE` words for `env`."""
        variables = build.options.get("engine_env", {})
        assert isinstance(variables, dict)  # the option's declared type (engine.toml), checked when the registry loads
        return [f"{name}={value}" for name, value in variables.items()]

    def log(self, build: Build) -> Path:
        """Its log: logs/tensorfold-<model>.log."""
        return self.ctx.paths.logs / f"tensorfold-{build.model}.log"

    def identity(self) -> Identity:
        """Its PID file, and TF_MARK: TF_DIR with a trailing slash (`$TF_DIR/`), which its executable's path holds."""
        return Identity(self.path("pid_file"), f"{self.folder}/", LABEL)

    def _shown(self, gib: str) -> str:
        return f"{gib} GiB" if gib else "TensorFold's default"

    # ---------------------------------------------------------------- the contract

    def extra_downloads(self, build: Build) -> list[ExtraDownload]:
        """needs_drafter: the build's DFlash2 drafter, after its weights."""
        drafter = dflash2_drafter(self.ctx, build)
        return [] if drafter is None else [drafter]

    def missing(self, build: Build) -> list[str]:
        """missing_for: the weights (a config.json with something in it at the model path), the release, and the
        DFlash2 drafter of a build that has one."""
        found = weights_missing(self.ctx, self.model_path(build))
        if not self.ctx.files.is_executable(self.binary):
            found.append(f"{LABEL} {self.version}")
        drafter = dflash2_drafter(self.ctx, build)
        if drafter is not None and not has_content(self.ctx.files, drafter.local_dir / "config.json"):
            found.append(f"{drafter.label} ({drafter.local_dir})")
        return found

    def install(self, build: Build) -> None:
        """tf_install: nothing when the release is there; else curl and sha256sum must be, the SHA-256 in effect must
        be one (another TF_VERSION needs its own TF_SHA256), and the tarball is fetched, checked against it and
        unpacked (Downloads.release)."""
        console = self.ctx.console
        if self.ctx.files.is_executable(self.binary):
            console.say(f"{LABEL} {self.version} already installed")
            return
        downloads = Downloads(self.ctx)
        downloads.need("curl", "sha256sum")
        sha256 = self.sha256()
        problem = self.ctx.registry.setting("TF_SHA256").problem(sha256, {"TF_VERSION": self.version})
        if problem is not None:
            raise SparkLlmError(problem)
        console.say(f"Installing {LABEL} {self.version} (native, CUDA kernels embedded)")
        url = f"{self.spec.pins['releases']}/v{self.version}/{self.release}.tar.gz"
        downloads.release(url, sha256, self.folder, expect=self.binary, name=LABEL, version=self.version)

    def preview(self, build: Build, prepared: Prepared) -> None:
        """tf_start's dry run: one line, naming the engine variables the start would pass."""
        settings = self.ctx.settings
        variables = self.engine_env(build)
        self.ctx.console.say(
            f"(dry run: would serve {self.model_path(build)} on {LABEL}, {settings.bind}:{settings.port}, "
            f"{prepared.context} ctx, prompt cache {self._shown(self.prompt_cache(build))}"
            f"{', ' + ' '.join(variables) if variables else ''})"
        )

    def launch(self, build: Build, prepared: Prepared) -> Launch:
        """tf_start: the server, with the drafter, the prompt cache size, the key file and the build's engine
        variables (through `env`, in the native servers' environment), from the caller's folder."""
        ctx = self.ctx
        settings = ctx.settings
        drafter = dflash2_drafter(ctx, build)
        gib = self.prompt_cache(build)
        ctx.console.say(
            f"Starting {build.title} on {LABEL} {self.version} ({prepared.context} ctx, prompt cache "
            f"{self._shown(gib)})"
        )
        argv = [
            "env", *self.engine_env(build), str(self.binary), "serve", str(self.model_path(build)),
            *([] if drafter is None else ["--drafter", str(drafter.local_dir)]),
            "--context", prepared.context, "--parallel", "1", *(["--prompt-cache-gib", gib] if gib else []),
            "--host", settings.bind, "--port", settings.port, "--api-key-file", str(ctx.paths.key_file),
            "--name", build.served, "--no-update-check", *self.words(self.extra()),
        ]  # fmt: skip
        NativeServer(ctx, self.identity()).launch(argv, env=native_env(settings.env), log=self.log(build))
        return Launch()

    def check_alive(self, build: Build, launch: Launch) -> None:
        """The server gone: its log's tail, then the error (nothing else is left to stop)."""
        if not NativeServer(self.ctx, self.identity()).alive():
            log = self.log(build)
            raise EngineExited(f"{LABEL} exited", lambda: show_log_tail(self.ctx, log, LOG_TAIL))

    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        """write_active's tensorfold keys, and the drafter's repo for a build that has one."""
        config = {
            "tf_version": self.version,
            "tf_sha256": self.sha256(),
            "extra": self.extra(),
            "engine_env": " ".join(self.engine_env(build)),
            "prompt_cache_gib": self.prompt_cache(build),
        }
        drafter = dflash2_drafter(self.ctx, build)
        if drafter is not None:
            config["drafter"] = drafter.repo
        return config

    def stop(self) -> None:
        """native_stop of its server."""
        NativeServer(self.ctx, self.identity()).stop()

    def status_lines(self) -> list[str]:
        return [NativeServer(self.ctx, self.identity()).status_line()]

    def owned_dirs(self) -> list[Path]:
        return [self.folder]

    def identities(self) -> list[Identity]:
        return [self.identity()]


ENGINE = TensorFold
