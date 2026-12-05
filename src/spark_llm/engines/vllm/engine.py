"""vLLM, the Spark build (AEON image), in Docker (spark-llm.sh: needs_drafter 282-283, install 293, set_model_args 1284,
missing_for 1302-1305, the auth module before stop_all 1546, vllm_start 1485-1505, wait_ready 1435, write_active
1573-1576; engine map 1.5).

vLLM's own key check guards only some routes, so the server also loads the key-checking middleware (core.vllm), whose
module a real start writes before it stops what serves; the key reaches the container by name only (`-e
VLLM_API_KEY`), from the docker client's environment. Everything else a start computes comes after stop_all, in
`launch`, which is also the dry run's preview: the config.json correction, the image's own PYTHONPATH, the speculative
decoding settings (VLLM_SPEC: unset is the MTP default, empty is off) and the DFlash2 drafter a dflash spec needs."""

from spark_llm.core import vllm
from spark_llm.core.apikey import ApiKey
from spark_llm.core.containers import LABEL, Containers
from spark_llm.core.engine import Engine, ExtraDownload, ImageRole, Launch, Prepared, dflash2_drafter
from spark_llm.environment import Environment
from spark_llm.ports import has_content
from spark_llm.schema import Build

DFLASH = "dflash"  # a VLLM_SPEC that names it drafts with the build's DFlash2 drafter, mounted at /drafter
CONFIG_FIX = "config_fix"  # the fact launch passes to the run config: the corrected config.json, when there is one
CONFIG_FIX_NOTE = "cleared actorder on non-group quantization groups"  # what the run config says of it
# The image's environment for the GB10 (sm_121a), as the start passes it.
GB10_ENV = [
    "-e", "TORCH_CUDA_ARCH_LIST=12.1a", "-e", "CUTE_DSL_ARCH=sm_121a",
    "-e", "VLLM_USE_FLASHINFER_SAMPLER=1", "-e", "VLLM_ENABLE_CUDA_COMPATIBILITY=0",
]  # fmt: skip


class Vllm(Engine):
    """The vLLM image (VLLM_IMAGE), one container `llm-<model>` behind BIND:PORT."""

    def image(self) -> str:
        return self.setting("VLLM_IMAGE")

    def speculative(self) -> str:
        """VLLM_SPEC, the --speculative-config JSON: its default when unset, "" (off) when set empty."""
        return self.setting("VLLM_SPEC")

    def gpu_util(self) -> str:
        return self.setting("VLLM_GPU_UTIL")

    def extra(self) -> str:
        """`${VLLM_EXTRA:-${QWEN_EXTRA:-}}`: more server arguments, as text."""
        return self.variable("VLLM_EXTRA", "QWEN_EXTRA")

    def drafter(self, build: Build) -> ExtraDownload | None:
        """The build's DFlash2 drafter when VLLM_SPEC names dflash, else None (a build with half a drafter is refused
        either way: dflash2_drafter)."""
        drafter = dflash2_drafter(self.ctx, build)
        return drafter if DFLASH in self.speculative() else None

    # ---------------------------------------------------------------- the contract

    def model_args(self, build: Build) -> list[str]:
        """set_model_args: the flags the build adds to `vllm serve` (its parsers)."""
        args = build.options["server_args"]
        assert isinstance(args, list)  # the option's declared type (engine.toml), checked when the registry loads
        return list(args)

    def extra_downloads(self, build: Build) -> list[ExtraDownload]:
        """needs_drafter: the build's DFlash2 drafter, after its weights, when VLLM_SPEC names dflash."""
        drafter = self.drafter(build)
        return [] if drafter is None else [drafter]

    def missing(self, build: Build) -> list[str]:
        """missing_for: the weights (a config.json with something in it), the image, and the DFlash2 drafter when
        VLLM_SPEC names dflash."""
        drafter = self.drafter(build)
        folder = self.model_dir(build)
        found = []
        if not has_content(self.ctx.files, folder / "config.json"):
            found.append(f"weights ({folder})")
        if not Containers(self.ctx).image_present(self.image()):
            found.append(f"image {self.image()}")
        if drafter is not None and not has_content(self.ctx.files, drafter.local_dir / "config.json"):
            found.append(f"{drafter.label} ({drafter.local_dir})")
        return found

    def install(self, build: Build) -> None:
        """`run docker pull "$VLLM_IMAGE"`, every time."""
        Containers(self.ctx).pull(self.image())

    def prepare(self, build: Build, prepared: Prepared) -> Prepared:
        """A real start's step before stop_all: (re)write the key-checking middleware the container mounts."""
        vllm.write_auth_module(self.ctx)
        return prepared

    def launch(self, build: Build, prepared: Prepared) -> Launch:
        """vllm_start, after stop_all: the config.json correction (dry-run aware: its path is still mounted, nothing is
        written), the image's PYTHONPATH, the say line, then `docker run -d` the server with the middleware, the
        weights, the correction and the drafter mounted read-only, and the key in the docker client's environment
        only (none under --dry-run, where `run` prints the command: this is also the preview)."""
        ctx = self.ctx
        spec = self.speculative()
        drafter = self.drafter(build)
        fix = vllm.config_fix(ctx, build)
        pythonpath = vllm.image_pythonpath(ctx, self.image())
        ctx.console.say(
            f"Starting {build.title} on vLLM (speculative: {spec or 'off'}, {prepared.context} ctx, "
            f"gpu-util {self.gpu_util()})"
        )
        name = self.container_name(build)
        settings = ctx.settings
        argv = [
            "docker", "run", "-d", "--name", name, "--label", LABEL, "--gpus", "all", "--ipc=host",
            "-p", f"{settings.bind}:{settings.port}:8000", *GB10_ENV,
            "-e", vllm.KEY_VARIABLE, "-e", vllm.pythonpath_env(pythonpath), "-v", vllm.auth_volume(ctx),
            "-v", f"{self.model_dir(build)}:/model:ro",
            *([] if fix is None else ["-v", f"{fix}:/model/config.json:ro"]),
            *([] if drafter is None else ["-v", f"{drafter.local_dir}:/drafter:ro"]),
            "--entrypoint", "vllm", self.image(),
            "serve", "/model", "--served-model-name", build.served, *(["--speculative-config", spec] if spec else []),
            "--gpu-memory-utilization", self.gpu_util(), "--max-model-len", prepared.context, "--max-num-seqs", "4",
            "--trust-remote-code", *prepared.model_args, "--middleware", vllm.MIDDLEWARE,
            "--host", "0.0.0.0", "--port", "8000", *self.words(self.extra()),
        ]  # fmt: skip
        env = Environment.inherit(settings.env).with_(**ApiKey(ctx).env(vllm.KEY_VARIABLE))
        ctx.cmd.run(argv, env=env)
        return Launch(container=name, facts={} if fix is None else {CONFIG_FIX: str(fix)})

    def check_alive(self, build: Build, launch: Launch) -> None:
        """The container runs, else its last 60 log lines and `container <name> exited` (it is not removed)."""
        Containers(self.ctx).check_running(launch.container or self.container_name(build))

    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        """write_active's vllm keys: the image and its ID, the speculative settings, the GPU memory share, the extra
        arguments, whether config.json was corrected, and the server's /version (unwrapped where it is written)."""
        image = self.image()
        return {
            "image": image,
            "image_id": Containers(self.ctx).image_id(image),
            "vllm_spec": self.speculative(),
            "gpu_util": self.gpu_util(),
            "extra": self.extra(),
            "config_fix": CONFIG_FIX_NOTE if launch.facts.get(CONFIG_FIX) else "",
            "vllm_version": vllm.server_version(self.ctx),
        }

    def images(self) -> dict[str, ImageRole]:
        return {self.image(): "pulled"}


ENGINE = Vllm
