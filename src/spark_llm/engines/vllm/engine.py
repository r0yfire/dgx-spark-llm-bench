"""vLLM, the Spark build (AEON image), in Docker (spark-llm.sh: needs_drafter 282-283, install 293, set_model_args 1284,
missing_for 1302-1305, the auth module before stop_all 1546, vllm_start 1485-1505, wait_ready 1435, write_active
1573-1576; engine map 1.5).

vLLM's own key check guards only some routes, so the server also loads the key-checking middleware (core.vllm), whose
module a real start writes before it stops what serves; the key reaches the container by name only (`-e
VLLM_API_KEY`), from the docker client's environment. Everything else a start computes comes after stop_all, in
`launch`, which is also the dry run's preview: the config.json correction, the image's own PYTHONPATH, the speculative
decoding settings (VLLM_SPEC: unset is the MTP default, empty is off) and the DFlash2 drafter a dflash spec needs.

Since v1.0.0 (Task 32), a build may give its container variables of its own (the option container_env), and a dflash
spec on a build with no DFlash2 drafter is refused at once, where vLLM would refuse it only once the container runs."""

import re

from spark_llm.core import vllm
from spark_llm.core.apikey import ApiKey
from spark_llm.core.containers import LABEL, Containers
from spark_llm.core.engine import ExtraDownload, ImageRole, Launch, Prepared, dflash2_drafter, weights_missing
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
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
# The variables the start sets itself, which a build's container_env may not: the key's, the middleware's PYTHONPATH and
# the GB10's.
ENGINE_SETS = (vllm.KEY_VARIABLE, "PYTHONPATH", *(word.split("=", 1)[0] for word in GB10_ENV[1::2]))
VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# A name for a credential, which container_env refuses: its value would be on docker's command line. A heuristic, a list
# of words, and no guarantee (docs/engines/vllm.md lists every form, in any case):
# - anywhere in a name: SECRET, PASSWORD, PASSWD, PASSPHRASE, CREDENTIAL, AUTHORIZATION, BEARER;
# - TOKEN that ends a word (HF_TOKEN, GITHUBTOKEN, TOKEN_FILE), but not TOKENS or TOKENIZER: a knob named with TOKENS
#   (VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE) and TOKENIZERS_PARALLELISM pass, and one with TOKEN as a word is refused
#   whatever it counts (VLLM_MAX_STOP_TOKEN_IDS, VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD);
# - AUTHKEY, APIKEY, ACCESSKEY and PRIVATEKEY, with an underscore before KEY or not, and KEYS, ending a word
#   (OPENAIAPIKEY, AWS_ACCESS_KEY_ID);
# - a whole word between underscores or the name's ends: KEY, KEYS, PWD, COOKIE, COOKIES, PAT (KEYBOARD_LAYOUT passes).
CREDENTIAL = re.compile(
    r"SECRET|PASSW(?:OR)?D|PASSPHRASE|CREDENTIAL|AUTHORIZATION|BEARER"
    r"|TOKEN(?:$|_)|(?:AUTH|API|ACCESS|PRIVATE)_?KEYS?(?:$|_)"
    r"|(?:^|_)(?:KEYS?|PWD|COOKIES?|PAT)(?:$|_)",
    re.IGNORECASE,
)
NO_DRAFTER = (
    "VLLM_SPEC names dflash, but the {engine} build of {model} has no DFlash2 drafter (the options drafter and "
    "drafter_repo): set VLLM_SPEC to an MTP spec, or empty for none"
)


class Vllm(vllm.VllmEngine):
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
        either way: dflash2_drafter). A dflash spec for a build with no drafter is refused (NO_DRAFTER)."""
        drafter = dflash2_drafter(self.ctx, build)
        if DFLASH not in self.speculative():
            return None
        if drafter is None:
            raise SparkLlmError(NO_DRAFTER.format(engine=build.engine, model=build.model))
        return drafter

    def container_env(self, build: Build) -> dict[str, str]:
        """The build's option container_env, its variables in order, each name checked: a variable name, none the
        engine sets itself (ENGINE_SETS) and none for a credential (CREDENTIAL); then each value: none that holds the
        API key, when the key file holds one (read, never made: ApiKey.existing). {} without the option."""
        variables = build.options.get("container_env", {})
        assert isinstance(variables, dict)  # the option's declared type (engine.toml), checked when the registry loads
        where = f"the {build.engine} build of {build.model}"
        for name in variables:
            if not VARIABLE_NAME.fullmatch(name):
                raise SparkLlmError(f"{where} has {name!r} in its option container_env, which is no variable name")
            if name in ENGINE_SETS:
                raise SparkLlmError(f"{where} sets {name} in its option container_env, which the engine sets itself")
            if CREDENTIAL.search(name):
                raise SparkLlmError(
                    f"{where} sets {name} in its option container_env, a name for a credential: a secret never goes "
                    "on a command line"
                )
        key = ApiKey(self.ctx).existing() if variables else None
        for name, value in variables.items():
            if key is not None and key in str(value):
                raise SparkLlmError(
                    f"{where} sets {name} in its option container_env to a value that holds the API key: the key "
                    "never goes on a command line"
                )
        return {str(name): str(value) for name, value in variables.items()}

    def _check(self, build: Build) -> None:
        """What a build of this engine is refused for, at an install's or a start's first step of the engine's
        (need_gb, context), before the lock, Docker or any download: a dflash spec with no drafter, and a container
        variable it may not set or whose value holds the key."""
        self.drafter(build)
        self.container_env(build)

    def need_gb(self, build: Build) -> int:
        self._check(build)
        return super().need_gb(build)

    def context(self, build: Build) -> str:
        self._check(build)
        return super().context(build)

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
        found = weights_missing(self.ctx, folder)
        if not Containers(self.ctx).image_present(self.image()):
            found.append(f"image {self.image()}")
        if drafter is not None and not has_content(self.ctx.files, drafter.local_dir / "config.json"):
            found.append(f"{drafter.label} ({drafter.local_dir})")
        return found

    def install(self, build: Build) -> None:
        """`run docker pull "$VLLM_IMAGE"`, every time."""
        Containers(self.ctx).pull(self.image())

    def launch(self, build: Build, prepared: Prepared) -> Launch:
        """vllm_start, after stop_all: the config.json correction (dry-run aware: its path is still mounted, nothing is
        written), the image's PYTHONPATH, the say line, then `docker run -d` the server with the middleware, the
        weights, the correction and the drafter mounted read-only, the build's own variables after the engine's, and
        the key in the docker client's environment only (none under --dry-run, where `run` prints the command: this is
        also the preview). The build's variables are checked again (container_env): a start has refused any that
        holds the key at its first step, when the key file held one."""
        ctx = self.ctx
        spec = self.speculative()
        drafter = self.drafter(build)
        variables = self.container_env(build)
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
            "-e", vllm.KEY_VARIABLE, "-e", vllm.pythonpath_env(pythonpath),
            *(word for variable, value in variables.items() for word in ("-e", f"{variable}={value}")),
            "-v", vllm.auth_volume(ctx),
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
        return {
            **Containers(self.ctx).image_keys(self.image()),
            "vllm_spec": self.speculative(),
            "gpu_util": self.gpu_util(),
            "extra": self.extra(),
            "config_fix": CONFIG_FIX_NOTE if launch.facts.get(CONFIG_FIX) else "",
            "vllm_version": vllm.server_version(self.ctx),
        }

    def images(self) -> dict[str, ImageRole]:
        return {self.image(): "pulled"}


ENGINE = Vllm
