"""vLLM v0.33 as blazux's qwen3.8-Flash-DGX recipe builds it, in Docker, started by the recipe's own scripts/serve.sh
(spark-llm.sh: VF_* 152-158, VF_SETTINGS and VF_MODE 1082-1083, vf_repo to vf_ref_ok 1085-1090, vf_snapshot 1094-1103,
vf_install 1105-1133, vf_env_keep 1137, vf_start 1139-1158, vf_alive 1159-1162, missing_for 1337-1342, check_options
1365, the CTX check 1531-1533, wait_ready 1437, write_active 1592-1595, status 1641, cleanup 1847 and 1850; engine map
1.6).

The image is built here from the recipe's Dockerfile at the pinned commit (the Dockerfile names the base image by
digest, which the install checks) and named after that commit. serve.sh reads the checkpoint from a Hugging Face cache
layout: the install makes two snapshots of the model folder, the small files copied and every shard a link to
/src/<name> (the model folder's read-only mount in the container), and the second gets its BF16 side layers converted
to blockwise fp8 by the recipe's own converter, once (MODE=hybrid). serve.sh runs unmodified at the pinned commit, with
the recipe scripts' environment (allowlists.recipe_env) plus the key, which `-e VLLM_API_KEY` in its Docker flags copies
into the container; the key-checking middleware every vLLM server here loads (core.vllm) is written before stop_all.
serve.sh starts the container detached with a restart policy: one restarted at most twice still counts as starting,
and one found gone is removed, so the policy does not start it again."""

import json
from pathlib import Path

from spark_llm.core import vllm
from spark_llm.core.allowlists import recipe_env
from spark_llm.core.apikey import ApiKey
from spark_llm.core.containers import LABEL, Containers
from spark_llm.core.engine import Engine, ImageRole, Launch, Prepared, check_max_ctx, weights_missing
from spark_llm.core.recipes import RecipeCheckout, refuse_whitespace
from spark_llm.core.serving import show_log_tail
from spark_llm.errors import SparkLlmError
from spark_llm.ports import has_content
from spark_llm.schema import Build

OWNER = "blazux"  # whose recipe it is, as the messages name it
RECIPE_NAME = "qwen3.8-Flash-DGX recipe"
# The vLLM the recipe builds on, which its Dockerfile also records as the label below on the image it builds: an image
# of that name without it is not the recipe's (vf_image_ok).
VLLM_VERSION = "v0.33"
BASE_LABEL = "qwen38.base"
MODE = "hybrid"  # VF_MODE: serve the checkpoint with its BF16 side layers converted to blockwise fp8
# VF_SETTINGS, the settings serve.sh gets: the recipe's "fast" profile (profiles/mtp-fast.env) at the model's native
# window (16 sequences, a bfloat16 recurrent-state cache, the KV cache's type from VF_KV_DTYPE in 13 GiB, 3 MTP drafts
# with the draft head's output layer in NVFP4 over the full vocabulary, 16,384-token batches).
SERVE_SETTINGS = (
    "SEQS=16", "MAMBA_SSM_DTYPE=bfloat16", "KV_DTYPE={kv}", "KV_CACHE_MEM=13958643712", "MTP=3", "DRAFT_VOCAB=0",
    "MTP_DRAFT_QUANT=nvfp4", "BATCH_TOKENS=16384",
)  # fmt: skip
RESTARTS_ALLOWED = 2  # vf_alive: a first boot can need one restart (the recipe)
BUILD_TAIL = 20  # tail -20 of the build's log when it fails
CONVERT_TAIL = 15  # tail -15 of the conversion's log
CONVERTER = "spark-llm-fp8convert"  # the conversion's container (--rm, no label)
SCALE_SUFFIX = "weight_scale_inv"  # what the converted index names for each fp8 weight


class VllmFlash(Engine):
    """blazux's recipe (pins: recipe_repo, recipe_ref), the image built from it (images: built_prefix, base), its
    checkout and the cache layout serve.sh reads (paths: recipe, hf_cache), one container `llm-<model>`."""

    def image(self) -> str:
        """VF_IMAGE: `<images.built_prefix>-<the first 8 characters of pins.recipe_ref>`, so each commit of the recipe
        builds an image of its own."""
        return f"{self.spec.images['built_prefix']}-{self.spec.pins['recipe_ref'][:8]}"

    def base_image(self) -> str:
        """VF_BASE: the image the recipe's Dockerfile starts from, by digest."""
        return self.spec.images["base"]

    @property
    def recipe_dir(self) -> Path:
        """VF_DIR: the recipe's checkout."""
        return self.path("recipe")

    @property
    def hf_cache(self) -> Path:
        """VF_HF: the Hugging Face cache layout serve.sh reads (HF_CACHE)."""
        return self.path("hf_cache")

    def recipe(self) -> RecipeCheckout:
        return RecipeCheckout(
            self.ctx,
            owner=OWNER,
            name=RECIPE_NAME,
            repo=self.spec.pins["recipe_repo"],
            ref=self.spec.pins["recipe_ref"],
            folder=self.recipe_dir,
        )

    def cache_dir(self, build: Build) -> Path:
        """vf_cache_dir: the build's repo (without its revision) in the cache, `hub/models--<owner>--<name>`."""
        return self.hf_cache / "hub" / f"models--{build.repo.replace('/', '--')}"

    def snapshot(self, build: Build) -> Path:
        """vf_snap: the checkpoint as published, the snapshot `local` (refs/main names it)."""
        return self.cache_dir(build) / "snapshots" / "local"

    def hybrid(self, build: Build) -> Path:
        """vf_hyb: the checkpoint with its side layers in fp8 (MODE=hybrid), the snapshot `local-fp8hybrid`."""
        return self.cache_dir(build) / "snapshots" / "local-fp8hybrid"

    def serve_settings(self) -> list[str]:
        """VF_SETTINGS as serve.sh gets it, one assignment each (`read -ra settings <<<"$VF_SETTINGS"`), with
        VF_KV_DTYPE's value."""
        return [setting.format(kv=self.setting("VF_KV_DTYPE")) for setting in SERVE_SETTINGS]

    def image_built(self) -> bool:
        """vf_image_ok: Docker holds the image, built from the recipe: `$(docker image inspect -f '{{index
        .Config.Labels "qwen38.base"}}' <image> 2>/dev/null)` is the vLLM version the recipe builds on."""
        argv = ["docker", "image", "inspect", "-f", f'{{{{index .Config.Labels "{BASE_LABEL}"}}}}', self.image()]
        return self.ctx.cmd.query(argv).stdout.rstrip("\n") == VLLM_VERSION

    # ---------------------------------------------------------------- the contract

    def context(self, build: Build) -> str:
        """CTX, which the model must take: a whole number of at most its native window (VF_MAX_CTX)."""
        context = self.ctx.settings.ctx
        limit = self.spec.max_ctx or 0
        check_max_ctx(context, limit, f"CTX={context}: {self.name} serves at most the model's native {limit} tokens")
        return context

    def missing(self, build: Build) -> list[str]:
        """missing_for: the weights, the recipe at its commit, the image built from it, the cache layout and the fp8
        side layers (their .prepared marker)."""
        files = self.ctx.files
        found = weights_missing(self.ctx, self.model_dir(build))
        found += self.recipe().missing()
        if not self.image_built():
            found.append(f"image {self.image()}")
        snapshot, hybrid = self.snapshot(build), self.hybrid(build)
        if not has_content(files, snapshot / "config.json"):
            found.append(f"the recipe's cache layout ({snapshot})")
        if not files.is_file(hybrid / ".prepared"):
            found.append(f"the fp8 side layers ({hybrid})")
        return found

    def install(self, build: Build) -> None:
        """vf_install: the recipe at its commit; its Dockerfile must start FROM the pinned base (not checked under
        --dry-run); the image, built to logs/vllm-flash-build.log unless it is there; the cache layout unless it is in
        place; then, unless .prepared says it is done, the hybrid snapshot converted by the recipe's
        tools/fp8_convert.py to logs/vllm-flash-fp8convert.log, its index checked for fp8 scales and .prepared
        written. Each step is skipped when done; a dry run prints the build and the conversion and stops there."""
        ctx = self.ctx
        dry_run = ctx.settings.dry_run
        logs = ctx.paths.logs
        self.recipe().ensure()
        if not dry_run:
            self._check_dockerfile()
        image, log = self.image(), logs / "vllm-flash-build.log"
        if self.image_built():
            ctx.console.say(f"Image {image} already built")
        else:
            if not dry_run:
                ctx.console.say(f"Building {image} from the recipe's Dockerfile ({log})")
            build_argv = ["docker", "build", "-t", image, str(self.recipe_dir)]
            self._run_logged(build_argv, log, BUILD_TAIL, f"the image build failed (see {log})")
        snapshot, hybrid = self.snapshot(build), self.hybrid(build)
        if has_content(ctx.files, snapshot / "config.json"):
            ctx.console.say(f"The recipe's cache layout is in place ({snapshot})")
        else:
            self._lay_out(build, snapshot)
        if ctx.files.is_file(hybrid / ".prepared"):
            ctx.console.say(f"fp8 side layers already prepared ({hybrid})")
            return
        ctx.console.say("Converting the BF16 side layers to blockwise fp8 (the recipe's tools/fp8_convert.py, 13 GB)")
        self._lay_out(build, hybrid)
        convert = [
            "docker", "run", "--rm", "--name", CONVERTER, "-v", f"{self.model_dir(build)}:/src:ro",
            "-v", f"{hybrid}:/dst", "-v", f"{self.recipe_dir}/tools:/tools:ro", "--entrypoint", "python3", image,
            "/tools/fp8_convert.py", "/dst",
        ]  # fmt: skip
        log = logs / "vllm-flash-fp8convert.log"
        self._run_logged(convert, log, CONVERT_TAIL, f"the fp8 conversion failed (see {log})")
        if dry_run:
            return
        if not self._names_fp8_scales(hybrid / "model.safetensors.index.json"):
            raise SparkLlmError("the converted index names no fp8 weight scales: the conversion did not take")
        ctx.files.write_text(hybrid / ".prepared", "")  # touch

    def _check_dockerfile(self) -> None:
        """`grep -qF "FROM <base>" <recipe>/Dockerfile`: the recipe at its commit builds on the pinned base image (a
        Dockerfile grep cannot read gets grep's own message)."""
        dockerfile = self.recipe_dir / "Dockerfile"
        argv = ["grep", "-qF", f"FROM {self.base_image()}", str(dockerfile)]
        if self.ctx.cmd.query(argv, show_stderr=True).returncode != 0:
            raise SparkLlmError(f"the recipe's Dockerfile does not start FROM {self.base_image()}")

    def _run_logged(self, argv: list[str], log: Path, tail: int, failure: str) -> None:
        """`"${argv[@]}" > <log> 2>&1 || { tail -<tail> <log>; die "<failure>"; }`, as the oracle runs the build and
        the conversion (directly, in the run's own environment); under --dry-run only `+ <argv> > <log>` (the oracle
        prints those lines by hand: 1116, 1128)."""
        if self.ctx.cmd.run(argv, log=log, check=False) != 0:
            show_log_tail(self.ctx, log, tail)
            raise SparkLlmError(failure)

    def _lay_out(self, build: Build, folder: Path) -> None:
        """vf_snapshot: (re)make the snapshot `folder` (`run rm -rf`, `run mkdir -p` with the cache's refs/), then
        refs/main names the snapshot `local`, and each file of the model folder (`"$(mdir ...)"/*`, a folder skipped)
        is copied in (`cp`), but a *.safetensors, which becomes a link to /src/<name>. Under --dry-run the copies are
        described instead (1097)."""
        ctx = self.ctx
        source, refs = self.model_dir(build), self.cache_dir(build) / "refs"
        ctx.cmd.run(["rm", "-rf", str(folder)])
        ctx.cmd.run(["mkdir", "-p", str(folder), str(refs)])
        if ctx.settings.dry_run:
            ctx.cmd.describe(f"copy the small files of {source} into {folder}, link each *.safetensors to /src/<name>")
            return
        ctx.files.write_text(refs / "main", "local\n")
        for path in ctx.files.glob(source, "*"):
            if not ctx.files.is_file(path):
                continue
            if path.name.endswith(".safetensors"):
                ctx.files.symlink(Path(f"/src/{path.name}"), folder / path.name)
            else:
                ctx.cmd.run(["cp", str(path), f"{folder}/"])  # every byte as it is (Files writes text only)

    def _names_fp8_scales(self, index: Path) -> bool:
        """The oracle's `python3 -c` check of the converted index: its weight_map names some `*weight_scale_inv`.
        An index it cannot read (or of another shape) fails it too (differences.toml, fp8-index-unreadable)."""
        try:
            weight_map = json.loads(self.ctx.files.read_text(index))["weight_map"]
            return any(name.endswith(SCALE_SUFFIX) for name in weight_map)
        except OSError, ValueError, LookupError, TypeError, AttributeError, RecursionError:
            return False

    def prepare(self, build: Build, prepared: Prepared) -> Prepared:
        """A real start's step before stop_all: (re)write the key-checking middleware the container mounts."""
        vllm.write_auth_module(self.ctx)
        return prepared

    def launch(self, build: Build, prepared: Prepared) -> Launch:
        """vf_start, after stop_all: the image's PYTHONPATH, serve.sh's Docker flags (the label, the model folder at
        /src, the key gate) in one word, which a state folder with white space in its path would break (refused, in
        both modes), the say line, then `env -C <recipe> <settings> scripts/serve.sh` through `run` (under --dry-run
        only printed: this is also the preview) in the recipe scripts' environment plus the key (none under
        --dry-run). serve.sh publishes BIND:PORT (its PORT) and starts the container detached; YARN=0 serves the native
        window, EFFORT_ALIAS=0 adds no reasoning-effort alias."""
        ctx = self.ctx
        settings = ctx.settings
        serve_settings = self.serve_settings()
        pythonpath = vllm.image_pythonpath(ctx, self.image())
        source = self.model_dir(build)
        docker_extra = f"--label {LABEL} -v {source}:/src:ro {vllm.key_gate_flags(ctx, pythonpath)}"
        refuse_whitespace(
            f"{ctx.paths.home}{source}",
            f"{self.name}: SPARK_LLM_HOME must not contain whitespace (serve.sh splits its Docker flags on it)",
            settings.env,
        )
        name = self.container_name(build)
        argv = [
            "env", "-C", str(self.recipe_dir), f"IMAGE={self.image()}", f"NAME={name}", f"MODEL={build.repo}",
            f"HF_CACHE={self.hf_cache}", f"MODE={MODE}", f"PORT={settings.bind}:{settings.port}",
            f"CTX={prepared.context}", "YARN=0", "EFFORT_ALIAS=0", f"SERVED_MODEL_NAME={build.served}",
            f"EXTRA=--middleware {vllm.MIDDLEWARE}",
            f"DOCKER_EXTRA={docker_extra}", *serve_settings, "scripts/serve.sh",
        ]  # fmt: skip
        ctx.console.say(
            f"Starting {build.title} on vLLM {VLLM_VERSION} ({OWNER}'s recipe, MODE={MODE}, {prepared.context} ctx)"
        )
        ctx.cmd.run(argv, env=recipe_env(settings.env, **ApiKey(ctx).env(vllm.KEY_VARIABLE)))
        return Launch(container=name)

    def check_alive(self, build: Build, launch: Launch) -> None:
        """vf_alive: the container runs, or its restart policy restarts it, at most twice; else its last 60 log lines,
        then it is removed (its policy would start it again): `container <name> exited (removed)`."""
        name = launch.container or self.container_name(build)
        Containers(self.ctx).check_running(name, remove=True, restarts_allowed=RESTARTS_ALLOWED)

    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        """write_active's vllm-flash keys, in the oracle's order: the image and its ID, the recipe (its commit and
        the one checked out), the base image, the mode, the settings, prefix caching (serve.sh's default) and the
        server's /version (unwrapped where it is written)."""
        image = self.image()
        found = {"image": image, "image_id": Containers(self.ctx).image_id(image)}
        found |= self.recipe().run_config()
        return found | {
            "base_image": self.base_image(),
            "mode": MODE,
            "settings": " ".join(self.serve_settings()),
            "prefix_caching": "on (serve.sh PREFIX_CACHE=1)",
            "vllm_version": vllm.server_version(self.ctx),
        }

    def owned_dirs(self) -> list[Path]:
        return [self.recipe_dir, self.hf_cache]

    def weight_dirs(self) -> list[Path]:
        return [self.hf_cache]

    def images(self) -> dict[str, ImageRole]:
        """The image built here (removed by cleanup) and the base it is built from (never removed)."""
        return {self.image(): "built", self.base_image(): "base"}


ENGINE = VllmFlash
