"""vLLM 0.32 as myllmbox's qwen38-flash-next kit runs it, in Docker, started by the kit's own run.sh (spark-llm.sh:
VM_* 162-167, vm_link to vm_incomplete 1176-1178, vm_install 1180-1191, vm_recipe 1193-1221, vm_start 1223-1240,
missing_for 1343-1348, the CTX and BIND checks 1534-1537, the container name 1549, wait_ready 1438-1439, write_active
1596-1599, status 1641, cleanup 1847 and 1850; engine map 1.7).

run.sh runs unmodified at the pinned commit, from a copy of the kit's recipe.yaml with only these lines changed: the
image by digest, the model (the recipe's line the build names, recipe_model_line, replaced by the build's repo), the
folders and port, the served name, the model's native window instead of the recipe's YaRN one (its hf-overrides line
dropped), and the key check every vLLM server here gets: the middleware (core.vllm), its read-only mount and `-e
VLLM_API_KEY`, plus the label, all through the recipe's docker_args. run.sh gets the recipe scripts' environment
(allowlists.recipe_env) plus the key, /dev/null on its stdin and the log for its output, and runs to its end: it starts
the container, which it names itself (qwen38-flash-next), and publishes the port on every interface, so BIND must be
0.0.0.0. It reads the model through a link under the kit's folder, which the install makes."""

import re
from pathlib import Path

from spark_llm.core import vllm
from spark_llm.core.allowlists import recipe_env
from spark_llm.core.apikey import ApiKey
from spark_llm.core.containers import LABEL, Containers
from spark_llm.core.engine import ImageRole, Launch, Prepared, check_max_ctx, weights_missing
from spark_llm.core.recipes import RecipeCheckout, refuse_whitespace
from spark_llm.core.serving import show_log_tail
from spark_llm.core.shellwords import traceback_last_line
from spark_llm.errors import Reported, SparkLlmError
from spark_llm.ports import Files
from spark_llm.schema import Build

OWNER = "myllmbox"  # whose kit it is, as the messages name it
RECIPE_NAME = "qwen38-flash-next-recipe"
ALL_INTERFACES = "0.0.0.0"  # the only BIND run.sh can honor
WEIGHTS_MARKER = "model.safetensors.index.json"  # what a complete download of the build holds (run.sh reads it)
PARTIAL_SUFFIX = ".incomplete"  # what `hf download` leaves under <model>/.cache while a file is not complete
RUN_TAIL = 30  # tail -30 of run.sh's log when it fails
# The copy's first line, byte for byte the one the Bash tool writes, so both tools write the same file.
HEADER = "# Written by spark-llm.sh from myllmbox's recipe.yaml (see vm_recipe for the lines that differ).\n"
# The lines a dry run shows of the copy (vm_start's grep -E), each indented by four more spaces (its sed).
PREVIEW = re.compile(
    r"  (image|docker_args|model|port|models_dir|cache_dir|served-model-name|middleware|max-model-len):"
)
NULL = Path("/dev/null")
MAX_LINKS = 40  # links readlink_f follows before it gives up, as the kernel does (MAXSYMLINKS)


class RecipeError(Exception):
    """The recipe copy cannot be made: the line the oracle's python3 prints on stderr before it exits 1 (its own
    message, or the last line of its traceback)."""


def readlink_f(files: Files, path: Path) -> str:
    """`readlink -f <path>` as GNU coreutils answers it (spark-llm.sh 1348), for an absolute path: the path with every
    link followed and `.` and `..` taken as the kernel takes them, or "" (it prints nothing) when a part but the last is
    missing or not a folder, or the links loop. Files.resolve keeps a missing middle part instead (Path.resolve()), so
    this walks the path itself. GNU's readlink never returns for a link that grows without end (`x -> x/y`); this
    gives up after MAX_LINKS links and prints nothing."""
    pending = list(reversed(path.parts[1:]))
    resolved, links = Path("/"), 0
    while pending:
        part = pending.pop()
        if part == "..":
            resolved = resolved.parent
            continue
        here = resolved / part
        if files.is_symlink(here):
            links += 1
            if links > MAX_LINKS:
                return ""
            target = files.readlink(here)
            if target.is_absolute():
                resolved = Path("/")
            pending += reversed(target.parts[1:] if target.is_absolute() else target.parts)
        elif not files.exists(here):
            if pending:
                return ""
            resolved = here
        elif pending and not files.is_dir(here):
            return ""
        else:
            resolved = here
    return str(resolved)


def has_partial_files(files: Files, folder: Path) -> bool:
    """vm_incomplete: `find <folder>/.cache -name '*.incomplete' -print -quit` prints something: a name ending in
    `.incomplete` (a hidden one, or a folder, too) anywhere under it, links not followed (find's default, the starting
    point included), a folder it cannot read skipped."""
    start = folder / ".cache"
    pending = [start] if files.is_dir(start) and not files.is_symlink(start) else []
    while pending:
        try:
            entries = files.iterdir(pending.pop())
        except OSError:
            continue
        for entry in entries:
            if entry.name.endswith(PARTIAL_SUFFIX):
                return True
            if not files.is_symlink(entry) and files.is_dir(entry):
                pending.append(entry)
    return False


class VllmMyllmbox(vllm.VllmEngine):
    """myllmbox's kit (pins: recipe_repo, recipe_ref; its folder: paths.folder, with recipe/, models/ and cache/), its
    image (images.server, by digest), one container that run.sh names (pins.container)."""

    @property
    def folder(self) -> Path:
        """VM_DIR: the checkout (recipe/), the links to the model folders (models/), the kit's caches (cache/), and the
        recipe copies."""
        return self.path("folder")

    @property
    def recipe_dir(self) -> Path:
        return self.folder / "recipe"

    @property
    def models_dir(self) -> Path:
        return self.folder / "models"

    @property
    def cache_dir(self) -> Path:
        return self.folder / "cache"

    def image(self) -> str:
        """VM_IMAGE, by digest."""
        return self.spec.images["server"]

    def recipe(self) -> RecipeCheckout:
        return RecipeCheckout(
            self.ctx,
            owner=OWNER,
            name=RECIPE_NAME,
            repo=self.spec.pins["recipe_repo"],
            ref=self.spec.pins["recipe_ref"],
            folder=self.recipe_dir,
        )

    def link(self, build: Build) -> Path:
        """vm_link: the path run.sh reads the model through, `models/<the repo's last part>` in the kit's folder."""
        return self.models_dir / build.repo.rsplit("/", 1)[-1]

    def recipe_copy_path(self, build: Build) -> Path:
        """The recipe copy run.sh is started with: `spark-llm-<model>.yaml` in the kit's folder."""
        return self.folder / f"spark-llm-{build.model}.yaml"

    def log(self, build: Build) -> Path:
        """run.sh's output: `logs/vllm-myllmbox-<model>.log`."""
        return self.ctx.paths.logs / f"{self.name}-{build.model}.log"

    def recipe_copy(self, build: Build, context: str) -> str:
        """vm_recipe: the recipe as run.sh is to read it, after the image's PYTHONPATH is read (Docker asked in both
        modes). Each line it changes must be there exactly once, or RecipeError with python3's message; the recipe is
        read as python3's open() reads it (UTF-8, every line end a newline). Its patterns are vm_recipe's own,
        matched at a line's start as regular expressions; the model's is the recipe's line for the model the kit was
        made for, which the build names (its option recipe_model_line)."""
        ctx = self.ctx
        settings = ctx.settings
        pythonpath = vllm.image_pythonpath(ctx, self.image())
        try:
            source = ctx.files.read_text(self.recipe_dir / "recipe.yaml")
        except (OSError, UnicodeDecodeError) as error:
            raise RecipeError(traceback_last_line(error)) from None
        lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        model_line = build.options["recipe_model_line"]
        assert isinstance(model_line, str)  # the option's declared type (engine.toml), checked when the registry loads
        extra = f"--label {LABEL} {vllm.key_gate_flags(ctx, pythonpath)}"
        served = f"  served-model-name: {build.served}\n  middleware: {vllm.MIDDLEWARE}"
        for pattern, new, key in (
            (r"  image: ", f"  image: {self.image()}", "image"),
            (r"  docker_args: --security-opt seccomp=unconfined",
             f"  docker_args: --security-opt seccomp=unconfined {extra}", "docker_args"),
            (model_line, f"  model: {build.repo}", "model"),
            (r"  port: ", f"  port: {settings.port}", "port"),
            (r"  models_dir: ", f"  models_dir: {self.models_dir}", "models_dir"),
            (r"  cache_dir: ", f"  cache_dir: {self.cache_dir}", "cache_dir"),
            (r"  served-model-name: ", served, "served"),
            (r"  max-model-len: ", f"  max-model-len: {context}", "max-model-len"),
            (r"  hf-overrides: ", None, "hf-overrides"),  # the YaRN override: the native window needs none
        ):  # fmt: skip
            hits = [i for i, line in enumerate(lines) if re.match(pattern, line)]
            if len(hits) != 1:
                raise RecipeError(f"recipe.yaml: expected one line for {key}, found {len(hits)}")
            if new is None:
                del lines[hits[0]]
            else:
                lines[hits[0]] = new
        return HEADER + "\n".join(lines)

    # ---------------------------------------------------------------- the contract

    def context(self, build: Build) -> str:
        """CTX, which the model must take (a whole number of at most its native window, VM_MAX_CTX), then BIND, which
        must be every interface: run.sh publishes the port on all of them."""
        settings = self.ctx.settings
        context = settings.ctx
        limit = self.spec.max_ctx or 0
        message = f"CTX={context}: {self.name} serves at most the model's native {limit} tokens here"
        check_max_ctx(context, limit, message)
        if settings.bind != ALL_INTERFACES:
            raise SparkLlmError(
                f"{self.name}: the kit's run.sh publishes its port on every interface, so it cannot honor "
                f"BIND={settings.bind}"
            )
        return context

    def missing(self, build: Build) -> list[str]:
        """missing_for: the weights (their index), a download stopped part way, the recipe at its commit, the image,
        and the model link (`readlink -f` of the link and of the model folder must be the same)."""
        files, folder = self.ctx.files, self.model_dir(build)
        found = weights_missing(self.ctx, folder, WEIGHTS_MARKER)
        if has_partial_files(files, folder):
            found.append(f"a complete download (partial files in {folder}/.cache)")
        found += self.recipe().missing()
        if not Containers(self.ctx).image_present(self.image()):
            found.append(f"image {self.image()}")
        link = self.link(build)
        if readlink_f(files, link) != readlink_f(files, folder):
            found.append(f"the model link run.sh reads ({link})")
        return found

    def install(self, build: Build) -> None:
        """vm_install: the kit at its commit, the image unless Docker holds it, the kit's models/ and cache/ folders,
        and the link run.sh reads the model through (`ln -sfn`, replacing one already there)."""
        ctx = self.ctx
        self.recipe().ensure()
        Containers(ctx).pull(self.image(), if_absent=True)
        ctx.cmd.run(["mkdir", "-p", str(self.models_dir), str(self.cache_dir)])
        ctx.cmd.run(["ln", "-sfn", str(self.model_dir(build)), str(self.link(build))])

    def _begin(self) -> None:
        """vm_start's first check, in both modes, before its dry-run branch (1225): run.sh splits its Docker flags on
        white space, so a state folder with white space in its path (bash's class in the run's locale) is refused."""
        refuse_whitespace(
            str(self.ctx.paths.home),
            f"{self.name}: SPARK_LLM_HOME must not contain whitespace (run.sh splits its Docker flags on it)",
            self.ctx.settings.env,
        )

    def preview(self, build: Build, prepared: Prepared) -> None:
        """vm_start's dry-run branch (1226-1231): what it would write and run, then the copy's changed lines, or that
        the recipe is not fetched yet. A recipe without one line for a key ends the run there with python3's message
        and status 1, as set -e and pipefail end the oracle's preview pipeline (engine map G13)."""
        ctx = self.ctx
        self._begin()
        ctx.console.say(
            f"(dry run: would write {self.recipe_copy_path(build)} from the recipe and run its run.sh with it, "
            f"{prepared.context} ctx; output to {self.log(build)})"
        )
        recipe = self.recipe_dir / "recipe.yaml"
        if not ctx.files.is_file(recipe):
            ctx.console.say("(the recipe is not fetched yet: --install first)")
            return
        try:
            text = self.recipe_copy(build, prepared.context)
        except RecipeError as error:
            ctx.console.warn(str(error))  # the oracle's python3 dies with it, status 1
            raise Reported(str(error)) from None
        for line in text.split("\n"):
            if PREVIEW.match(line):
                ctx.console.info(f"    {line}")

    def launch(self, build: Build, prepared: Prepared) -> Launch:
        """vm_start in a real run, after stop_all: the white-space refusal, the recipe copy (else `could not write <cfg>
        from the recipe`), the say line, then `env -C <recipe> ./run.sh <cfg>` with its output to the log and
        /dev/null on its stdin, in the recipe scripts' environment plus the key, to its end. A failing run.sh: the
        log's last 30 lines, the container removed (silently) when it carries our label, then `myllmbox's run.sh
        failed (see <log>)`. The kit names the container (qwen38-flash-next), so one the owner started with the kit's
        own run.sh has that name too, and run.sh may have failed on that very conflict: the oracle removes whatever
        has the name (vm_start 1239), the package only its own (checkpoint 4, F10; listed: differences.toml,
        myllmbox-container-label)."""
        ctx = self.ctx
        self._begin()
        copy, log, name = self.recipe_copy_path(build), self.log(build), self.container_name(build)
        try:
            ctx.files.write_text(copy, self.recipe_copy(build, prepared.context))
        except RecipeError as error:
            ctx.console.warn(str(error))
            raise SparkLlmError(f"could not write {copy} from the recipe") from None
        except OSError as error:
            ctx.console.warn(traceback_last_line(error))
            raise SparkLlmError(f"could not write {copy} from the recipe") from None
        ctx.console.say(
            f"Starting {build.title} with {OWNER}'s run.sh ({prepared.context} ctx; its output: {log}; a first boot "
            "also builds the table map, ~15 min)"
        )
        argv = ["env", "-C", str(self.recipe_dir), "./run.sh", str(copy)]
        env = recipe_env(ctx.settings.env, **ApiKey(ctx).env(vllm.KEY_VARIABLE))
        if ctx.cmd.run(argv, env=env, input_file=NULL, log=log, check=False) != 0:
            show_log_tail(ctx, log, RUN_TAIL)
            containers = Containers(ctx)
            if containers.labeled(name):
                containers.remove(name, silent=True)
            raise SparkLlmError(f"{OWNER}'s run.sh failed (see {log})")
        return Launch(container=name)

    def check_alive(self, build: Build, launch: Launch) -> None:
        """The container runs; else its last 60 log lines, then it is removed: `container <name> exited (removed)`."""
        Containers(self.ctx).check_running(launch.container or self.container_name(build), remove=True)

    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        """write_active's vllm-myllmbox keys, in the oracle's order: the image and its ID, the recipe (its commit and
        the one checked out), the copy run.sh read, and the server's /version (unwrapped where it is written)."""
        found = Containers(self.ctx).image_keys(self.image())
        found |= self.recipe().run_config()
        return found | {"recipe_used": str(self.recipe_copy_path(build)), "vllm_version": vllm.server_version(self.ctx)}

    def owned_dirs(self) -> list[Path]:
        return [self.folder]

    def weight_dirs(self) -> list[Path]:
        return [self.models_dir, self.cache_dir]

    def images(self) -> dict[str, ImageRole]:
        return {self.image(): "pulled"}

    def container_name(self, build: Build) -> str:
        """The container run.sh names itself (1549), whatever the model."""
        return self.spec.pins["container"]


ENGINE = VllmMyllmbox
