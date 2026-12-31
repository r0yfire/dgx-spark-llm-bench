"""llama.cpp's server in Docker (spark-llm.sh: set_model_args 1285-1293, missing_for 1306-1309, install 294,
llama_start 1507-1519, wait_ready 1435, write_active 1577-1579).

The key file is mounted read-only and read with --api-key-file, so the key is in no argv. A build's options carry
what the model adds: its server arguments, the words the start says about its drafting, a separate draft model with
its arguments, which LLAMA_ABL_MTP turns on or off, and an image projector from another repo, which LLAMA_VISION
turns on or off (added after the Bash tool, which has no such option)."""

from pathlib import Path

from spark_llm.core.containers import LABEL, Containers
from spark_llm.core.engine import Engine, ExtraDownload, ImageRole, Launch, Prepared, pinned_repo
from spark_llm.core.gguf import first_gguf, missing_shards
from spark_llm.errors import SparkLlmError
from spark_llm.ports import has_content
from spark_llm.schema import Build

KEY_MOUNT = "/run/secrets/spark-llm-api-key"  # where the key file is mounted in the container
HEALTH = "curl -fs http://localhost:8000/health || exit 1"  # the container's health check, one argument
NO_DRAFTER = "no drafter"
PROJECTOR_LABEL = "vision projector"  # how the install and the missing items name it


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _words(value: object) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


class LlamaCpp(Engine):
    """The llama.cpp server image (LLAMA_IMAGE), one container `llm-<model>` behind BIND:PORT."""

    def image(self) -> str:
        return self.setting("LLAMA_IMAGE")

    def extra(self) -> str:
        """`${LLAMA_EXTRA:-${TIEL_EXTRA:-}}`: more server arguments, as text."""
        return self.variable("LLAMA_EXTRA", "TIEL_EXTRA")

    def _draft_model(self, build: Build) -> str | None:
        """The build's separate draft model in its folder, when it has one and LLAMA_ABL_MTP is on."""
        draft = _text(build.options.get("draft_model"))
        return draft if draft is not None and self.setting("LLAMA_ABL_MTP") == "on" else None

    def _projector(self, build: Build) -> tuple[str, str] | None:
        """The build's image projector: its file in the model's folder (mmproj) and the setting that names its repo
        (mmproj_repo); None for a build with neither. Nothing in the schema ties the two together, so a build with
        one and not the other is refused (SparkLlmError), at an install's or a start's first step (need_gb,
        context) and wherever the engine reads its projector."""
        file, setting = build.options.get("mmproj"), build.options.get("mmproj_repo")
        if file is None and setting is None:
            return None
        if not (isinstance(file, str) and isinstance(setting, str)):
            have, lacking = ("mmproj", "mmproj_repo") if file is not None else ("mmproj_repo", "mmproj")
            raise SparkLlmError(
                f"the {build.engine} build of {build.model} has the option {have} but not {lacking}: an image "
                "projector needs its file (mmproj) and the setting that names its repo (mmproj_repo)"
            )
        return file, setting

    def _mmproj(self, build: Build) -> str | None:
        """The build's image projector file when LLAMA_VISION is on; None when it is off or the build has none."""
        projector = self._projector(build)
        return projector[0] if projector is not None and self.setting("LLAMA_VISION") == "on" else None

    def need_gb(self, build: Build) -> int:
        self._projector(build)
        return super().need_gb(build)

    def context(self, build: Build) -> str:
        self._projector(build)
        return super().context(build)

    def drafting(self, build: Build) -> str:
        """What the start says it drafts with: the build's own words, or `no drafter` for a build whose draft model
        LLAMA_ABL_MTP turned off (llama_start 1509)."""
        if _text(build.options.get("draft_model")) is not None and self._draft_model(build) is None:
            return NO_DRAFTER
        return _text(build.options.get("drafting")) or NO_DRAFTER

    def model_args(self, build: Build) -> list[str]:
        """set_model_args: the build's server arguments, then `-md /models/<draft model>` and its arguments, then
        `--mmproj /models/<projector>` and its arguments when LLAMA_VISION is on."""
        args = _words(build.options.get("server_args"))
        draft = self._draft_model(build)
        if draft is not None:
            args += ["-md", f"/models/{draft}", *_words(build.options.get("draft_args"))]
        mmproj = self._mmproj(build)
        if mmproj is not None:
            args += ["--mmproj", f"/models/{mmproj}", *_words(build.options.get("mmproj_args"))]
        return args

    def missing(self, build: Build) -> list[str]:
        """missing_for: each missing GGUF shard (or the GGUF weights), the draft model when it is used, the image
        projector when LLAMA_VISION is on, the image."""
        folder = self.model_dir(build)
        first = first_gguf(self.ctx.files, folder)
        found = missing_shards(self.ctx.files, first) if first is not None else [f"GGUF weights ({folder})"]
        draft = self._draft_model(build)
        if draft is not None and not has_content(self.ctx.files, folder / draft):
            found.append(f"MTP draft model ({folder}/{draft})")
        mmproj = self._mmproj(build)
        if mmproj is not None and not has_content(self.ctx.files, folder / mmproj):
            found.append(f"{PROJECTOR_LABEL} ({folder}/{mmproj})")
        if not Containers(self.ctx).image_present(self.image()):
            found.append(f"image {self.image()}")
        return found

    def extra_downloads(self, build: Build) -> list[ExtraDownload]:
        """The build's image projector, after its weights, whatever LLAMA_VISION says (as the MTP draft model comes
        whatever LLAMA_ABL_MTP says): its one file from the repo its setting names (pinned_repo)."""
        projector = self._projector(build)
        if projector is None:
            return []
        file, setting = projector
        repo, revision = pinned_repo(self.ctx, setting)
        return [ExtraDownload(PROJECTOR_LABEL, repo, revision, self.model_dir(build), files=(file,))]

    def install(self, build: Build) -> None:
        """`run docker pull "$LLAMA_IMAGE"`, every time."""
        Containers(self.ctx).pull(self.image())

    def launch(self, build: Build, prepared: Prepared) -> Launch:
        """llama_start: say what starts, then `docker run -d` the server with the model's first GGUF shard, the
        key file mounted, the model's arguments and the CTX. Its dry run is this same code: the say, and the
        `+ docker run` line `run` prints."""
        ctx = self.ctx
        folder = self.model_dir(build)
        first = first_gguf(ctx.files, folder)
        shown = Path(str(first)).name if first is not None else "gguf"  # basename "${f:-gguf}"
        vision = ", vision" if self._mmproj(build) is not None else ""
        ctx.console.say(
            f"Starting {build.title} ({shown}) on llama.cpp ({self.drafting(build)}{vision}, {prepared.context} ctx)"
        )
        model = "" if first is None else str(first).removeprefix(f"{folder}/")  # ${f#"$d"/}
        name = self.container_name(build)
        settings = ctx.settings
        argv = [
            "docker", "run", "-d", "--name", name, "--label", LABEL, "--gpus", "all",
            "-p", f"{settings.bind}:{settings.port}:8000",
            "--health-cmd", HEALTH, "--health-interval", "30s", "--health-start-period", "10m",
            "-v", f"{folder}:/models:ro", "-v", f"{ctx.paths.key_file}:{KEY_MOUNT}:ro", self.image(),
            "-m", f"/models/{model}", "--alias", build.served, "-ngl", "99", "--jinja", "-fa", "on",
            "--ctx-size", prepared.context, "-np", "1", *prepared.model_args,
            "--host", "0.0.0.0", "--port", "8000", "--api-key-file", KEY_MOUNT, *self.words(self.extra()),
        ]  # fmt: skip
        ctx.cmd.run(argv)
        return Launch(container=name)

    def check_alive(self, build: Build, launch: Launch) -> None:
        """The container runs, else its last 60 log lines and `container <name> exited` (it is not removed)."""
        Containers(self.ctx).check_running(launch.container or self.container_name(build))

    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        """write_active's llamacpp keys: the image and its ID, the GGUF it serves, the extra arguments, and
        LLAMA_ABL_MTP for a build with a separate draft model, LLAMA_VISION for a build with an image projector."""
        first = first_gguf(self.ctx.files, self.model_dir(build))
        config = {
            **Containers(self.ctx).image_keys(self.image()),
            "gguf": "" if first is None else first.name,
            "extra": self.extra(),
        }
        if _text(build.options.get("draft_model")) is not None:
            config["llama_abl_mtp"] = self.setting("LLAMA_ABL_MTP")
        if self._projector(build) is not None:
            config["llama_vision"] = self.setting("LLAMA_VISION")
        return config

    def images(self) -> dict[str, ImageRole]:
        return {self.image(): "pulled"}


ENGINE = LlamaCpp
