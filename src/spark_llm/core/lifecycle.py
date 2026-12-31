"""The shared flows every engine plugs into: install, start, stop, status and cleanup, in the oracle's order
(spark-llm.sh install_model 285-305, start_model 1521-1566, stop_all 1469-1483, status 1629-1645, cleanup 1827-1854).

The flows never branch on an engine's name: each step that differs is a hook of the engine (core.engine.Engine), and
what the oracle does once for all engines (the container sweep, one `du`, one `rm -rf` of the weights) is done here
once, from what every engine declares."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from spark_llm.core.apikey import ApiKey
from spark_llm.core.containers import Containers
from spark_llm.core.context import Ctx
from spark_llm.core.downloads import Downloads, make_dirs
from spark_llm.core.engine import Engine, Prepared, dflash2_drafter
from spark_llm.core.serving import wait_ready
from spark_llm.core.shellwords import check_words, lines
from spark_llm.core.state import ActiveState
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.ports import Quiet
from spark_llm.schema import Build

LEVELS = ("stop", "containers", "weights", "all")


PORT_FREE_TRIES = 60  # stop_all: seconds to wait for PORT to be free


class Lock(Protocol):
    """The benchmark lock as the flows take it (core.lock.BenchLock); the caller lets it go."""

    def acquire(self) -> None: ...


class BenchmarkCleanup(Protocol):
    """A benchmark's part in `cleanup containers` (the Benchmark contract): its containers and networks removed
    before any image, its images after the engines' (spark-llm.sh 1845-1847: Cybench's)."""

    def cleanup_containers(self) -> None: ...

    def cleanup_images(self) -> list[str]: ...


class Lifecycle:
    """The flows over `engines`, one for each engine the registry declares, in registry order. `lock` is taken where
    the oracle first makes the state folder, by an install and a real start only; `benchmarks` add their part to
    cleanup."""

    def __init__(
        self,
        ctx: Ctx,
        engines: Sequence[Engine],
        *,
        lock: Lock | None = None,
        benchmarks: Sequence[BenchmarkCleanup] = (),
    ) -> None:
        self.ctx = ctx
        self.engines = list(engines)
        self._lock = lock
        self._benchmarks = list(benchmarks)

    def engine(self, name: str) -> Engine:
        return next(engine for engine in self.engines if engine.name == name)

    def _take_lock(self) -> None:
        if self._lock is not None:
            self._lock.acquire()

    def _resolve(self, model: str, engine_name: str | None) -> Build:
        """The build an install or a start is for (norm, engine_for), refused before anything else happens when it
        has half a DFlash2 drafter (dflash2_drafter): nothing in the schema ties the two options together, and the
        engine would otherwise meet it only where it reads its drafter (an install's extra downloads come after the
        whole download of the weights)."""
        build = self.ctx.registry.resolve(model, engine_name)
        dflash2_drafter(self.ctx, build)
        return build

    # ---------------------------------------------------------------- install

    def install(self, model: str, engine_name: str | None = None) -> None:
        """install_model: resolve (a build with half a DFlash2 drafter refused there), the disk need, the preflight
        (Docker for a docker engine, the state folders, the free space), then, holding the lock, the Hugging Face CLI,
        the build's download, each extra download, the engine's own install, and `Installed M (E)`."""
        ctx = self.ctx
        build = self._resolve(model, engine_name)
        engine = self.engine(build.engine)
        downloads = Downloads(ctx)
        downloads.preflight(engine.spec, engine.need_gb(build))
        self._take_lock()  # after preflight's make_dirs: the oracle has made the state folder by then
        downloads.ensure_hf_cli()
        engine.download(build)
        for extra in engine.extra_downloads(build):
            ctx.console.say(f"Downloading the {extra.label} ({extra.repo})")
            downloads.hf_fetch(extra.repo, extra.local_dir, files=extra.files, revision=extra.revision)
        engine.install(build)
        ctx.console.say(f"Installed {build.model} ({build.engine})")

    # ---------------------------------------------------------------- start

    def start(self, model: str, engine_name: str | None = None) -> None:
        """start_model, in the oracle's order: resolve (a build with half a DFlash2 drafter refused there), check_bind,
        the engine's context (its CTX checks), Docker for a docker engine, every engine's settings check in registry
        order, the missing files and the model's arguments, then the verdict: a real run fails on anything missing,
        before stopping what serves; a dry run says it and goes on. A word of the engine's *_EXTRA text that cannot be
        expanded as bash would is refused next, in both modes (shellwords.check_words; the oracle globs it after
        stop_all), then a key file that is not UTF-8 text (ApiKey.check; the oracle reads any bytes). Then the state
        folders and, in a real run only, the lock, the key and the engine's prepare step; stop_all; a dry run previews
        the start and ends there; a real run launches, waits for the server (its liveness checked each round, the key
        check after), runs the engine's after-ready check and writes the active state."""
        ctx = self.ctx
        dry_run = ctx.settings.dry_run
        build = self._resolve(model, engine_name)
        ctx.settings.check_bind()
        engine = self.engine(build.engine)
        context = engine.context(build)
        if engine.spec.kind == "docker":
            Containers(ctx).need_docker()
        for each in self.engines:
            each.check_settings(build)
        missing = engine.missing(build)
        prepared = Prepared(context, engine.model_args(build))
        self._verdict(build, missing)
        check_words(engine.extra())  # a *_EXTRA word it cannot pass on as bash would: refused before any stop
        ApiKey(ctx).check()  # a key file that is not UTF-8 text: refused before any stop, in both modes
        make_dirs(ctx)
        if not dry_run:
            self._take_lock()
            ApiKey(ctx).ensure()
            prepared = engine.prepare(build, prepared)
        self.stop_all()
        if dry_run:
            engine.preview(build, prepared)
            return
        launch = engine.launch(build, prepared)
        wait_ready(
            ctx,
            model=build.model,
            served=build.served,
            engine_name=build.engine,
            must_refuse=engine.spec.must_refuse_extra,
            check_alive=lambda: engine.check_alive(build, launch),
            on_fail=self.stop_all,
        )
        engine.after_ready(build, prepared)
        ActiveState(ctx).write(build, prepared.context, lambda: engine.run_config(build, prepared, launch))

    def _verdict(self, build: Build, missing: list[str]) -> None:
        """check_runnable's end (1379-1382): the missing items on one line, separated by "; "."""
        if not missing:
            return
        items = "; ".join(missing)
        m, e = build.model, build.engine
        if self.ctx.settings.dry_run:
            self.ctx.console.say(f"(dry run: {m} on {e} is not installed yet; missing: {items})")
            return
        raise SparkLlmError(f"cannot start {m} on {e}, missing: {items} (run --install {m} --engine {e})")

    # ---------------------------------------------------------------- stop

    def stop_all(self) -> None:
        """stop_all: every container of ours, once, before anything else (when Docker is installed); then each
        engine's own processes, in registry order; the active state (kept under --dry-run); then, in a real run, up
        to 60 s for PORT to be free. A stop, every start and every cleanup level come through here."""
        ctx = self.ctx
        if ctx.cmd.which("docker") is not None:
            containers = Containers(ctx)
            for name in containers.ours():
                ctx.console.say(f"Stopping {name}")
                containers.remove(name)
        for engine in self.engines:
            engine.stop()
        ActiveState(ctx).clear()
        if ctx.settings.dry_run:
            return
        waited = 0
        while ctx.procs.port_listening(ctx.settings.port):
            if waited >= PORT_FREE_TRIES:
                raise SparkLlmError(
                    f"port {ctx.settings.port} is still in use after stopping everything (ss -ltnp to see by what)"
                )
            ctx.clock.sleep(1)
            waited += 1

    # ---------------------------------------------------------------- status

    def status(self) -> None:
        """status: our containers (as `docker ps` prints them), every engine's own lines in registry order, the
        active model, the memory, the disk use of models/* and every engine's folders in one `du`, and the key
        file. A failing listing or `free` ends the run there with its status, as set -euo pipefail ends the
        oracle's (CommandFailed)."""
        ctx = self.ctx
        ctx.console.say("Containers")
        if ctx.cmd.which("docker") is not None:
            containers = Containers(ctx)
            names = containers.ours()
            for name in names:
                containers.show_status(name)
            if not names:
                ctx.console.info("  none")
        else:
            ctx.console.info("  (docker is not installed)")
        for engine in self.engines:
            for line in engine.status_lines():
                ctx.console.say(line)
        ctx.console.say(f"Active: {ActiveState(ctx).shown()}")
        ctx.console.say("Memory")
        memory = ctx.cmd.query(["free", "-g"], show_stderr=True)
        for line in lines(memory.stdout)[:2]:  # | sed -n 1,2p
            ctx.console.info(line)
        if memory.returncode != 0:  # pipefail: free's status, after sed printed what it got
            raise CommandFailed(["free", "-g"], memory.returncode, "", shown=True)
        ctx.console.say("Disk")
        models = ctx.files.glob(ctx.paths.models, "*")
        candidates = [*models, *(folder for engine in self.engines for folder in engine.owned_dirs())]
        paths = [str(path) for path in candidates if ctx.files.exists(path)]
        if paths:
            ctx.cmd.query(["du", "-sh", *paths], show_stdout=True)  # 2>/dev/null || true
        if not models:
            ctx.console.info("  no models installed")
        ctx.console.info(f"API key file: {ctx.paths.key_file}")

    # ---------------------------------------------------------------- cleanup

    def cleanup(self, level: str | None = None) -> int:
        """cleanup: `stop` stops every server; `containers` also removes the engines' pulled and built images (and the
        benchmarks' containers before them, their images after); `weights` also deletes the downloaded weights in one
        `rm -rf`, each strictly below the state folder (`_check_below_home`); `all` deletes the state folder, after the
        oracle's guard and one on the resolved folder (`_check_deletable`). Shows the usage and asks first (unless
        --yes). Without a level, it asks for one. Returns the run's status (1 when no level could be read)."""
        ctx = self.ctx
        if not level:  # level="${1:-}"; [ -z "$level" ]: an empty level asks too
            try:
                level = self._ask_level()
            except EOFError:  # read fails at the end of the input: set -e ends the script, saying nothing
                return 1
            if level is None:
                return 0
        if level not in LEVELS:
            raise SparkLlmError(f"unknown cleanup level '{level}' (stop, containers, weights or all)")
        base = str(ctx.paths.home)
        if level == "all":
            home = ctx.settings.env.get("HOME")
            if base.removesuffix("/") in ("", (home or "").removesuffix("/")):  # ${BASE%/}, ${HOME%/}
                raise SparkLlmError(f"refusing to delete '{base}': point SPARK_LLM_HOME at a folder of its own")
            if home is None:  # a non-interactive bash leaves HOME unset; set -u stops the oracle here
                raise SparkLlmError(
                    f"refusing to delete '{base}': HOME is not set, so it cannot be told from your home folder"
                )
            self._check_deletable(base, home)
        weights = [ctx.paths.models, *(folder for engine in self.engines for folder in engine.weight_dirs())]
        if level in ("weights", "all"):
            self._check_below_home(level, weights)
        ctx.console.say("Current usage:")
        usage = ctx.cmd.query(["du", "-sh", base, *self._contents(ctx.paths.home)]).stdout  # 2>/dev/null
        for line in lines(usage):
            ctx.console.info(f"  {line}")  # | sed 's/^/  /'
        if not ctx.console.confirm(f"Proceed with cleanup level '{level}'? This cannot be undone."):
            ctx.console.info("aborted")
            return 0
        self.stop_all()
        if level == "stop":
            return 0
        if ctx.cmd.which("docker") is not None:
            for benchmark in self._benchmarks:
                benchmark.cleanup_containers()
            images = [image for engine in self.engines for image, role in engine.images().items() if role != "base"]
            images += [image for benchmark in self._benchmarks for image in benchmark.cleanup_images()]
            for image in images:
                # an image pinned by digest goes with the tag it was read from, since Docker removes an image only once
                # no tag references it (differences.toml, pinned-images). v1.0.0 pulled the vLLM and llama.cpp images
                # by those tags, so this removes the image a v1.0.0 install pulled too, as v1.0.0's own cleanup does,
                # though the pins now name newer images. vllm-flash's image has no such tag: the package removes its
                # own build only, and v1.0.0's stays. Not when the user set the image, even to the pinned reference
                # (the oracle removes that name alone).
                tag = ctx.registry.image_tag(image, ctx.settings.env)
                argv = ["docker", "rmi", image, *([tag] if tag else [])]
                ctx.cmd.run(argv, quiet=Quiet.ALL, check=False)  # run -qq ... || true
        if level == "containers":
            return 0
        ctx.cmd.run(["rm", "-rf", *(str(folder) for folder in weights)])
        if level == "weights":
            return 0
        ctx.cmd.run(["rm", "-rf", base])
        if not ctx.settings.dry_run:
            ctx.console.say(f"Removed {base}")
        return 0

    def _check_deletable(self, base: str, home: str) -> None:
        """`cleanup all`'s second guard, after the oracle's (which compares text only): refuse when the state folder,
        resolved (every link followed, `.` and `..` taken as the kernel takes them), is the root folder, the
        resolved home folder or one of its parents, or the current folder or one of its parents (when the current
        folder can be read: Settings.folder). `$HOME/..`, a home reached through a linked parent folder,
        SPARK_LLM_HOME=. and the like pass the oracle's guard, and its `rm -rf` would take them (listed:
        differences.toml, cleanup-all-resolved-guard)."""
        reason = self._why_not_deletable(self.ctx.files.resolve(self.ctx.paths.home), home)
        if reason is not None:
            raise SparkLlmError(f"refusing to delete '{base}': {reason}: point SPARK_LLM_HOME at a folder of its own")

    def _why_not_deletable(self, target: Path, home: str) -> str | None:
        """What the resolved state folder `target` is or holds that must not be deleted, or None."""
        if target == Path("/"):
            return "it is the root folder"
        places = [("your home folder", Path(home))] if Path(home).is_absolute() else []
        folder = self.ctx.settings.folder()
        places += [] if folder is None else [("the current folder", folder)]
        for name, place in places:
            resolved = self.ctx.files.resolve(place)
            if target == resolved:
                return f"it is {name} ({resolved})"
            if target in resolved.parents:
                return f"it holds {name} ({resolved})"
        return None

    def _check_below_home(self, level: str, folders: list[Path]) -> None:
        """Before `weights` or `all` shows, asks, stops or removes anything: every folder its `rm -rf` of the weights
        names (models and each engine's weight_dirs(); the oracle names them by hand, spark-llm.sh 1850) must be
        strictly below the state folder as written (absolute, the state folder as it is spelled followed by names
        only, no `..`). An engine that names the state folder, an empty or relative path, a `..` or anything outside is
        a bug: SparkLlmError `internal: ...`, and nothing is removed.

        Then where the kernel finds it (the folders on the way resolved, Files.resolve; its last part is not: rm -rf
        removes a link it is given, never what it leads to, so a models folder linked to another disk is removed as
        the oracle removes it, the link). A folder that a link on the way leads out of the state folder (an owner who
        moved an engine's folder to another disk and left a link at its name) is removed as the oracle removes it,
        through the link, unless it is then the root folder, the resolved home folder or one of its parents, the
        state folder or one of its parents: that refuses, naming the link (`_why_not_removable`; differences.toml,
        cleanup-linked-folder). `all`'s own removal of the state folder is held by its guards
        (`_check_deletable`)."""
        home = self.ctx.paths.home
        real_home = self.ctx.files.resolve(home)
        for folder in folders:
            written = folder.is_absolute() and folder.is_relative_to(home) and folder != home
            if not (written and ".." not in folder.relative_to(home).parts):
                raise SparkLlmError(
                    f"internal: cleanup {level} would remove '{folder}', which is not a folder inside the state "
                    f"folder '{home}'"
                )
            target = self.ctx.files.resolve(folder.parent) / folder.name
            if real_home in target.parents:
                continue
            reason = self._why_not_removable(target, real_home)
            if reason is not None:
                raise SparkLlmError(
                    f"refusing to delete '{folder}': through the link '{self._link_on_the_way(folder)}' it is "
                    f"{reason}: point the link at a folder of its own"
                )

    def _why_not_removable(self, target: Path, real_home: Path) -> str | None:
        """What `target`, a weight folder as a link on its way resolves it, is that cleanup must never remove: the
        root folder, the resolved home folder (HOME, when set and absolute) or one of its parents, the resolved state
        folder or one of its parents; None for any other folder."""
        if target == Path("/"):
            return "the root folder"
        home = self.ctx.settings.env.get("HOME", "")
        places = [("your home folder", self.ctx.files.resolve(Path(home)))] if Path(home).is_absolute() else []
        places.append(("the state folder", real_home))
        for name, place in places:
            if target == place:
                return f"{name} ({place})"
            if target in place.parents:
                return f"a parent of {name} ({target})"
        return None

    def _link_on_the_way(self, folder: Path) -> Path:
        """The first link on the way from the state folder down to `folder`'s parent: the one that leads it out."""
        home = self.ctx.paths.home
        for part in folder.relative_to(home).parts[:-1]:
            home = home / part
            if self.ctx.files.is_symlink(home):
                return home
        return folder.parent

    def _contents(self, folder: Path) -> list[str]:
        """`"$BASE"/*` unquoted: what it names, or the pattern itself when it names nothing."""
        found = self.ctx.files.glob(folder, "*")
        return [str(path) for path in found] if found else [f"{folder}/*"]

    def _ask_level(self) -> str | None:
        """The level menu (cleanup without a level): None when the answer names no level."""
        console = self.ctx.console
        console.info("  1) stop      stop model servers")
        console.info("  2) containers  stop + remove Docker images and Cybench containers")
        console.info("  3) weights   containers + delete downloaded model weights")
        console.info(
            f"  4) all       everything under {self.ctx.paths.home} (weights, PolyStrata, Strata, Cybench, results, "
            "venv, API key)"
        )
        answer = console.ask("Level [1-4]: ")
        return {"1": "stop", "2": "containers", "3": "weights", "4": "all"}.get(answer)
