"""The engine contract: what the shared flows (core.lifecycle) ask of every engine, and the pieces engines share.

Derived from what all nine engines do in the Bash script. The Lifecycle calls the hooks in the oracle's order:
`context`, every engine's `check_settings`, `missing`, `model_args` and the missing verdict before anything is stopped;
`prepare` (real run) before `stop_all`; `launch` (real run) or `preview` (dry run) after it; then `check_alive` each
round of readiness, `after_ready` and `run_config`. An engine holds no model id: what a model needs comes from its
builds' options.

Each engine lives in `engines/<folder>/engine.py` and names its class `ENGINE` there (app.engine_class finds it by
folder); every engine the registry declares has one.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

from spark_llm.core.context import Ctx
from spark_llm.core.downloads import Downloads
from spark_llm.core.serving import show_log_tail
from spark_llm.core.shellwords import shell_words
from spark_llm.environment import Environment
from spark_llm.errors import EngineExited, SparkLlmError
from spark_llm.ports import has_content
from spark_llm.schema import Build, EngineSpec

# What an engine image is to cleanup (`docker rmi`, spark-llm.sh 1847): pulled or built here is removed, a base image
# a build starts from (vllm-flash's VF_BASE) never is.
type ImageRole = Literal["pulled", "built", "base"]


@dataclass(frozen=True)
class Prepared:
    """What a start passes from its checks to the launch, built by the Lifecycle in every mode.

    `context` is the CTX text the engine passes on: `engine.context(build)`, the raw CTX or the engine's default when
    CTX is unset (strata's 1048576), so the preview, the run config and `.active.json` all get it. `model_args` are
    `engine.model_args(build)` (set_model_args, spark-llm.sh 1282-1297). `config` is what a real run's `prepare` wrote
    (the PolyStrata and Strata run configs, 1546)."""

    context: str
    model_args: list[str] = field(default_factory=list)
    config: Path | None = None


@dataclass(frozen=True)
class Launch:
    """What `launch` started: its container (docker engines), and the facts it computed after stop_all that the run
    config records (`facts`: vLLM's config fix), so the contract holds no engine's own field."""

    container: str | None = None
    facts: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Identity:
    """A native process an engine starts: its PID file ("PID START"), the marker its command line holds, and the name
    native_stop and native_status say (spark-llm.sh 58-172, 784-785)."""

    pid_file: Path
    marker: str
    label: str


@dataclass(frozen=True)
class ExtraDownload:
    """A download an install makes after the build's own (the DFlash2 drafter, spark-llm.sh 288-291; a llama.cpp
    build's image projector): said as `Downloading the <label> (<repo>)`, then `hf download <repo> [<file>]...
    [--revision <revision>] --local-dir <local_dir>`. No files: the whole repo (the drafter)."""

    label: str
    repo: str
    revision: str | None
    local_dir: Path
    files: tuple[str, ...] = ()


DRAFTER_LABEL = "DFlash2 drafter"  # how the install and the missing items name it (spark-llm.sh 289, 1305, 1331)


def dflash2_drafter(ctx: Ctx, build: Build) -> ExtraDownload | None:
    """The build's DFlash2 drafter, which TensorFold and vLLM share (spark-llm.sh drafter_27b 282 and install_model
    288-291): the download an install makes, `hf download <repo> [--revision <revision>] --local-dir
    <state folder>/models/<option drafter>` from the repo the setting its option drafter_repo names holds, whose folder
    a start reads (`local_dir`). The setting's revision pins its default repo only (the oracle downloads the
    repo's head); another repo is downloaded as given. None for a build with neither option. Nothing in the schema
    ties the two together, so a build with one and not the other is refused (SparkLlmError): by an install or a start
    as soon as it resolves the build (Lifecycle), and wherever an engine asks for its drafter."""
    folder, setting = build.options.get("drafter"), build.options.get("drafter_repo")
    if folder is None and setting is None:
        return None
    if not (isinstance(folder, str) and isinstance(setting, str)):
        have, lacking = ("drafter", "drafter_repo") if folder is not None else ("drafter_repo", "drafter")
        raise SparkLlmError(
            f"the {build.engine} build of {build.model} has the option {have} but not {lacking}: a DFlash2 drafter "
            "needs its folder (drafter) and the setting that holds its repo (drafter_repo)"
        )
    repo, revision = pinned_repo(ctx, setting)
    return ExtraDownload(DRAFTER_LABEL, repo, revision, ctx.paths.models / folder)


def pinned_repo(ctx: Ctx, setting: str) -> tuple[str, str | None]:
    """The repo the setting `setting` names, and the revision to download it at: the setting's own revision when the
    repo is its default, which that revision pins; None for another repo, which is downloaded as given (its head)."""
    declared = ctx.registry.setting(setting)
    repo = declared.value_in(ctx.settings.env)
    return repo, declared.revision if repo == declared.default else None


class NativeServer:
    """A native process of an engine (spark-llm.sh native_launch, native_pid, native_stop, native_status 800-847, 1627):
    started detached in its own session with an explicit environment, found by its PID file and marker, stopped with
    its whole session."""

    def __init__(self, ctx: Ctx, identity: Identity) -> None:
        self._ctx = ctx
        self.identity = identity

    def launch(self, argv: list[str], *, env: Environment, log: Path, cwd: Path | None = None) -> None:
        """native_launch: `argv` in a new session, its output to `log`, its PID file written."""
        self._ctx.procs.launch(argv, cwd=cwd, env=env, pid_file=self.identity.pid_file, log=log)

    def pid(self) -> int | None:
        """native_pid: the PID while the process its PID file names runs, with the marker in its command line."""
        return self._ctx.procs.pid_of(self.identity.pid_file, self.identity.marker)

    def alive(self) -> bool:
        """native_alive."""
        return self.pid() is not None

    def stop(self) -> None:
        """native_stop, its messages naming the label."""
        self._ctx.procs.stop(self.identity.pid_file, self.identity.label, self.identity.marker)

    def status_line(self) -> str:
        """native_status: `<label>: running (pid <pid>)` or `<label>: not running` (a bold line)."""
        pid = self.pid()
        return f"{self.identity.label}: not running" if pid is None else f"{self.identity.label}: running (pid {pid})"


def weights_missing(ctx: Ctx, folder: Path, marker: str = "config.json") -> list[str]:
    """missing_for's weights item (spark-llm.sh 1303, 1329, 1333, 1338, 1344, 1350): `[ -s
    <folder>/<marker> ] || echo "weights (<folder>)"`, as a list of none or that one item. The marker is the file a
    complete download of the build holds: config.json for most, model.safetensors.index.json for vllm-myllmbox."""
    return [] if has_content(ctx.files, folder / marker) else [f"weights ({folder})"]


def check_max_ctx(context: str, limit: int, message: str) -> None:
    """`[[ "$CTX" =~ ^[0-9]+$ ]] && [ "$CTX" -le LIMIT ] || die "<message>"` (spark-llm.sh 1526-1539): the engine's
    own message when CTX is not a whole number of at most `limit` tokens."""
    if not (context.isascii() and context.isdigit() and int(context) <= limit):
        raise SparkLlmError(message)


class Engine(ABC):
    """One engine, built for a run (`ctx`) from its declaration (`spec`). The hooks below are what the Lifecycle
    calls; a default is what most engines do, and an engine overrides what it does otherwise."""

    def __init__(self, ctx: Ctx, spec: EngineSpec) -> None:
        self.ctx = ctx
        self.spec = spec

    @property
    def name(self) -> str:
        return self.spec.name

    # ---------------------------------------------------------------- helpers for the engines

    def setting(self, name: str) -> str:
        """The value of a declared setting as the oracle reads it (its default when unset or, mostly, empty)."""
        return self.ctx.registry.setting(name).value_in(self.ctx.settings.env)

    def variable(self, *names: str) -> str:
        """`${A:-${B:-}}`: the first of the variables `names` that is set and not empty, else "" (the *_EXTRA
        variables, which no declaration holds)."""
        return next((value for name in names if (value := self.ctx.settings.env.get(name, ""))), "")

    def path(self, key: str) -> Path:
        """One of the engine's own files or folders: `<state folder>/<its paths.key>`."""
        return self.ctx.paths.home / self.spec.paths[key]

    def model_dir(self, build: Build) -> Path:
        """`mdir M E`: the build's folder under models/ (spark-llm.sh 228)."""
        return self.ctx.paths.models / build.folder

    def words(self, text: str) -> list[str]:
        """`text` as the unquoted words the Bash script passes (shell_words)."""
        return shell_words(self.ctx, text)

    def extra(self) -> str:
        """The engine's *_EXTRA text, more server arguments as the user wrote them (`${VG_EXTRA:-}`), which its start
        passes on as words (`words`); "" for an engine that takes none. A start refuses a word of it that cannot be
        expanded as bash would before anything is stopped (Lifecycle.start, shellwords.check_words)."""
        return ""

    # ---------------------------------------------------------------- the contract

    def check_settings(self, target: Build) -> None:
        """check_options (spark-llm.sh 1357-1373), for this engine's own variables: each declared setting checked on
        every start (`checked = "start"`), or on a start of this engine (`"engine_start"`), must keep its rule, else
        the oracle's message. Called on every engine, in registry order, on every start; an engine may also refuse a
        target its variables do not apply to."""
        env = self.ctx.settings.env
        values = {"PORT": self.ctx.settings.port, "BIND": self.ctx.settings.bind, "CTX": self.ctx.settings.ctx}
        values |= {name: setting.value_in(env) for name, setting in self.ctx.registry.settings.items()}
        for setting in self.spec.env:
            if setting.checked == "start" or (setting.checked == "engine_start" and target.engine == self.name):
                problem = setting.problem(values[setting.name], values)
                if problem is not None:
                    raise SparkLlmError(problem)

    def context(self, build: Build) -> str:
        """The CTX text this engine passes on (Prepared.context): CTX as given, by default. An engine with a limit
        checks it here with the oracle's test and message (check_max_ctx), and may raise any refusal the oracle makes
        in start_model's checks (1524-1540)."""
        return self.ctx.settings.ctx

    def model_args(self, build: Build) -> list[str]:
        """The flags the model adds to the server's command line (set_model_args), in every mode: none by default."""
        return []

    def need_gb(self, build: Build) -> int:
        """The free space an install needs (disk_gb, spark-llm.sh 257-268)."""
        return build.disk_gb

    def download(self, build: Build) -> None:
        """An install's download of the build's weights (download, 270-280)."""
        Downloads(self.ctx).hf_download(build.repo, build.revision, build.include, self.model_dir(build))

    def extra_downloads(self, build: Build) -> list[ExtraDownload]:
        """What an install downloads after the build's weights (288-291): nothing by default."""
        return []

    @abstractmethod
    def missing(self, build: Build) -> list[str]:
        """What a start of `build` needs that is not there, one item each (missing_for 1299-1355); none: runnable."""

    @abstractmethod
    def install(self, build: Build) -> None:
        """The engine's own install, after the downloads (install_model's `case`, 292-303)."""

    def prepare(self, build: Build, prepared: Prepared) -> Prepared:
        """A real run's step before stop_all (1546): returns `prepared` with what it wrote. Nothing by default."""
        return prepared

    def preview(self, build: Build, prepared: Prepared) -> None:
        """A dry run's start, after stop_all, in place of `launch`: by default `launch` itself, whose changes go
        through Commands.run (printed, not run) and whose key comes from ApiKey.env (empty under dry run): exact for
        an engine whose start function has no dry-run branch of its own."""
        self.launch(build, prepared)

    @abstractmethod
    def launch(self, build: Build, prepared: Prepared) -> Launch:
        """Start the server, after stop_all (the engine's start function, 1550-1561). The checks the oracle makes
        there (the engine's own port, the config fix, the recipe copy) are here, never in `prepare`, as in the
        oracle."""

    @abstractmethod
    def check_alive(self, build: Build, launch: Launch) -> None:
        """wait_ready's liveness check (1428-1446): EngineExited when the server is gone, carrying the tail to show
        and the cleanup; it prints and stops nothing itself (wait_ready does)."""

    def after_ready(self, build: Build, prepared: Prepared) -> None:  # noqa: B027 - a hook most engines leave empty
        """A check once the server answers (1564): nothing by default."""

    @abstractmethod
    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        """The engine's own keys of `.active.json` (write_active 1572-1605), in the order the oracle computes them."""

    def stop(self) -> None:  # noqa: B027 - a hook the docker engines leave empty
        """Stop this engine's native processes (stop_all 1474-1478). A docker engine stops nothing of its own: the
        container sweep is shared."""

    def status_lines(self) -> list[str]:
        """This engine's lines in `status` (1635-1637): none by default."""
        return []

    def owned_dirs(self) -> list[Path]:
        """The folders whose disk use `status` shows (1641): none by default."""
        return []

    def weight_dirs(self) -> list[Path]:
        """The folders `cleanup weights` removes besides models/ (1850): none by default."""
        return []

    def images(self) -> dict[str, ImageRole]:
        """The Docker images it uses, each with its role (cleanup 1847): none by default."""
        return {}

    def identities(self) -> list[Identity]:
        """The native processes it starts (PID file, marker, label): none by default."""
        return []

    def container_name(self, build: Build) -> str:
        """The container a start of `build` runs in (1549): `llm-<model>`."""
        return f"llm-{build.model}"


class SingleNativeServer(Engine):
    """An engine whose start runs one native server and nothing beside it (TensorFold, PolyStrata, Strata): `identity()`
    names the server (its PID file, marker and label) and `log(build)` is the log it writes. From those this gives the
    hooks the three engines share word for word: the liveness check (wait_ready 1429-1431: `tail
    -40 <log>; die "<label> exited"`), native_stop of the server and its native_status line. `stop` and
    `status_lines` go through `identities()`, the hook the oracle-backed identity tests check, so what those tests
    prove is what stop and status use."""

    LOG_TAIL: ClassVar[int] = 40  # tail -40 of the server's log when it is gone

    @abstractmethod
    def identity(self) -> Identity:
        """The server's PID file, marker and label."""

    @abstractmethod
    def log(self, build: Build) -> Path:
        """The log the server of `build` writes, whose tail a failed start shows."""

    def check_alive(self, build: Build, launch: Launch) -> None:
        """The server gone: its log's tail, then `<label> exited` (nothing else is left to stop)."""
        identity = self.identity()
        if not NativeServer(self.ctx, identity).alive():
            log = self.log(build)
            raise EngineExited(f"{identity.label} exited", lambda: show_log_tail(self.ctx, log, self.LOG_TAIL))

    def stop(self) -> None:
        """native_stop of each of its servers (the one)."""
        for identity in self.identities():
            NativeServer(self.ctx, identity).stop()

    def status_lines(self) -> list[str]:
        """native_status of each of its servers (the one)."""
        return [NativeServer(self.ctx, identity).status_line() for identity in self.identities()]

    def identities(self) -> list[Identity]:
        return [self.identity()]
