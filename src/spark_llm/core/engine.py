"""The engine contract: what the shared flows (core.lifecycle) ask of every engine, and the pieces engines share.

Derived from the map of all nine engines' behavior in the Bash script (engine map, section 2: the contract with the
amendments G1-G14). The Lifecycle calls the hooks in the oracle's order: `context`, every engine's `check_settings`,
`missing`, `model_args` and the missing verdict before anything is stopped; `prepare` (real run) before `stop_all`;
`launch` (real run) or `preview` (dry run) after it; then `check_alive` each round of readiness, `after_ready` and
`run_config`. An engine holds no model id: what a model needs comes from its builds' options (engine map, section 4).

Each engine lives in `engines/<folder>/engine.py` and names its class `ENGINE` there (app.engine_class finds it by
folder). An engine the registry declares whose engine.py is not written yet is an UnwiredEngine.
"""

import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from spark_llm.core.context import Ctx
from spark_llm.core.downloads import Downloads
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from spark_llm.ports import collation_key, glob_match, has_magic
from spark_llm.schema import Build, EngineSpec

# What an engine image is to cleanup (`docker rmi`, spark-llm.sh 1847): pulled or built here is removed, a base image
# a build starts from (vllm-flash's VF_BASE) never is.
type ImageRole = Literal["pulled", "built", "base"]


@dataclass(frozen=True)
class Prepared:
    """What a start passes from its checks to the launch, built by the Lifecycle in every mode (engine map G1, G3).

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
    config records (`facts`: vLLM's config fix), so the contract holds no engine's own field (G1)."""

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
    """A download an install makes after the build's own (the DFlash2 drafter, spark-llm.sh 288-291): said as
    `Downloading the <label> (<repo>)`, then `hf download <repo> [--revision <revision>] --local-dir <local_dir>`."""

    label: str
    repo: str
    revision: str | None
    local_dir: Path


_IFS = re.compile(r"[ \t\n]+")
_SLASHES = re.compile(r"(/+)")
# What fnmatch cannot read as bash does in a pattern: a character class inside brackets, and a backslash (an escape in
# bash's pattern). A word holding one with a wildcard is refused rather than globbed differently.
_UNMATCHABLE = re.compile(r"\[:[A-Za-z]+:\]|\\")


def shell_words(ctx: Ctx, text: str) -> list[str]:
    """`text` as an unquoted `${VAR:-}` becomes arguments in the Bash script (`${LLAMA_EXTRA:-${TIEL_EXTRA:-}}`,
    `${VG_EXTRA:-}`): split on runs of spaces, tabs and newlines (the default IFS), and each word with a wildcard
    (`*`, `?`, `[`) replaced by the paths it names, as bash globs it (`_glob`), sorted as bash sorts them; a word that
    names nothing stays as it is. Quotes and braces in the text are plain characters, as in an expansion's words (no
    brace expansion after a parameter expansion). A word with a wildcard and a character class or a backslash is
    refused rather than globbed differently (listed: differences.toml, extra-word-class-or-backslash)."""
    words: list[str] = []
    for word in _IFS.split(text):
        if not word:
            continue
        if not has_magic(word):
            words.append(word)
            continue
        if _UNMATCHABLE.search(word):
            raise SparkLlmError(f"cannot expand the word '{word}' as bash would (a *_EXTRA value)")
        found = _glob(ctx, word)
        words += sorted(found, key=collation_key) if found else [word]
    return words


def _glob(ctx: Ctx, word: str) -> list[str]:
    """The paths bash's pathname expansion gives for `word`: each part between slashes with a wildcard matched against
    its folder's entries (a leading dot only by a leading dot; a bracket expression opened by `[^` read as `[!`), the
    others taken as written (`.` and `..` included). The slashes after a plain part are kept as written; those after a
    wildcard part become one (glob_filename joins each match to the rest with one `/`). A part followed by a slash
    names only folders (links to them included), and the whole path must exist. A folder that cannot be listed (no
    read permission, gone meanwhile) gives nothing, as in bash. A relative word is read in the run's folder
    (Settings.folder); in one that is gone, nothing matches."""
    files = ctx.files
    pieces = _SLASHES.split(word)  # parts at the even places, the slashes between them at the odd ones
    if pieces[0] == "":
        start = Path("/")
    else:
        folder = ctx.settings.folder()
        if folder is None:
            return []
        start = folder
    found: list[tuple[str, Path]] = [("", start)]
    for index in range(0, len(pieces), 2):
        part = pieces[index]
        slashes = pieces[index + 1] if index + 1 < len(pieces) else ""
        step: list[tuple[str, Path]] = []
        for shown, path in found:
            if part == "" or not has_magic(part):  # as written: the path is checked once it is whole
                candidates, after = [(part, path / part if part else path)], slashes
            else:
                candidates, after = _matches(ctx, path, _negation_as_fnmatch(part)), "/" if slashes else ""
            for name, entry in candidates:
                if slashes and not files.is_dir(entry):
                    continue  # a part followed by a slash names a folder
                step.append((shown + name + after, entry))
        found = step
    return [shown for shown, path in found if files.exists(path) or files.is_symlink(path)]


def _matches(ctx: Ctx, folder: Path, pattern: str) -> list[tuple[str, Path]]:
    """The entries of `folder` whose name matches the pattern part; none when it is not a folder or cannot be
    listed."""
    if not ctx.files.is_dir(folder):
        return []
    try:
        entries = ctx.files.iterdir(folder)
    except OSError:
        return []
    return [(entry.name, entry) for entry in entries if glob_match(entry.name, pattern)]


def _negation_as_fnmatch(part: str) -> str:
    """`part` with each bracket expression opened by `[^` (bash's other negation, which fnmatch reads as a `^`
    member) opened by `[!` instead. A `[^` inside a bracket expression (`[[^]`) is a member and stays; a `[` with no
    `]` after it is a plain character, as both read it."""
    out: list[str] = []
    index = 0
    while index < len(part):
        if part[index] != "[":
            out.append(part[index])
            index += 1
            continue
        first = index + 1 + (part[index + 1 : index + 2] in ("!", "^"))
        close = part.find("]", first + (part[first : first + 1] == "]"))  # a `]` first is a member
        if close == -1:
            out.append("[")
            index += 1
            continue
        body = part[index + 1 : close]
        out.append("[" + ("!" + body[1:] if body.startswith("^") else body) + "]")
        index = close + 1
    return "".join(out)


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
        an engine whose start function has no dry-run branch of its own (G4)."""
        self.launch(build, prepared)

    @abstractmethod
    def launch(self, build: Build, prepared: Prepared) -> Launch:
        """Start the server, after stop_all (the engine's start function, 1550-1561). The checks the oracle makes
        there (the engine's own port, the config fix, the recipe copy) are here, never in `prepare` (G14)."""

    @abstractmethod
    def check_alive(self, build: Build, launch: Launch) -> None:
        """wait_ready's liveness check (1428-1446): EngineExited when the server is gone, carrying the tail to show
        and the cleanup; it prints and stops nothing itself (G5)."""

    def after_ready(self, build: Build, prepared: Prepared) -> None:  # noqa: B027 - a hook most engines leave empty
        """A check once the server answers (1564): nothing by default."""

    @abstractmethod
    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        """The engine's own keys of `.active.json` (write_active 1572-1605), in the order the oracle computes them."""

    def stop(self) -> None:  # noqa: B027 - a hook the docker engines leave empty
        """Stop this engine's native processes (stop_all 1474-1478). A docker engine stops nothing of its own: the
        container sweep is shared (G11)."""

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


class UnwiredEngine(Engine):
    """An engine the registry declares whose engine.py is not written yet. Its settings are checked as every
    engine's are (check_options checks them whatever engine starts), it stops and shows nothing, and every other hook
    says what the oracle says of an engine its case statements do not list (spark-llm.sh 1354, 302, 1560, 1446). An
    install of it stops right after the preflight (whose checks and messages are the oracle's for every engine),
    before the lock, the Hugging Face CLI and any download (Lifecycle.install)."""

    def missing(self, build: Build) -> list[str]:
        return [f"engine '{self.name}' (not wired into this script)"]

    def install(self, build: Build) -> None:
        raise SparkLlmError(f"engine '{self.name}' is not wired into install_model")

    def launch(self, build: Build, prepared: Prepared) -> Launch:
        raise SparkLlmError(f"engine '{self.name}' is not wired into start_model")

    def check_alive(self, build: Build, launch: Launch) -> None:
        raise SparkLlmError(f"engine '{self.name}' is not wired into wait_ready")

    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        return {}
