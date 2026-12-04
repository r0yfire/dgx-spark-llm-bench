"""Scenarios: a state tree, the world's answers and the environment, read from scenarios/*.toml and kits.toml.

A scenario names kits (kits.toml: the files and facts a piece of the machine contributes, such as one build's weights,
one engine's install or one image) and adds or removes what it needs on top. Paths are written with placeholders that
each side resolves to its own folders:

  {BASE}   the state folder (SPARK_LLM_HOME)      {HOME}  the user's home folder (HOME)
  {WORK}   the folder the tool runs in             {REPO}  the folder holding auth-proxy.py and speedtest.py
  {SIDE}   the side's whole case folder

A variant (variants are defined in cases.py) changes the environment and may add facts. Nothing here touches the disk:
materialize.py writes trees and world.py compiles the answers.
"""

import fnmatch
import functools
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

HERE = Path(__file__).resolve().parent
SCENARIOS = HERE / "scenarios"
KITS = HERE / "kits.toml"

# Fixed times, so every side writes the same bytes: the trees' default modification time and the world's clock.
DEFAULT_MTIME = 1767225600  # 2026-01-01T00:00:00Z
NOW = "2026-12-04T10:00:00+0000"  # what `date` answers and the package's clock gives, in the oracle's formats
NOW_STAMP = "20261204-100000"
HOSTIP = "192.0.2.10"  # TEST-NET-1: the host's LAN address in every world (normalized to {HOSTIP})


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Entry(_Strict):
    """One path of a tree. `stub` is an executable that answers from the world (an engine's interpreter, a recipe's
    script; `content` is kept after its own lines, which never return: text a tool reads or patches); `size` without
    `content` makes a sparse file of that many bytes."""

    path: str
    type: Literal["file", "dir", "symlink", "stub"] = "file"
    content: str | None = None
    size: int | None = None
    mode: str | None = None  # octal text; default 644 for a file, 755 for a folder or a stub
    mtime: int = DEFAULT_MTIME
    target: str | None = None  # a symlink's target, as written


class Image(_Strict):
    id: str
    env: list[str] = []
    labels: dict[str, str] = {}


class Container(_Strict):
    name: str
    image: str
    status: str = "Up 2 hours"
    labels: dict[str, str] = {}
    running: bool = True


class Server(_Strict):
    """A native server the Bash tool started and that still runs: the harness starts a dummy process whose command line
    is `argv` (so it carries the server's marker) and writes `pid_file` as native_launch does."""

    token: str
    pid_file: str
    argv: list[str]


class Response(_Strict):
    stdout: str = ""
    stderr: str = ""
    status: int = 0
    effects: list[str] = []  # kit names materialized when this response is given
    create: list[Entry] = []  # entries materialized when this response is given
    remove: list[str] = []  # paths removed when this response is given


class Answer(_Strict):
    """A world answer for a command. `argv` matches exactly; `prefix` matches any argv that starts with it (the
    longest prefix wins, an exact argv over any prefix). `cwd` and `stdin`, when given, must match too. Responses are
    given in order, the last one repeating. `real`: run the real program (a deterministic local command), unrecorded."""

    argv: list[str] | None = None
    prefix: list[str] | None = None
    cwd: str | None = None
    stdin: str | None = None
    responses: list[Response] = []
    real: bool = False


class HttpAnswer(_Strict):
    """What the model server answers: `status` 0 is no answer at all (connection refused)."""

    method: str
    url: str
    auth: str = "{KEY}"  # "{KEY}", "none", or the token sent
    status: int = 200
    body: str = ""


class Kit(_Strict):
    name: str
    description: str = ""
    tree: list[Entry] = []
    images: dict[str, Image] = {}


class Scenario(_Strict):
    name: str
    description: str
    kits: list[str] = []  # names or fnmatch patterns of kits.toml
    without: list[str] = []  # kits left out again (names or patterns)
    tree: list[Entry] = []
    remove: list[str] = []  # paths taken out of the kits' trees (and everything under them)
    images: dict[str, Image] = {}
    containers: list[Container] = []
    servers: list[Server] = []
    answers: list[Answer] = []
    http: list[HttpAnswer] = []
    api_key: bool = False  # a key file {BASE}/.api_key (a fresh random key per side, never a fixed one)
    free_gb: int = 4000
    docker: bool = True  # docker installed and its daemon answering
    server_ready: bool = True  # the model server a start launches answers and refuses requests without the key
    pin_checks_pass: bool = True
    env: dict[str, str] = {}


class KitFile(_Strict):
    kit: list[Kit] = Field(default_factory=list)


# The exercises the Aider toolchain check selects (aider-polyglot.sh, toolchains), beside the fixed subset's.
TOOLCHAIN_EXERCISES = (
    "cpp/exercises/practice/clock",
    "go/exercises/practice/wordy",
    "java/exercises/practice/house",
    "javascript/exercises/practice/triangle",
    "python/exercises/practice/phone-number",
    "rust/exercises/practice/acronym",
)


def _aider_exercises() -> Kit:
    """The polyglot exercise folders: every line of the oracle's aider-subset-60.txt, and the toolchain check's."""
    subset = (HERE.parent / "oracle" / "aider-subset-60.txt").read_text().splitlines()
    names = [line.split("#")[0].strip() for line in subset]
    paths = sorted({name for name in names if name} | set(TOOLCHAIN_EXERCISES))
    root = "{BASE}/aider-bench/polyglot-benchmark"
    return Kit(
        name="aider-exercises",
        tree=[Entry(path=f"{root}/{path}/.docs/instructions.md", content="#\n") for path in paths],
    )


@functools.cache
def kits() -> dict[str, Kit]:
    loaded = KitFile.model_validate(tomllib.loads(KITS.read_text()))
    found: dict[str, Kit] = {}
    for kit in [*loaded.kit, _aider_exercises()]:
        if kit.name in found:
            raise ValueError(f"kits.toml: kit {kit.name} is defined twice")
        found[kit.name] = kit
    return found


def kit_names(patterns: list[str]) -> list[str]:
    """The kits the patterns name, in kits.toml order; a pattern that names none is an error."""
    names = list(kits())
    chosen: list[str] = []
    for pattern in patterns:
        hits = [name for name in names if fnmatch.fnmatchcase(name, pattern)]
        if not hits:
            raise ValueError(f"no kit matches {pattern!r}")
        chosen += [name for name in hits if name not in chosen]
    return [name for name in names if name in chosen]


@functools.cache
def load(name: str) -> Scenario:
    return Scenario.model_validate(tomllib.loads((SCENARIOS / f"{name}.toml").read_text()))


def names() -> list[str]:
    return sorted(path.stem for path in SCENARIOS.glob("*.toml"))


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def chosen_kits(scenario: Scenario) -> list[str]:
    """The kits the scenario takes: those its `kits` name, less those its `without` names."""
    left_out = kit_names(scenario.without) if scenario.without else []
    return [name for name in kit_names(scenario.kits) if name not in left_out]


def tree(scenario: Scenario) -> list[Entry]:
    """The scenario's whole tree: its kits' entries, then its own, less what it removes. A later entry for a path
    replaces an earlier one."""
    entries: dict[str, Entry] = {}
    for name in chosen_kits(scenario):
        for entry in kits()[name].tree:
            entries[entry.path] = entry
    for entry in scenario.tree:
        entries[entry.path] = entry
    return [entry for path, entry in entries.items() if not any(_under(path, gone) for gone in scenario.remove)]


def images(scenario: Scenario) -> dict[str, Image]:
    found: dict[str, Image] = {}
    for name in chosen_kits(scenario):
        found |= kits()[name].images
    return found | scenario.images
