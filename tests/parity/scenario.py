"""Scenarios: a state tree, the world's answers and the environment, read from scenarios/*.toml and kits.toml.

A scenario names kits (kits.toml: the files and facts a piece of the machine contributes, such as one build's weights,
one engine's install or one image) and adds or removes what it needs on top. Paths are written with placeholders that
each side resolves to its own folders:

  {BASE}   the state folder (SPARK_LLM_HOME)      {HOME}  the user's home folder (HOME)
  {WORK}   the folder the tool runs in             {REPO}  the folder holding auth-proxy.py and speedtest.py
  {SIDE}   the side's whole case folder

A variant (variants are defined in cases.py) changes the environment and may add facts. Nothing here touches the disk:
materialize.py writes trees and world.py compiles the answers.

A recorded scenario is a folder, scenarios/<name>/, that tests/parity/capture/writer.py wrote from what step A
(capture/record_spark.sh) read on a machine: its tree, the answers its queries got, its environment and tools
(`load_recorded`). Its world answers the machine's queries from the recording only (world.py), so a query the
recording does not hold is a harness error.
"""

import fnmatch
import functools
import json
import posixpath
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
    recorded: bool = False  # recorded from a machine: its queries are answered from `answers` only (world.py)
    missing_tools: list[str] = []  # tools the machine does not have: no stub of that name on PATH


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


RECORDED_FACTS = "scenario.json"
CREDENTIAL_STAND_IN = "recorded-credential-not-read"  # a credential the recording names as set (never its value)
_REGISTERED: dict[str, Scenario] = {}


def register(scenario: Scenario) -> None:
    """Make `scenario` loadable by its name (a test's own recorded scenario, written to a temporary folder)."""
    _REGISTERED[scenario.name] = scenario


@functools.cache
def _load(name: str) -> Scenario:
    folder = SCENARIOS / name
    if (folder / RECORDED_FACTS).is_file():
        return load_recorded(folder, name)
    return Scenario.model_validate(tomllib.loads((SCENARIOS / f"{name}.toml").read_text()))


def load(name: str) -> Scenario:
    return _REGISTERED[name] if name in _REGISTERED else _load(name)


load.cache_clear = _load.cache_clear  # type: ignore[attr-defined]


def names() -> list[str]:
    return sorted([path.stem for path in SCENARIOS.glob("*.toml")] + recorded_names())


def recorded_names() -> list[str]:
    return sorted(path.parent.name for path in SCENARIOS.glob(f"*/{RECORDED_FACTS}"))


@functools.cache
def program_paths() -> frozenset[str]:
    """The paths the tools run as programs (an engine's interpreter, a recipe's script, the Hugging Face CLI, nvcc):
    the kits' stub nodes. A recorded program there is a stub node too, so running it answers from the world."""
    return frozenset(entry.path for kit in kits().values() for entry in kit.tree if entry.type == "stub")


def _host(text: str) -> str:
    return text.replace("{HOSTIP}", HOSTIP)


LINK_TARGETS = "{HOME}/.spark-llm-link-targets"  # where a recorded link out of the state folder and the home leads


def _through_links(tree: list[Entry]) -> list[Entry]:
    """Step A lists a folder that is a link as the link, and what is under it through it (under the link's name). On
    disk the harness writes the link, and those entries where it leads: a target in the state folder or the home as
    it is (relative to the link's folder, or {BASE}/{HOME}...); any other target, under LINK_TARGETS (the target's
    own path below it), with the link made to lead there, the one place a tool may write through it, as on the
    machine. A link under a link moves with it first."""
    entries = {entry.path: entry for entry in tree}
    while True:
        links = sorted(
            (e for e in entries.values() if e.type == "symlink" and any(p.startswith(e.path + "/") for p in entries)),
            key=lambda e: len(e.path),
        )
        if not links:
            return list(entries.values())
        link = links[0]
        target = link.target or ""
        place = posixpath.normpath(target if target.startswith(("{BASE}", "{HOME}", "/")) else
                                   posixpath.join(posixpath.dirname(link.path), target))  # fmt: skip
        if not place.startswith(("{BASE}/", "{HOME}/")):
            outside = place if place.startswith("/") else "/" + link.path.replace("{", "").replace("}", "")
            place = LINK_TARGETS + outside
            entries[link.path] = link.model_copy(update={"target": place})
        moved = {path: entry for path, entry in entries.items() if path.startswith(link.path + "/")}
        for path, entry in moved.items():
            del entries[path]
            new = place + path[len(link.path) :]
            entries[new] = entry.model_copy(update={"path": new})
        entries.setdefault(place, Entry(path=place, type="dir"))


def load_recorded(folder: Path, name: str) -> Scenario:
    """A recorded scenario folder (capture/writer.py) as a Scenario: its tree, with the programs the tools run as stub
    nodes (a recorded link to a file there too) and each checkout's head and state where the git stub reads them
    (.git/HEAD, .git/PORCELAIN, from the recorded `git rev-parse HEAD` and `git status --porcelain`); every other
    recorded query as an exact answer; the environment (a credential by name only, as CREDENTIAL_STAND_IN); the
    tools it lacks; a fresh key file when it had one. {HOSTIP} becomes the worlds' own address (HOSTIP)."""
    facts = json.loads((folder / RECORDED_FACTS).read_text())
    tree: list[Entry] = []
    programs = program_paths()
    for line in (folder / "tree.jsonl").read_text().splitlines():
        data = json.loads(line)
        leads_to = data.pop("leads_to", None)
        if "content" in data:
            data["content"] = _host(data["content"])
        if data["path"] in programs and (data["type"] == "file" or leads_to == "file"):
            mode = data.get("mode", "755") if data["type"] == "file" else "755"
            data = {key: value for key, value in data.items() if key in ("path", "mtime", "content")}
            data |= {"type": "stub", "mode": mode}
        tree.append(Entry.model_validate(data))
    tree = _through_links(tree)
    answers: list[Answer] = []
    for line in (folder / "answers.jsonl").read_text().splitlines():
        data = json.loads(line)
        argv = data["argv"]
        response = Response(stdout=_host(data["stdout"]), stderr=_host(data["stderr"]), status=data["status"])
        match argv:
            case ["git", "-C", checkout, "rev-parse", "HEAD"]:
                if data["status"] == 0:
                    tree.append(Entry(path=f"{checkout}/.git/HEAD", content=data["stdout"]))
            case ["git", "-C", checkout, "status", "--porcelain"]:
                if data["status"] == 0:
                    tree.append(Entry(path=f"{checkout}/.git/PORCELAIN", content=data["stdout"]))
            case _:
                answers.append(Answer(argv=argv, responses=[response]))
    env = dict(facts["env"]) | {credential: CREDENTIAL_STAND_IN for credential in facts["env_set"]}
    return Scenario(
        name=name,
        description=facts["description"],
        tree=tree,
        answers=answers,
        api_key=facts["api_key"],
        docker="docker" in facts["tools"],
        env=env,
        recorded=True,
        missing_tools=list(facts["tools_missing"]),
    )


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
