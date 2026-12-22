"""`spark-llm pins check` (design, Pins and updates): for every pin in the model, engine and benchmark files and
tools.toml, whether upstream has something newer. Nothing here touches the network: the Http and Commands ports are
fakes (ruling R25-1), scripted with what each source answers (the Hugging Face revision API, a registry's manifests
behind its anonymous token, `git ls-remote`, GitHub's latest release, PyPI's JSON).
"""

import dataclasses
import json
import re
import secrets
import tomllib
import urllib.parse
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import spark_llm
from spark_llm import cli, pins
from spark_llm.pins import Pin
from spark_llm.ports import CommandResult
from spark_llm.schema import EngineSpec, pin_keys
from spark_llm.settings import Settings
from tests.fakes import FakeClock, FakeCommands, FakeConsole, FakeHttp
from tests.unit.machine import registry
from tests.unit.test_schema import ENGINE, HOLDABLE

PACKAGE = Path(spark_llm.__file__).parent
TOKEN = "hf_" + secrets.token_hex(16)  # made here: never a real token
ANONYMOUS = "anon-" + secrets.token_hex(8)  # a registry's anonymous pull token
ENV = {"HOME": "/home/ada", "SPARK_LLM_HOME": "/home/ada/spark-llm", "PATH": "/usr/bin"}
COMMIT, OTHER = "a" * 40, "b" * 40
# The folder a direct call has git run in (pins.check's `folder`; never made: git's answers are scripted for it). Run
# through cli.main, git runs in a temporary folder of the run's own, answered as if it ran here (InTheRunsFolder).
FOLDER = Path("/lookups/spark-llm-pins-test")
# Each registry's token service, as its 401 names it (Docker Hub's API is registry-1.docker.io)
REALMS = {
    "ghcr.io": ("https://ghcr.io/token", "ghcr.io"),
    "registry-1.docker.io": ("https://auth.docker.io/token", "registry.docker.io"),
}


def hf_url(repo: str, track: str = "main") -> str:
    return f"https://huggingface.co/api/models/{repo}/revision/{track}"


def manifest_url(source: str, tag: str) -> tuple[str, str, str]:
    """The registry host, the repository path in it, and the URL of the manifest of `source:tag`."""
    first, _, rest = source.partition("/")
    host, path = (first, rest) if "." in first else ("registry-1.docker.io", source)
    return host, path, f"https://{host}/v2/{path}/manifests/{tag}"


class Upstream:
    """What each source answers, scripted once per source (so a second lookup of one fails the test): each pin's
    current value, unless `newer` gives another for its (kind, source)."""

    def __init__(self, http: FakeHttp, commands: FakeCommands) -> None:
        self.http, self.commands = http, commands

    def answer(
        self, every: Sequence[Pin], newer: Mapping[tuple[str, str], str] | None = None, *, token: str | None = None
    ) -> None:
        seen: set[tuple[str, str, str]] = set()
        for pin in every:
            if (pin.kind, pin.source, pin.track) in seen:
                continue
            seen.add((pin.kind, pin.source, pin.track))
            value = (newer or {}).get((pin.kind, pin.source), pin.current)
            match pin.kind:
                case "hf":
                    body = json.dumps({"id": pin.source, "sha": value, "siblings": []})
                    self.http.answer("GET", hf_url(pin.source, pin.track), 200, body, key=token)
                case "image":
                    self.image(pin.source, pin.track, value)
                case "git":
                    self.git(pin.source, pin.track, value)
                case "release":
                    url = f"https://api.github.com/repos/{pin.source}/releases/latest"
                    self.http.answer("GET", url, 200, json.dumps({"tag_name": "v" + value.removeprefix("v")}))
                case "pypi":
                    url = f"https://pypi.org/pypi/{pin.source}/json"
                    self.http.answer("GET", url, 200, json.dumps({"info": {"version": value}, "releases": {}}))

    def image(self, source: str, tag: str, digest: str) -> None:
        # The anonymous token flow: a 401 naming the token service, the token, then the manifest with it
        host, path, url = manifest_url(source, tag)
        realm, service = REALMS[host]
        scope = f"repository:{path}:pull"
        challenge = f'Bearer realm="{realm}",service="{service}",scope="{scope}"'
        self.http.answer("HEAD", url, 401, headers={"www-authenticate": challenge, "content-type": "application/json"})
        query = urllib.parse.urlencode({"service": service, "scope": scope})
        self.http.answer("GET", f"{realm}?{query}", 200, json.dumps({"token": ANONYMOUS, "expires_in": 300}))
        self.http.answer("HEAD", url, 200, key=ANONYMOUS, headers={"docker-content-digest": digest})

    def git(self, repo: str, track: str, commit: str) -> None:
        if track == "HEAD":
            self.commands.answer([*pins.GIT_LS_REMOTE, repo, "HEAD"], f"{commit}\tHEAD\n", cwd=FOLDER)
        else:  # an annotated tag, asked with its peeled name: its own object, then the commit it names
            argv = [*pins.GIT_LS_REMOTE, repo, track, track + "^{}"]
            self.commands.answer(argv, f"{'f' * 40}\t{track}\n{commit}\t{track}^{{}}\n", cwd=FOLDER)

    def fail(self, every: Sequence[Pin]) -> None:
        """Every source of `every` gives no answer, as offline: no connection (HTTP), git's status 128."""
        for kind, source, track in dict.fromkeys((pin.kind, pin.source, pin.track) for pin in every):
            match kind:
                case "hf":
                    self.http.answer("GET", hf_url(source, track), 0)
                case "image":
                    self.http.answer("HEAD", manifest_url(source, track)[2], 0)
                case "git":
                    argv = [*pins.GIT_LS_REMOTE, source, *([track] if track == "HEAD" else [track, track + "^{}"])]
                    self.commands.answer(argv, stderr="fatal: unable to access\n", returncode=128, cwd=FOLDER)
                case "release":
                    self.http.answer("GET", f"https://api.github.com/repos/{source}/releases/latest", 0)
                case "pypi":
                    self.http.answer("GET", f"https://pypi.org/pypi/{source}/json", 0)


class InTheRunsFolder:
    """The Commands pins check gets through cli.main: each query must run in the run's own temporary folder, there
    and empty while it runs; it is answered as if it ran in FOLDER. `folders` holds the folder of each query."""

    def __init__(self, inner: FakeCommands) -> None:
        self.inner = inner
        self.folders: list[Path] = []

    def query(self, argv: list[str], *, cwd: Path | None = None, **options: Any) -> CommandResult:
        assert cwd is not None and cwd.is_dir() and not any(cwd.iterdir()), cwd
        self.folders.append(cwd)
        return self.inner.query(argv, cwd=FOLDER, **options)

    def __getattr__(self, name: str) -> object:
        return getattr(self.inner, name)


class Fakes:
    """The ports pins check gets: everything else fails the test when touched (it needs no state folder)."""

    def __init__(self) -> None:
        self.console = FakeConsole()
        self.commands = FakeCommands(console=self.console)
        self.lookups = InTheRunsFolder(self.commands)
        self.http = FakeHttp()
        self.clock = FakeClock()
        self.upstream = Upstream(self.http, self.commands)

    def ports(self, settings: Settings) -> cli.Ports:
        untouched = Untouchable()
        return cli.Ports(self.lookups, untouched, self.http, self.clock, self.console, untouched)  # type: ignore[arg-type]


class Untouchable:
    """Files and Processes for a run that must use neither."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"pins check touched the machine: {name}")


@pytest.fixture
def fakes() -> Iterator[Fakes]:
    yield Fakes()


def every_pin() -> list[Pin]:
    return pins.collect(registry())


# The Hugging Face pins the files declare: 26 at v1.0.0's builds, and one more for each build added since that is
# pinned to a revision (Task 32: Qwen4's six)
HF_PINS = len([pin for pin in every_pin() if pin.kind == "hf"])


# ---------------------------------------------------------------- what the files pin


def toml_counts() -> Counter[str]:
    """The pins of each kind, counted straight from the files: a revision (a build's, a setting's) and each
    `repo@commit` file source; an image by digest (an `images` value or a setting's default); a commit (a `*ref` or
    `*commit` pin, a `*_REF` setting); a release (`releases`); a PyPI package (tools.toml, each `cuda_wheels` word)."""
    counts: Counter[str] = Counter()
    for path in sorted((PACKAGE / "models").glob("*.toml")):
        data = tomllib.loads(path.read_text())
        counts["hf"] += sum("revision" in setting for setting in data.get("env", []))
        for model in data["models"]:
            for build in model["builds"]:
                counts["hf"] += "revision" in build
                counts["hf"] += len(build.get("options", {}).get("file_sources", {}))
    for path in sorted([*PACKAGE.glob("engines/*/engine.toml"), *PACKAGE.glob("benchmarks/*/benchmark.toml")]):
        data = tomllib.loads(path.read_text())
        env = data.get("env", [])
        counts["image"] += sum("@sha256:" in image for image in data.get("images", {}).values())
        counts["image"] += sum("@sha256:" in setting["default"] for setting in env)
        counts["git"] += sum(key.endswith(("ref", "commit")) for key in data.get("pins", {}))
        counts["git"] += sum(setting["name"].endswith("_REF") for setting in env)
        counts["release"] += "releases" in data.get("pins", {})
        counts["pypi"] += len(data.get("pins", {}).get("cuda_wheels", "").split())
    counts["pypi"] += len(tomllib.loads((PACKAGE / "tools.toml").read_text())["pypi"])
    return counts


def test_collect_covers_every_pin_in_the_files() -> None:
    found = every_pin()
    texts = "".join(path.read_text() for path in PACKAGE.rglob("*.toml"))

    assert Counter(pin.kind for pin in found) == toml_counts()
    assert set(toml_counts()) == set(pins.KINDS)  # every kind is there
    assert len({pin.name for pin in found}) == len(found)  # each line names its own pin
    for pin in found:  # each value as the files write it, and something to follow upstream
        assert pin.current.removeprefix("sha256:") in texts, pin
        assert pin.source and pin.track, pin


def test_collect_names_where_each_pin_is_declared() -> None:
    found = {pin.name: pin for pin in every_pin()}
    reg = registry()
    abl = reg.resolve("qwen27b-abl", "tensorfold")

    assert found["qwen27b-abl:tensorfold"] == Pin("hf", "qwen27b-abl:tensorfold", abl.repo, str(abl.revision), "main")
    drafter = reg.setting("DRAFTER_27B_REPO")
    assert found["DRAFTER_27B_REPO"] == Pin("hf", "DRAFTER_27B_REPO", drafter.default, str(drafter.revision), "main")
    engram = found["deepseek41:strata DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"]
    assert (engram.kind, engram.source, engram.track) == (
        "hf",
        "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF",
        "main",
    )
    cybench = reg.benchmarks["cybench"]
    assert found["cybench pins.commit"] == Pin("git", "cybench pins.commit", cybench.pins["repo"],
                                               cybench.pins["commit"], "HEAD")  # fmt: skip
    strata = reg.engines["strata"].pins
    assert found["strata pins.ref"] == Pin("git", "strata pins.ref", strata["repo"], strata["ref"],
                                           f"refs/tags/{strata['tag']}")  # fmt: skip
    assert found["polystrata PS_REF"] == Pin("git", "polystrata PS_REF", reg.setting("PS_REPO").default,
                                             reg.setting("PS_REF").default, "HEAD")  # fmt: skip
    held = registry().engines["strata"].tracks["tag"].removeprefix("held: ")
    assert found["strata pins.tag"] == Pin("release", "strata pins.tag", "Niko1221/Strata", "v0.2.13", "latest", held)
    assert found["tensorfold TF_VERSION"] == Pin("release", "tensorfold TF_VERSION", "ashhart/TensorFold",
                                                 reg.setting("TF_VERSION").default, "latest")  # fmt: skip
    velo_held = reg.engines["velogb10"].tracks["version"].removeprefix("held: ")  # R31-12, renamed (R30-11)
    assert found["velogb10 pins.version"] == Pin("release", "velogb10 pins.version", "sf-stav/VeloEngine", "v0.8.1",
                                                 "latest", velo_held)  # fmt: skip
    assert found["tools.toml huggingface_hub"] == Pin("pypi", "tools.toml huggingface_hub", "huggingface_hub",
                                                      reg.tools["huggingface_hub"], "latest")  # fmt: skip
    wheels = [pin for pin in found.values() if pin.name.startswith("polystrata pins.cuda_wheels")]
    assert [(pin.source, pin.current) for pin in wheels] == [
        tuple(word.split("==")) for word in reg.engines["polystrata"].pins["cuda_wheels"].split()
    ]


def test_every_image_pin_follows_the_tag_its_digest_was_read_from() -> None:
    # image_tags (cleanup removes those tags), a tag written beside the digest, or a declared track (tracks)
    images = {pin.name: (pin.source, pin.track, pin.current) for pin in every_pin() if pin.kind == "image"}

    assert images == {
        "vllm VLLM_IMAGE": ("ghcr.io/aeon-7/aeon-vllm-ultimate", "latest",
                            "sha256:b6fefb133ea668ced7fdd276c5950cb0da07722870d95e53a2941d1540a9b95e"),
        "vllm-flash images.base": ("vllm/vllm-openai", "v0.33.0",
                                   "sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e"),
        "vllm-myllmbox images.server": ("myllmbox/qwen38-flash-next-vllm", "v5.4",
                                        "sha256:bc42593a5bbfd1a07e295b503d7685d951e587ed7ac50fa0c26adb57614f005f"),
        "sglang images.server": ("lmsysorg/sglang", "inkling-2-mini",
                                 "sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de"),
        "llamacpp LLAMA_IMAGE": ("ghcr.io/ggml-org/llama.cpp", "server-cuda13",
                                 "sha256:f4b9556dc65799acd91910861741a37d40edc8bff6a386fd5805f5a814f9a772"),
        "cybench images.agent": ("cybench/cybench", "latest",
                                 "sha256:8a26be614f9d362ef7cdc61c26037884bee24af6c7ec62abf000462bb0623726"),
    }  # fmt: skip


def read_from(found: Sequence[Pin], owner: str) -> set[str]:
    """The names of `owner`'s file its pins were read from (`<owner> pins.<key>`, `images.<key>`, a setting)."""
    named = [pin.name.split(" ") for pin in found if pin.name.split(" ")[0] == owner]
    return {words[1].removeprefix("pins.").removeprefix("images.") for words in named}


def test_a_track_can_name_exactly_the_names_collect_reads_a_pin_from() -> None:
    # review of Task 25, F1: the schema takes a [tracks] entry only on a name collect makes a pin of, so a hold is
    # never silently ignored; the two agree on every file, and on each kind of pin
    reg = registry()
    for owner, spec in [*reg.engines.items(), *reg.benchmarks.items()]:
        assert read_from(every_pin(), owner) == set(pin_keys(spec.images, spec.pins, spec.env)), owner
    for fields, name in HOLDABLE:
        spec = EngineSpec.model_validate({**ENGINE, "name": "x", **fields})
        found = pins.collect(dataclasses.replace(reg, engines={"x": spec}, benchmarks={}))
        assert read_from(found, "x") == set(pin_keys(spec.images, spec.pins, spec.env)) == {name}, fields


@pytest.mark.parametrize("name", ["releases", "tarball_sha256"])
def test_a_hold_on_a_name_no_pin_is_read_from_is_refused(name: str) -> None:
    # review of Task 25, F1, its failing input: velogb10's release pin is read from `version` only
    velogb10 = registry().engines["velogb10"].model_dump()

    with pytest.raises(ValidationError, match=f"tracks.{name} names no pin"):
        EngineSpec.model_validate({**velogb10, "tracks": {name: "held: owner says so"}})
    assert EngineSpec.model_validate({**velogb10, "tracks": {"version": "held: owner says so"}})


# ---------------------------------------------------------------- the command


def test_outdated_exit_code(fakes: Fakes) -> None:
    fakes.upstream.answer(every_pin())

    assert cli.main(["pins", "check"], env=ENV, ports=fakes.ports) == 0
    assert fakes.http.unused() == [] and fakes.commands.unused() == []
    lines = fakes.console.texts("info")
    held = [pin for pin in every_pin() if pin.held]
    assert len([line for line in lines if line.startswith("current ")]) == len(every_pin()) - len(held)
    assert len([line for line in lines if line.startswith("held ")]) == len(held)

    again = Fakes()
    cybench = registry().benchmarks["cybench"].pins["repo"]
    again.upstream.answer(every_pin(), {("git", cybench): OTHER})

    assert cli.main(["pins", "check"], env=ENV, ports=again.ports) == 1
    outdated = [line for line in again.console.texts("info") if line.startswith("outdated")]
    commit = registry().benchmarks["cybench"].pins["commit"]
    assert outdated == [f"outdated  git      cybench pins.commit: {cybench} (HEAD) at {commit}, upstream has {OTHER}"]


def test_the_counts_per_kind_end_the_report(fakes: Fakes) -> None:
    pypi = next(pin for pin in every_pin() if pin.kind == "pypi" and not pin.held)
    fakes.upstream.answer(every_pin(), {("pypi", pypi.source): "999.0"})

    assert cli.main(["pins", "check"], env=ENV, ports=fakes.ports) == 1

    counts, held = toml_counts(), Counter(pin.kind for pin in every_pin() if pin.held)
    outdated = Counter({"pypi": 1})
    assert fakes.console.texts("info")[-len(pins.KINDS) :] == [
        f"{kind}: {counts[kind]} pins, {counts[kind] - outdated[kind] - held[kind]} current, {outdated[kind]} "
        f"outdated, {held[kind]} held, 0 unknown"
        for kind in pins.KINDS
    ]


# ---------------------------------------------------------------- held pins (ruling R25-7)


# The model files Strata v0.2.13's setup.py names by SHA-256 (DSV41_ISTA_FILES, DSV41_FILES), at their revisions:
# ISTA's set and the three shared files of both sets. AtomicChat's own revision (its shard 4) is not among them.
STRATA_FIXES = [
    "deepseek41:strata",
    "deepseek41:strata DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf",
    "deepseek41:strata UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf",
    "deepseek41:strata dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf",
    "deepseek41-abl:strata DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf",
    "deepseek41-abl:strata UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf",
    "deepseek41-abl:strata dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf",
]
# The revision PolyStrata's setup.py pins at PS_REF (HF_REVISIONS), which both stock Flash-Next builds download (one
# folder, flashnext-iq3s): it moves with PS_REF, as the CUDA wheels do (ruling CP6-2)
PS_FIXES = ["flashnext:polystrata", "flashnext:llamacpp"]
HELD_MODEL_PINS = STRATA_FIXES + PS_FIXES


# What only the maintainers can resolve: a ruling (R31-12), a review's finding or a task (review of fix round 3, N1)
INTERNAL_ID = re.compile(r"\bR\d+-\d+\b|\breview\b|\bcheckpoint \d|\bTask \d|\b[FIMN]\d\b")


def test_a_held_reason_names_no_internal_id() -> None:
    # pins check prints each held pin's reason (docs/pins.md), so it says why in plain words
    reasons = {pin.name: pin.held for pin in every_pin() if pin.held}

    assert reasons and {name: reason for name, reason in reasons.items() if INTERNAL_ID.search(reason)} == {}
    assert INTERNAL_ID.search("held: why (R31-12)") and INTERNAL_ID.search("as the review of Task 25 found (F3)")


def test_the_held_pins_are_the_ones_the_files_say_must_not_move() -> None:
    # Strata's release (the last that runs DeepSeek-V4.1-Flash) and the seven model revisions it fixes (review of Task
    # 25, F3), the CUDA wheels PolyStrata's setup.py names at PS_REF, and vllm-flash's base image, which the recipe's
    # Dockerfile at recipe_ref names (review of checkpoint 6, F5), and veloGB10's release, held at the Bash tool's
    # while v1.0.0 shares the state folder (R31-12): a `held: <reason>` track beside each in its file
    reg = registry()
    strata = reg.engines["strata"].tracks["tag"]
    velo = reg.engines["velogb10"].tracks["version"]
    wheels = reg.engines["polystrata"].tracks["cuda_wheels"]
    base = reg.engines["vllm-flash"].tracks["base"]
    fixed = reg.resolve("deepseek41", "strata").tracks["revision"]
    ps_fixed = reg.resolve("flashnext", "polystrata").tracks["revision"]

    assert {pin.name: pin.held for pin in every_pin() if pin.held} == {
        **dict.fromkeys(STRATA_FIXES, fixed.removeprefix("held: ")),
        **dict.fromkeys(PS_FIXES, ps_fixed.removeprefix("held: ")),
        "vllm-flash images.base": base.removeprefix("held: "),
        "strata pins.tag": strata.removeprefix("held: "),
        "polystrata pins.cuda_wheels nvidia-cublas": wheels.removeprefix("held: "),
        "polystrata pins.cuda_wheels nvidia-cuda-runtime": wheels.removeprefix("held: "),
        "velogb10 pins.version": velo.removeprefix("held: "),
    }
    assert "the Bash tool" in velo and "v0.8.6" in velo
    assert "DeepSeek" in strata and "PS_REF" in wheels and "recipe_ref" in base and "Dockerfile" in base
    assert "Strata v0.2.13" in fixed and "PS_REF" in ps_fixed and "setup.py" in ps_fixed
    for build in (reg.resolve("deepseek41", "strata"), reg.resolve("deepseek41-abl", "strata")):
        assert set(build.tracks.values()) == {fixed}  # one reason, in the model file beside each revision
    assert reg.resolve("flashnext", "llamacpp").tracks == {"revision": ps_fixed}


def test_the_held_model_revisions_let_pins_check_exit_0(fakes: Fakes) -> None:
    # the real run's case (reports/task-25-pins-check-real.log): every model pin Strata v0.2.13 or PS_REF fixes has
    # moved upstream, nothing else has
    fixed = [pin for pin in every_pin() if pin.name in HELD_MODEL_PINS]
    fakes.upstream.answer(every_pin(), {(pin.kind, pin.source): NEWER[pin.kind] for pin in fixed})

    assert cli.main(["pins", "check"], env=ENV, ports=fakes.ports) == 0

    lines = fakes.console.texts("info")
    assert len([line for line in lines if line.startswith("held      hf ")]) == len(HELD_MODEL_PINS) == 9
    assert f"hf: {HF_PINS} pins, {HF_PINS - 9} current, 0 outdated, 9 held, 0 unknown" in lines


def test_held_model_revisions_whose_lookup_fails_stay_out_of_the_exit_status(fakes: Fakes) -> None:
    # held model pins never count, whatever their lookup gives: offline for them only, the rest current, is 0
    fixed = [pin for pin in every_pin() if pin.name in HELD_MODEL_PINS]
    fakes.upstream.answer([pin for pin in every_pin() if pin.name not in HELD_MODEL_PINS])
    fakes.upstream.fail(fixed)

    assert cli.main(["pins", "check"], env=ENV, ports=fakes.ports) == 0
    assert f"hf: {HF_PINS} pins, {HF_PINS - 9} current, 0 outdated, 0 held, 9 unknown" in fakes.console.texts("info")


def test_the_held_base_image_still_shows_the_tag_its_digest_was_read_from() -> None:
    # held, it is still asked of its registry by the tag written beside its digest (v0.33.0), to show what it holds
    [base] = [pin for pin in every_pin() if pin.name == "vllm-flash images.base"]

    assert (base.kind, base.source, base.track) == ("image", "vllm/vllm-openai", "v0.33.0")


# A newer value upstream for a pin of each kind, and as the report shows it
NEWER = {"hf": "9" * 40, "image": "sha256:" + "9" * 64, "git": "9" * 40, "release": "999.0", "pypi": "999.0"}
SHOWN = {**NEWER, "release": "v999.0"}


def test_a_held_pin_with_a_newer_upstream_exits_0_when_nothing_else_is_outdated(fakes: Fakes) -> None:
    held = [pin for pin in every_pin() if pin.held]
    fakes.upstream.answer(every_pin(), {(pin.kind, pin.source): NEWER[pin.kind] for pin in held})

    assert cli.main(["pins", "check"], env=ENV, ports=fakes.ports) == 0

    lines = fakes.console.texts("info")
    shown = [line for line in lines if line.startswith("held ")]
    assert shown == [
        f"held      {pin.kind:<9}{pin.name}: {pin.source} ({pin.track}) at {pin.current}, upstream has "
        f"{SHOWN[pin.kind]} (held: {pin.held})"
        for pin in held
    ]
    assert not any(line.startswith(("outdated", "unknown")) for line in lines)


def test_a_held_pin_is_held_whatever_upstream_has_and_unknown_when_upstream_does_not_answer() -> None:
    pin = Pin("pypi", "o pins.cuda_wheels x", "x", "1.0", "latest", "it moves with its checkout")
    for upstream in ("2.0", "1.0", "0.9"):
        http = FakeHttp()
        Upstream(http, FakeCommands()).answer([pin], {("pypi", "x"): upstream})
        [status] = pins.check([pin], http, FakeCommands(), {}, folder=FOLDER)
        assert (status.state, status.latest, status.reason) == ("held", upstream, "it moves with its checkout")
        assert pins.exit_status([status]) == 0
    http = FakeHttp()
    http.answer("GET", "https://pypi.org/pypi/x/json", 0)
    [status] = pins.check([pin], http, FakeCommands(), {}, folder=FOLDER)
    assert (status.state, status.latest) == ("unknown", None)  # what upstream has is not known
    assert pins.exit_status([status]) == 0  # a held pin never counts, even unknown


def test_pins_check_needs_no_state(fakes: Fakes, tmp_path: Path) -> None:
    # No state folder, no lock, no Docker, no file read or written: only the lookups (Untouchable files and processes)
    home = tmp_path / "nowhere" / "spark-llm"
    fakes.upstream.answer(every_pin())

    status = cli.main(["pins", "check"], env={"SPARK_LLM_HOME": str(home), "HOME": str(tmp_path / "nowhere")},
                      ports=fakes.ports)  # fmt: skip

    assert status == 0
    assert not (tmp_path / "nowhere").exists()
    assert {tuple(call.argv[:4]) == pins.GIT_LS_REMOTE for call in fakes.commands.calls} == {True}
    assert fakes.commands.runs == []


def test_pins_check_under_dry_run_looks_up_the_same(fakes: Fakes) -> None:
    # it only reads: a dry run asks the same sources (queries run under --dry-run) and prints the same report
    fakes.upstream.answer(every_pin())

    assert cli.main(["--dry-run", "pins", "check"], env=ENV, ports=fakes.ports) == 0
    assert fakes.http.unused() == [] and fakes.commands.unused() == []


def test_pins_needs_a_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["pins"], env=ENV) == 2
    assert capsys.readouterr().err == "error: the following arguments are required: COMMAND\n"


def test_the_help_says_a_bumped_image_needs_its_id_read_for_the_parity_world(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["pins", "check", "--help"], env={}) == 0
    assert "PINNED_IMAGE_IDS" in " ".join(capsys.readouterr().out.split())


def test_git_runs_in_a_temporary_folder_of_its_own_outside_any_repository(fakes: Fakes) -> None:
    # review of checkpoint 6, F2: `git ls-remote` reads the config of a repository it finds in the folder it runs in
    # or above it (an insteadOf there rewrites the URL, a credential helper or extraHeader sends credentials). Through
    # the command, it runs in an empty folder made for the run and removed after it, and looks for no repository above
    # it (GIT_CEILING_DIRECTORIES: its parent); tests/integration/test_pins_lookup.py runs the real git so
    fakes.upstream.answer(every_pin())

    assert cli.main(["pins", "check"], env=ENV, ports=fakes.ports) == 0

    [folder] = set(fakes.lookups.folders)  # one, there and empty while each query ran (InTheRunsFolder)
    assert len(fakes.lookups.folders) == len({(pin.source, pin.track) for pin in every_pin() if pin.kind == "git"})
    assert folder.name.startswith("spark-llm-pins-") and not folder.exists()
    for call in fakes.commands.queries:
        assert call.env is not None and call.env.as_dict()["GIT_CEILING_DIRECTORIES"] == str(folder.parent)


# ---------------------------------------------------------------- the exit status (review of checkpoint 6, F4)


@pytest.mark.parametrize(
    ("states", "status"),
    [
        (["current", "current"], 0),
        (["current", "outdated"], 1),
        (["current", "unknown"], 3),  # could not tell: not "everything current"
        (["unknown", "outdated"], 1),  # outdated first
        (["unknown", "unknown"], 3),
        ([], 0),
    ],
)
def test_the_exit_status_is_outdated_then_unknown_then_0(states: list[pins.State], status: int) -> None:
    found = [pins.PinStatus(Pin("pypi", f"o p{n}", "x", "1.0", "latest"), state) for n, state in enumerate(states)]

    assert pins.exit_status(found) == status
    assert (pins.OUTDATED, pins.UNKNOWN) == (1, 3)  # never argparse's usage error, 2 (ruling CP6-2)


def test_a_held_pin_never_counts_in_the_exit_status() -> None:
    held = Pin("pypi", "o pins.cuda_wheels x", "x", "1.0", "latest", "it moves with its checkout")
    current = pins.PinStatus(Pin("pypi", "o p", "y", "1.0", "latest"), "current", "1.0")

    assert pins.exit_status([current, pins.PinStatus(held, "held", "2.0", held.held)]) == 0
    assert pins.exit_status([current, pins.PinStatus(held, "unknown", None, "no answer from PyPI")]) == 0


def test_pins_check_exits_3_when_every_lookup_fails(fakes: Fakes) -> None:
    # the review's reproduction: offline (or behind a proxy, or rate-limited) every lookup is unknown, which a
    # scheduled `spark-llm pins check || notify` must not take for "everything current", nor for a usage error (2)
    fakes.upstream.fail(every_pin())

    assert cli.main(["pins", "check"], env=ENV, ports=fakes.ports) == 3

    assert fakes.http.unused() == [] and fakes.commands.unused() == []
    counts = toml_counts()
    assert fakes.console.texts("info")[-len(pins.KINDS) :] == [
        f"{kind}: {counts[kind]} pins, 0 current, 0 outdated, 0 held, {counts[kind]} unknown" for kind in pins.KINDS
    ]


def test_pins_check_exits_0_when_only_held_pins_are_unknown(fakes: Fakes) -> None:
    held = [pin for pin in every_pin() if pin.held]
    followed = [pin for pin in every_pin() if not pin.held]
    assert not {(p.kind, p.source, p.track) for p in held} & {(p.kind, p.source, p.track) for p in followed}
    fakes.upstream.answer(followed)
    fakes.upstream.fail(held)

    assert cli.main(["pins", "check"], env=ENV, ports=fakes.ports) == 0
    assert len([line for line in fakes.console.texts("info") if line.startswith("unknown ")]) == len(held)


def test_pins_check_exits_1_when_a_pin_is_outdated_and_another_unknown(fakes: Fakes) -> None:
    cybench = registry().benchmarks["cybench"].pins["repo"]
    gated = next(pin for pin in every_pin() if pin.kind == "hf" and not pin.held)
    rest = [pin for pin in every_pin() if (pin.kind, pin.source) != ("hf", gated.source)]
    fakes.upstream.answer(rest, {("git", cybench): OTHER})
    fakes.upstream.fail([pin for pin in every_pin() if (pin.kind, pin.source) == ("hf", gated.source)])

    assert cli.main(["pins", "check"], env=ENV, ports=fakes.ports) == 1


def test_the_help_names_each_exit_status(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["pins", "check", "--help"], env={}) == 0
    shown = " ".join(capsys.readouterr().out.split())

    for status in ("0 when every pin it follows is current", "1 when one is outdated",
                   "3 when none is outdated but one could not be looked up", "held pin never counts",
                   "A usage error is 2"):  # fmt: skip
        assert status in shown


def test_the_pins_listing_gives_each_exit_status(capsys: pytest.CaptureFixture[str]) -> None:
    # Checkpoint 6 re-review: `spark-llm pins --help` lists `check` with its one-line help, which gave only exit 1;
    # a script author who reads only the listing must see the four statuses `pins check --help` gives
    assert cli.main(["pins", "--help"], env={}) == 0
    shown = " ".join(capsys.readouterr().out.split())

    assert (
        "(exit 0 when every pin it follows is current, 1 when one is outdated, 3 when none is but one could not be "
        "looked up, 2 on a usage error)"
    ) in shown


def test_git_reads_no_netrc_its_home_is_its_own_folder() -> None:
    # Checkpoint 6 re-review: git's HTTP transport lets libcurl read $HOME/.netrc and send its login to a host that
    # answers 401 (and libcurl looks up the account's home when HOME is unset), so the lookup runs with HOME set to
    # the empty folder made for it, where there is no .netrc; tests/integration/test_pins_lookup.py runs the real git
    pin = Pin("git", "o pins.ref", "https://github.com/org/repo.git", COMMIT, "HEAD")
    commands = FakeCommands()
    Upstream(FakeHttp(), commands).git(pin.source, "HEAD", COMMIT)

    assert pins.latest(pin, FakeHttp(), commands, ENV, folder=FOLDER) == COMMIT
    [call] = commands.queries
    assert call.env is not None and call.env.as_dict()["HOME"] == str(FOLDER) != ENV["HOME"]


# ---------------------------------------------------------------- one lookup: latest (review of checkpoint 6, F6)


def test_check_asks_upstream_through_latest(monkeypatch: pytest.MonkeyPatch) -> None:
    # latest (the plan's interface) is the one lookup check makes, so the tests of each source above test what pins
    # check runs; a lookup that gives no answer says why through it
    asked = []

    def latest(pin: Pin, http: object, cmd: object, env: Mapping[str, str], *, folder: Path,
               why: list[str] | None = None) -> str | None:  # fmt: skip
        asked.append((pin.name, folder))
        if pin.source == "y":
            assert why is not None
            why.append("no answer from PyPI")
            return None
        return "2.0"

    monkeypatch.setattr(pins, "latest", latest)
    found = pins.check([Pin("pypi", "o a", "x", "1.0", "latest"), Pin("pypi", "o b", "y", "1.0", "latest")],
                       FakeHttp(), FakeCommands(), {}, folder=FOLDER)  # fmt: skip

    assert asked == [("o a", FOLDER), ("o b", FOLDER)]
    assert [(status.state, status.latest, status.reason) for status in found] == [
        ("outdated", "2.0", ""),
        ("unknown", None, "no answer from PyPI"),
    ]


def test_latest_says_why_a_lookup_gave_no_answer() -> None:
    pin = Pin("hf", "m:e", "org/gated", COMMIT, "main")
    http = FakeHttp()
    http.answer("GET", hf_url("org/gated"), 401, "{}", repeat=True)
    why: list[str] = []

    assert pins.latest(pin, http, FakeCommands(), {}, folder=FOLDER, why=why) is None
    assert why == ["gated or private: set HF_TOKEN"]
    assert pins.latest(pin, http, FakeCommands(), {}, folder=FOLDER) is None  # the reason is the caller's to ask for


# ---------------------------------------------------------------- the Hugging Face token


def test_gated_repo_unknown_without_token() -> None:
    pin = Pin("hf", "m:e", "org/gated", COMMIT, "main")
    http = FakeHttp()
    http.answer("GET", hf_url("org/gated"), 401, '{"error":"Access to model org/gated is restricted."}')

    [status] = pins.check([pin], http, FakeCommands(), {"HF_TOKEN": ""}, folder=FOLDER)  # empty: not set

    assert (status.state, status.latest) == ("unknown", None)
    assert "HF_TOKEN" in status.reason
    assert [request.key for request in http.requests] == [None]

    with_token = FakeHttp()
    with_token.answer("GET", hf_url("org/gated"), 200, json.dumps({"sha": COMMIT}), key=TOKEN)
    [status] = pins.check([pin], with_token, FakeCommands(), {"HF_TOKEN": TOKEN}, folder=FOLDER)
    assert (status.state, status.latest) == ("current", COMMIT)


def test_a_gated_repo_is_unknown_and_not_outdated(fakes: Fakes) -> None:
    gated = next(pin for pin in every_pin() if pin.kind == "hf")
    rest = [pin for pin in every_pin() if (pin.kind, pin.source) != ("hf", gated.source)]
    fakes.upstream.answer(rest)
    fakes.http.answer("GET", hf_url(gated.source), 403, '{"error":"gated"}')

    assert cli.main(["pins", "check"], env=ENV, ports=fakes.ports) == pins.UNKNOWN  # unknown, not outdated
    unknown = [line for line in fakes.console.texts("info") if line.startswith("unknown")]
    assert unknown and all("set HF_TOKEN" in line for line in unknown)


def test_the_token_goes_to_hugging_face_only_and_is_never_shown(
    fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    fakes.upstream.answer(every_pin(), token=TOKEN)

    assert cli.main(["pins", "check"], env={**ENV, "HF_TOKEN": TOKEN}, ports=fakes.ports) == 0

    keyed = {request.url for request in fakes.http.requests if request.key == TOKEN}
    hf = {request.url for request in fakes.http.requests if request.url.startswith("https://huggingface.co/")}
    assert keyed == hf and hf
    assert all(TOKEN not in str(request.headers) for request in fakes.http.requests)
    for call in fakes.commands.queries:  # nor to git, in its arguments or its environment
        assert TOKEN not in " ".join(call.argv)
        assert call.env is not None and "HF_TOKEN" not in call.env.names()
    assert TOKEN not in " ".join(fakes.console.texts()) + "".join(capsys.readouterr())


# ---------------------------------------------------------------- each source


def test_a_hugging_face_pin_is_the_revision_its_branch_names() -> None:
    pin = Pin("hf", "m:e", "org/model", COMMIT, "main")
    http = FakeHttp()
    http.answer("GET", hf_url("org/model"), 200, json.dumps({"sha": OTHER}))

    assert pins.latest(pin, http, FakeCommands(), {}, folder=FOLDER) == OTHER
    [request] = http.requests
    assert request.timeout == pins.HTTP_TIMEOUT_S


def test_an_image_pin_is_the_digest_its_tag_names_now() -> None:
    pin = Pin("image", "o images.x", "ghcr.io/org/image", "sha256:" + "1" * 64, "latest")
    http = FakeHttp()
    Upstream(http, FakeCommands()).image("ghcr.io/org/image", "latest", "sha256:" + "2" * 64)

    assert pins.latest(pin, http, FakeCommands(), {}, folder=FOLDER) == "sha256:" + "2" * 64
    heads = [request for request in http.requests if request.method == "HEAD"]
    accepted = {media.strip() for media in heads[-1].headers["Accept"].split(",")}
    assert accepted >= {  # an index or list when the tag names several platforms, else the one manifest
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    }
    assert [request.key for request in http.requests] == [None, None, ANONYMOUS]


def test_an_image_on_docker_hub_is_asked_of_its_registry() -> None:
    pin = Pin("image", "o images.x", "cybench/cybench", "sha256:" + "1" * 64, "latest")
    http = FakeHttp()
    Upstream(http, FakeCommands()).image("cybench/cybench", "latest", "sha256:" + "1" * 64)

    assert pins.latest(pin, http, FakeCommands(), {}, folder=FOLDER) == "sha256:" + "1" * 64
    assert http.requests[0].url == "https://registry-1.docker.io/v2/cybench/cybench/manifests/latest"


def test_a_registry_that_needs_no_token_answers_at_once() -> None:
    pin = Pin("image", "o images.x", "ghcr.io/org/image", "sha256:" + "1" * 64, "latest")
    http = FakeHttp()
    _, _, url = manifest_url("ghcr.io/org/image", "latest")
    http.answer("HEAD", url, 200, headers={"docker-content-digest": "sha256:" + "3" * 64})

    assert pins.latest(pin, http, FakeCommands(), {}, folder=FOLDER) == "sha256:" + "3" * 64


@pytest.mark.parametrize(
    "challenge",
    [
        'Basic realm="ghcr.io"',
        'Bearer realm="http://ghcr.io/token",service="ghcr.io"',  # never anything to a plain-http realm
        "Bearer service=ghcr.io",
    ],
)
def test_a_registry_challenge_it_cannot_follow_is_unknown(challenge: str) -> None:
    pin = Pin("image", "o images.x", "ghcr.io/org/image", "sha256:" + "1" * 64, "latest")
    http = FakeHttp()
    _, _, url = manifest_url("ghcr.io/org/image", "latest")
    http.answer("HEAD", url, 401, headers={"www-authenticate": challenge})

    [status] = pins.check([pin], http, FakeCommands(), {}, folder=FOLDER)

    assert (status.state, status.latest) == ("unknown", None)
    assert len(http.requests) == 1


def test_a_git_pin_is_the_commit_its_branch_or_tag_names() -> None:
    head = Pin("git", "o pins.ref", "https://github.com/org/repo.git", COMMIT, "HEAD")
    tag = Pin("git", "o pins.ref", "https://github.com/org/repo.git", COMMIT, "refs/tags/v1.0")
    commands = FakeCommands()
    Upstream(FakeHttp(), commands).git(head.source, "HEAD", OTHER)
    Upstream(FakeHttp(), commands).git(tag.source, "refs/tags/v1.0", COMMIT)  # the peeled commit, not the tag object
    lightweight = [*pins.GIT_LS_REMOTE, tag.source, "refs/tags/v2.0", "refs/tags/v2.0^{}"]
    commands.answer(lightweight, f"{OTHER}\trefs/tags/v2.0\n", cwd=FOLDER)  # a tag that names the commit itself
    lightweight_pin = Pin("git", "o", tag.source, COMMIT, "refs/tags/v2.0")

    assert pins.latest(head, FakeHttp(), commands, ENV, folder=FOLDER) == OTHER
    assert pins.latest(tag, FakeHttp(), commands, ENV, folder=FOLDER) == COMMIT
    assert pins.latest(lightweight_pin, FakeHttp(), commands, ENV, folder=FOLDER) == OTHER
    for call in commands.queries:  # anonymous: no prompt, no git configuration (no credential helper), no hang
        assert call.timeout == pins.GIT_TIMEOUT_S
        assert call.env is not None
        env = call.env.as_dict()
        assert (env["GIT_TERMINAL_PROMPT"], env["GIT_CONFIG_NOSYSTEM"], env["GIT_CONFIG_GLOBAL"]) == (
            "0",
            "1",
            "/dev/null",
        )
        # and no repository's: in the folder given, looking for no repository above it (review of checkpoint 6, F2)
        assert (call.cwd, env["GIT_CEILING_DIRECTORIES"]) == (FOLDER, str(FOLDER.parent))
        assert env["PATH"] == ENV["PATH"] and "SPARK_LLM_HOME" not in env  # the allow-list only


def test_a_git_failure_is_unknown() -> None:
    pin = Pin("git", "o pins.ref", "https://github.com/org/gone.git", COMMIT, "HEAD")
    commands = FakeCommands()
    commands.answer([*pins.GIT_LS_REMOTE, pin.source, "HEAD"], "", stderr="fatal: could not read Username\n",
                    returncode=128, cwd=FOLDER)  # fmt: skip

    [status] = pins.check([pin], FakeHttp(), commands, {}, folder=FOLDER)

    assert (status.state, status.latest) == ("unknown", None)
    assert "128" in status.reason


def test_git_follows_no_redirect() -> None:
    # review of Task 31, M1: git follows a server's redirect by default (http.followRedirects=initial); pins check
    # follows none for a git pin either, as for a release's (R30-11)
    assert pins.GIT_LS_REMOTE == ("git", "-c", "http.followRedirects=false", "ls-remote")


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_a_git_repo_that_moved_is_unknown_and_its_redirect_is_not_followed(status: int) -> None:
    # git, refusing the redirect, fails as libcurl words it (tests/integration/test_pins_lookup.py has the real git)
    pin = Pin("git", "o pins.ref", "https://git.example.org/org/old-name.git", COMMIT, "HEAD")
    commands = FakeCommands()
    refused = f"fatal: unable to access '{pin.source}/': The requested URL returned error: {status}\n"
    commands.answer([*pins.GIT_LS_REMOTE, pin.source, "HEAD"], "", stderr=refused, returncode=128, cwd=FOLDER)

    [found] = pins.check([pin], FakeHttp(), commands, {}, folder=FOLDER)

    assert (found.state, found.latest) == ("unknown", None)
    assert found.reason == f"git.example.org answered {status}: {pins.MOVED}"
    assert [call.argv for call in commands.queries] == [[*pins.GIT_LS_REMOTE, pin.source, "HEAD"]]


@pytest.mark.parametrize("error", ["404", "500", "403"])
def test_a_git_error_that_is_no_redirect_is_a_failure(error: str) -> None:
    pin = Pin("git", "o pins.ref", "https://git.example.org/org/repo.git", COMMIT, "HEAD")
    commands = FakeCommands()
    refused = f"fatal: unable to access '{pin.source}/': The requested URL returned error: {error}\n"
    commands.answer([*pins.GIT_LS_REMOTE, pin.source, "HEAD"], "", stderr=refused, returncode=128, cwd=FOLDER)

    [found] = pins.check([pin], FakeHttp(), commands, {}, folder=FOLDER)

    assert (found.state, found.reason) == ("unknown", "git ls-remote failed (status 128)")


def test_a_release_pin_is_the_latest_release() -> None:
    pin = Pin("release", "o pins.version", "org/tool", "v0.8.1", "latest")
    http = FakeHttp()
    http.answer("GET", "https://api.github.com/repos/org/tool/releases/latest", 200, json.dumps({"tag_name": "v0.9.0"}))

    assert pins.latest(pin, http, FakeCommands(), {}, folder=FOLDER) == "v0.9.0"


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_a_release_repo_that_moved_is_unknown_and_its_redirect_is_not_followed(status: int) -> None:
    # R30-11: GitHub answers a renamed repo's API with a redirect to /repositories/<id>/... (its body names it too).
    # pins check follows no redirect: it says the repo moved, and the pin moves to the new name in the files.
    pin = Pin("release", "o pins.version", "org/old-name", "v0.8.1", "latest")
    moved = {"message": "Moved Permanently", "url": "https://api.github.com/repositories/1306715959/releases/latest"}
    http = FakeHttp()
    http.answer("GET", "https://api.github.com/repos/org/old-name/releases/latest", status, json.dumps(moved))

    [found] = pins.check([pin], http, FakeCommands(), {}, folder=FOLDER)

    assert (found.state, found.latest) == ("unknown", None)
    assert found.reason == (
        f"GitHub answered {status}: the repository moved (renamed or transferred): "
        "move the pin to its new name (no redirect is followed)"
    )
    assert len(http.requests) == 1


def test_a_release_is_looked_up_under_its_repos_new_name_while_the_download_keeps_the_old_url() -> None:
    # R30-11 and R31-12: veloGB10 stays at the Bash tool's release and URL (GitHub redirects the old name's download to
    # the new one, and curl follows it); pins check asks GitHub's API under the repo's name now (renamed_to), which
    # it answers without the redirect pins check does not follow
    velogb10 = registry().engines["velogb10"]
    [pin] = [pin for pin in every_pin() if pin.name == "velogb10 pins.version"]
    http = FakeHttp()
    http.answer("GET", "https://api.github.com/repos/sf-stav/VeloEngine/releases/latest", 200,
                json.dumps({"tag_name": "v0.8.6"}))  # fmt: skip

    [found] = pins.check([pin], http, FakeCommands(), {}, folder=FOLDER)

    assert velogb10.pins["releases"] == "https://github.com/sf-stav/veloGB10/releases/download"  # the Bash tool's
    assert (found.state, found.latest) == ("held", "v0.8.6")
    assert [request.url for request in http.requests] == [
        "https://api.github.com/repos/sf-stav/VeloEngine/releases/latest"
    ]


@pytest.mark.parametrize(
    ("kind", "current", "upstream", "state"),
    [
        ("pypi", "2.4.0", "2.4.0", "current"),
        ("pypi", "2.4.0", "2.10.0", "outdated"),  # versions compare as numbers, not text
        ("pypi", "2.4.0", "2.3.9", "current"),  # upstream older than the pin: nothing newer
        ("pypi", "13.0.2.14", "13.0.2.14", "current"),
        ("pypi", "1.13.2", "1.13.2.post1", "outdated"),  # not plain numbers: any other version is newer
        ("release", "1.3.6", "v1.3.6", "current"),  # a tag v<version>
        ("release", "v0.2.13", "v0.2.14", "outdated"),
        ("hf", COMMIT, COMMIT, "current"),
        ("hf", COMMIT, OTHER, "outdated"),  # a commit or digest: any other one
    ],
)
def test_newer_means_a_higher_version_or_another_commit(kind: str, current: str, upstream: str, state: str) -> None:
    pin = Pin(kind, "o", "org/x", current, "latest" if kind in ("pypi", "release") else "main")  # type: ignore[arg-type]
    http = FakeHttp()
    Upstream(http, FakeCommands()).answer([pin], {(kind, "org/x"): upstream})

    [status] = pins.check([pin], http, FakeCommands(), {}, folder=FOLDER)

    assert (status.state, status.latest) == (state, upstream if kind != "release" else "v" + upstream.removeprefix("v"))


@pytest.mark.parametrize(
    ("status", "body"),
    [(0, ""), (404, '{"error":"Repository not found"}'), (500, "boom"), (200, "not json"), (200, '{"sha": "main"}')],
)
def test_a_lookup_that_fails_is_unknown(status: int, body: str) -> None:
    pin = Pin("hf", "m:e", "org/model", COMMIT, "main")
    http = FakeHttp()
    http.answer("GET", hf_url("org/model"), status, body)

    [found] = pins.check([pin], http, FakeCommands(), {}, folder=FOLDER)

    assert (found.state, found.latest) == ("unknown", None)
    assert found.reason


def test_each_source_is_asked_once() -> None:
    # four builds of one repo at one revision: one lookup
    same = [Pin("hf", f"m:{engine}", "org/model", COMMIT, "main") for engine in ("a", "b", "c", "d")]
    http = FakeHttp()
    http.answer("GET", hf_url("org/model"), 200, json.dumps({"sha": COMMIT}))

    assert [status.state for status in pins.check(same, http, FakeCommands(), {}, folder=FOLDER)] == ["current"] * 4
    assert len(http.requests) == 1


def test_the_report_has_one_line_per_pin_then_the_counts() -> None:
    found = [
        pins.PinStatus(Pin("hf", "m:e", "org/m", COMMIT, "main"), "current", COMMIT),
        pins.PinStatus(Pin("pypi", "o pins.w", "w", "1.0", "latest", "fixed by o"), "held", "2.0", "fixed by o"),
        pins.PinStatus(
            Pin("image", "o images.x", "org/i", "sha256:" + "1" * 64, "1"), "outdated", "sha256:" + "2" * 64
        ),
        pins.PinStatus(Pin("hf", "g:e", "org/g", COMMIT, "main"), "unknown", None, "gated or private: set HF_TOKEN"),
    ]

    lines = pins.report(found)

    assert lines[:4] == [
        f"current   hf       m:e: org/m (main) at {COMMIT}",
        "held      pypi     o pins.w: w (latest) at 1.0, upstream has 2.0 (held: fixed by o)",
        f"outdated  image    o images.x: org/i (1) at sha256:{'1' * 64}, upstream has sha256:{'2' * 64}",
        f"unknown   hf       g:e: org/g (main) at {COMMIT}: gated or private: set HF_TOKEN",
    ]
    assert "PINNED_IMAGE_IDS" in lines[4]  # an image pin to bump: the parity world needs its new image ID too
    assert lines[-5:] == [
        "hf: 2 pins, 1 current, 0 outdated, 0 held, 1 unknown",
        "image: 1 pins, 0 current, 1 outdated, 0 held, 0 unknown",
        "git: 0 pins, 0 current, 0 outdated, 0 held, 0 unknown",
        "release: 0 pins, 0 current, 0 outdated, 0 held, 0 unknown",
        "pypi: 1 pins, 0 current, 0 outdated, 1 held, 0 unknown",
    ]
    assert pins.exit_status(found) == 1
    assert pins.exit_status([found[0], found[1], found[3]]) == 3  # unknown, not outdated
    assert pins.exit_status([found[0], found[1]]) == 0  # a held pin is never outdated
