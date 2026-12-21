"""`spark-llm pins check` (design, Pins and updates): for every pin in the model, engine and benchmark files and
tools.toml, whether upstream has something newer. It only reads, from the public sources: the Hugging Face revision
API (with HF_TOKEN when it is set, sent to huggingface.co only), a registry's manifests (HEAD, behind the registry's
anonymous pull token), `git ls-remote`, GitHub's latest release and PyPI's JSON. It needs no GPU, no Docker and no state
folder. Each pin is current, outdated (upstream has another commit or digest, or a higher version), held (its file
says it must not move, `held: <reason>` in its [tracks]: what upstream has is shown, never as outdated), or unknown (a
lookup that failed, or a gated repo without HF_TOKEN). The check exits 1 (OUTDATED) when a pin it follows is outdated,
else 3 (UNKNOWN) when one could not be looked up, else 0; a held pin never counts. (2 stays the usage error's.)

`git ls-remote` runs in an empty folder the caller makes for the run (`folder`), looking for no repository above it,
so no repository's git configuration (an `insteadOf`, a credential helper, a header) changes the lookup.

Bumping a pin stays a manual edit, followed by the checks for that build. An image pin's bump also means reading the
new image's ID for the parity tests (tests/parity/world.py PINNED_IMAGE_IDS: `docker image inspect -f '{{.Id}}'` of
the new digest on the Spark): the recorded Spark answers a pinned reference only when its tag's recorded ID is that
one, and tests/unit/test_pins.py fails until they agree.
"""

import json
import re
import urllib.parse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from spark_llm.core.allowlists import lookup_env
from spark_llm.ports import Commands, Http
from spark_llm.registry import Registry
from spark_llm.schema import (
    COMMIT,
    COMMIT_KEY_ENDS,
    GITHUB_RELEASES,
    HELD,
    HF_FILE_SOURCE,
    BenchmarkSpec,
    EngineSpec,
    pinned_images,
    release_key,
)
from spark_llm.settings import hf_token

type Kind = Literal["hf", "image", "git", "release", "pypi"]
type State = Literal["current", "outdated", "held", "unknown"]
KINDS: tuple[Kind, ...] = ("hf", "image", "git", "release", "pypi")
HTTP_TIMEOUT_S = 30.0  # each request's deadline
GIT_TIMEOUT_S = 60.0  # each `git ls-remote`, as `timeout -k 5 60` would end it
# git follows a server's redirect by default (http.followRedirects=initial); with false it treats every redirect as an
# error (git-config(1)), so a repository its server redirects is unknown (MOVED), as a release's is. GitHub's git
# service answers a renamed repository's old URL itself, without a redirect, so a git pin on GitHub cannot see a
# rename (docs/pins.md)
GIT_LS_REMOTE = ("git", "-c", "http.followRedirects=false", "ls-remote")
_GIT_REDIRECT = re.compile(r"The requested URL returned error: (30[1278])\b")  # libcurl's words, as git prints them
OUTDATED = 1  # the exit status when a pin it follows is outdated
UNKNOWN = 3  # when none is, but one could not be looked up (not 2: a usage error's, argparse's)

HF_API = "https://huggingface.co/api/models/"
GITHUB_API = "https://api.github.com/repos/"
PYPI_API = "https://pypi.org/pypi/"
DOCKER_HUB = "registry-1.docker.io"  # the registry of an image named without one (`cybench/cybench`)
# What a manifest HEAD accepts: an index (or list) when the tag names several platforms, else the one manifest. The
# digest the registry answers is the one `docker image inspect`'s RepoDigests shows for an image pulled by the tag.
MANIFESTS = (
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
)
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_VERSION = re.compile(r"v?(?P<numbers>[0-9]+(?:\.[0-9]+)*)")
_CHALLENGE_PARAM = re.compile(r'(\w+)="([^"]*)"')


@dataclass(frozen=True)
class Pin:
    """One pin: its `kind`, `name` (where it is declared: `<model>:<engine>`, `<owner> pins.<key>`, a setting...), the
    `source` upstream is asked (a Hugging Face repo, an image's repository, a git URL, GitHub's `owner/repo`, a PyPI
    project), its `current` value (a commit, `sha256:<digest>`, a version or tag) and what it follows there, `track`
    (a branch, an image tag, a git ref, `latest`). `held`: why it must not move, when its file says so (ruling
    R25-7); "" for a pin that follows upstream."""

    kind: Kind
    name: str
    source: str
    current: str
    track: str
    held: str = ""


@dataclass(frozen=True)
class PinStatus:
    """What upstream holds for a pin: `latest` (None when unknown), and why it is unknown or held (`reason`)."""

    pin: Pin
    state: State
    latest: str | None = None
    reason: str = ""


class _Unknown(Exception):
    """A lookup that gave no answer: its message says why."""


# ---------------------------------------------------------------- what the files pin


def collect(registry: Registry) -> list[Pin]:
    """Every pin the declarations hold, by kind (KINDS' order), each in its file's order:

    - hf: a build's revision (its repo's `main`), a repo setting's (DRAFTER_27B_REPO), and each `<repo>@<commit>` a
      build's options name (Strata's file_sources);
    - image: an `images` value or an image setting's default pinned by digest (the images built here from a pinned
      checkout are not downloaded), following the tag it was read from: its `image_tags` or `tracks` entry, or the tag
      written beside the digest (`<repo>:<tag>@sha256:...`);
    - git: a `<prefix>ref` or `<prefix>commit` pin with its `<prefix>repo`, and a `<X>_REF` setting with its `<X>_REPO`,
      following the repo's HEAD, or the tag a `<prefix>tag` pin names (Strata's release commit);
    - release: a GitHub `releases` pin, at the `tag` or `version` pin beside it or its `*_VERSION` setting;
    - pypi: each tools.toml version, and each `cuda_wheels` requirement.

    A SHA-256 is no pin of its own: it is the file the pinned version, release or revision holds. A pin whose file's
    [tracks] (or its build's `tracks`) says `held: <reason>` carries that reason (`held`): Strata's release and the
    model revisions it fixes, PolyStrata's CUDA wheels, vllm-flash's base image."""
    found: list[Pin] = []
    for build in registry.builds():
        where = f"{build.model}:{build.engine}"
        if build.revision is not None:
            found.append(Pin("hf", where, build.repo, build.revision, "main", _held(build.tracks, "revision")))
        for value in build.options.values():
            sources = value.items() if isinstance(value, dict) else ()
            for file, source in sources:
                if (match := HF_FILE_SOURCE.fullmatch(source)) is not None:
                    held = _held(build.tracks, file)
                    found.append(Pin("hf", f"{where} {file}", match["repo"], match["revision"], "main", held))
    for setting in registry.settings.values():
        if setting.revision is not None:
            found.append(Pin("hf", setting.name, setting.default, setting.revision, "main"))
    owners: list[tuple[str, EngineSpec | BenchmarkSpec]] = [*registry.engines.items(), *registry.benchmarks.items()]
    for owner, spec in owners:
        found += _images(owner, spec)
    for owner, spec in owners:
        found += _commits(owner, spec)
    for owner, spec in owners:
        found += _releases(owner, spec)
    for owner, spec in owners:
        for requirement in spec.pins.get("cuda_wheels", "").split():
            package, _, version = requirement.partition("==")
            held = _held(spec.tracks, "cuda_wheels")
            pin = Pin("pypi", f"{owner} pins.cuda_wheels {package}", package, version, "latest", held)
            found.append(pin)
    for package, version in registry.tools.items():
        found.append(Pin("pypi", f"tools.toml {package}", package, version, "latest"))
    return found


def _images(owner: str, spec: EngineSpec | BenchmarkSpec) -> list[Pin]:
    found = []
    for key, image in pinned_images(spec.images, spec.env).items():
        where = f"images.{key}" if key in spec.images else key
        name, _, digest = image.partition("@")
        track = spec.tracks.get(key, "")
        tag = spec.image_tags.get(key) or ("" if track.startswith(HELD) else track)
        repo, _, inline = name.rpartition(":") if ":" in name.rsplit("/", 1)[-1] else (name, "", "")
        followed = tag.removeprefix(f"{repo}:") if tag else inline
        found.append(Pin("image", f"{owner} {where}", repo, digest, followed, _held(spec.tracks, key)))
    return found


def _commits(owner: str, spec: EngineSpec | BenchmarkSpec) -> list[Pin]:
    found = []
    for key, commit in spec.pins.items():
        prefix = next((key.removesuffix(end) for end in COMMIT_KEY_ENDS if key.endswith(end)), None)
        if prefix is None:
            continue
        tag = spec.pins.get(f"{prefix}tag")
        track = f"refs/tags/{tag}" if tag else "HEAD"
        source = spec.pins.get(f"{prefix}repo", "")
        found.append(Pin("git", f"{owner} pins.{key}", source, commit, track, _held(spec.tracks, key)))
    settings = {setting.name: setting for setting in spec.env}
    for name, setting in settings.items():
        if name.endswith("_REF"):
            repo = settings.get(name.removesuffix("_REF") + "_REPO")
            repo_url = repo.default if repo else ""
            found.append(Pin("git", f"{owner} {name}", repo_url, setting.default, "HEAD", _held(spec.tracks, name)))
    return found


def _releases(owner: str, spec: EngineSpec | BenchmarkSpec) -> list[Pin]:
    key = release_key(spec.pins, spec.env)  # its tag or version pin, its *_VERSION setting, or `releases` itself
    if key is None:
        return []
    match = GITHUB_RELEASES.fullmatch(spec.pins["releases"])
    # the repo under its name now when it was renamed (schema.check_renamed): GitHub's API redirects the old one
    source = spec.pins.get("renamed_to") or (match["repo"] if match else spec.pins["releases"])
    settings = {setting.name: setting.default for setting in spec.env}
    if key in settings:
        current, where = settings[key], key
    else:  # nothing names the version when the key is `releases` itself
        current, where = ("" if key == "releases" else spec.pins[key]), f"pins.{key}"
    return [Pin("release", f"{owner} {where}", source, current, "latest", _held(spec.tracks, key))]


def _held(tracks: Mapping[str, str], key: str) -> str:
    """Why the pin `key` must not move (its `held: <reason>` track), or "" when it follows upstream."""
    track = tracks.get(key, "")
    return track.removeprefix(HELD) if track.startswith(HELD) else ""


# ---------------------------------------------------------------- what upstream holds


def latest(
    pin: Pin, http: Http, cmd: Commands, env: Mapping[str, str], *, folder: Path, why: list[str] | None = None
) -> str | None:
    """What `pin` follows holds now upstream (a commit, `sha256:<digest>`, a tag or a version), or None when that is
    unknown, the reason then added to `why` when it is given. `env` is the run's environment (Settings.env): HF_TOKEN
    comes from it, for huggingface.co only, and git gets an allow-listed part of it. `folder` is an empty folder git
    runs in (lookup_env): the caller makes it, and removes it after."""
    try:
        return _latest(pin, http, cmd, env, folder)
    except _Unknown as unknown:
        if why is not None:
            why.append(str(unknown))
        return None


def _latest(pin: Pin, http: Http, cmd: Commands, env: Mapping[str, str], folder: Path) -> str:
    match pin.kind:
        case "hf":
            return _hf(pin, http, env)
        case "image":
            return _image(pin, http)
        case "git":
            return _git(pin, cmd, env, folder)
        case "release":
            url = f"{GITHUB_API}{_path(pin.source)}/releases/latest"
            return _field(_json(http, url, "GitHub", moved=MOVED), "tag_name", "GitHub")
        case "pypi":
            info = _json(http, f"{PYPI_API}{_path(pin.source)}/json", "PyPI").get("info")
            return _field(info if isinstance(info, dict) else {}, "version", "PyPI")


def _path(name: str) -> str:
    return urllib.parse.quote(name, safe="/")


# What a GitHub redirect means for a release pin: GitHub answers a renamed or transferred repository's API with a
# redirect to /repositories/<id>/... (R30-11: sf-stav/veloGB10, now sf-stav/VeloEngine). No redirect is followed (the
# Http port's rule); the pin moves to the new name in its file, or names it in `renamed_to` where the downloads keep
# the old URL, which GitHub redirects (veloGB10, at the Bash tool's release and URL: R31-12).
MOVED = "the repository moved (renamed or transferred): move the pin to its new name (no redirect is followed)"
_REDIRECTS = (301, 302, 307, 308)


def _json(http: Http, url: str, who: str, *, key: str | None = None, moved: str = "") -> dict[str, object]:
    response = http.get(url, key=key, timeout=HTTP_TIMEOUT_S)
    if moved and response.status in _REDIRECTS:
        raise _Unknown(f"{who} answered {response.status}: {moved}")
    if response.status != 200 or response.incomplete:
        raise _Unknown(f"{who} answered {response.status}" if response.status else f"no answer from {who}")
    try:
        found = json.loads(response.body)
    except ValueError:
        raise _Unknown(f"{who} answered no JSON") from None
    if not isinstance(found, dict):
        raise _Unknown(f"{who} answered no JSON object")
    return found


def _field(found: Mapping[str, object], name: str, who: str) -> str:
    value = found.get(name)
    if not isinstance(value, str) or not value:
        raise _Unknown(f"{who}'s answer has no {name}")
    return value


def _hf(pin: Pin, http: Http, env: Mapping[str, str]) -> str:
    """The commit the repo's branch names now (the revision API, the URL huggingface_hub's model_info asks). The
    token, when set, goes to huggingface.co only; a gated or private repo answers 401 or 403 without one."""
    token = hf_token(env)
    url = f"{HF_API}{_path(pin.source)}/revision/{urllib.parse.quote(pin.track, safe='')}"
    response = http.get(url, key=token, timeout=HTTP_TIMEOUT_S)
    if response.status in (401, 403):
        raise _Unknown(
            "gated or private: set HF_TOKEN" if token is None else "gated or private: HF_TOKEN has no access"
        )
    if response.status != 200:
        raise _Unknown(f"Hugging Face answered {response.status}" if response.status else "no answer from Hugging Face")
    try:
        found = json.loads(response.body)
    except ValueError:
        raise _Unknown("Hugging Face answered no JSON") from None
    sha = found.get("sha") if isinstance(found, dict) else None
    if not isinstance(sha, str) or not COMMIT.fullmatch(sha):
        raise _Unknown("Hugging Face's answer has no commit")
    return sha


def _registry(repo: str) -> tuple[str, str]:
    """The registry host and the repository path in it of an image repository, as Docker reads a name: a first part
    with a `.` or `:` (or `localhost`) is the registry; else Docker Hub, `library/` before a name of one part."""
    first, _, rest = repo.partition("/")
    if rest and ("." in first or ":" in first or first == "localhost"):
        return (DOCKER_HUB if first == "docker.io" else first), rest
    return DOCKER_HUB, repo if rest else f"library/{repo}"


def _image(pin: Pin, http: Http) -> str:
    """The digest the tag names now: a manifest HEAD (which no registry counts as a pull), behind the anonymous pull
    token the registry's 401 challenge names (a `Bearer` realm on https, asked for `service` and `scope`); the token
    goes to that registry only."""
    if not pin.track:
        raise _Unknown("no tag to follow: name it in the file's [tracks]")
    host, path = _registry(pin.source)
    url = f"https://{host}/v2/{path}/manifests/{urllib.parse.quote(pin.track, safe='')}"
    accept = {"Accept": ", ".join(MANIFESTS)}
    head = http.head(url, headers=accept, timeout=HTTP_TIMEOUT_S)
    if head.status == 401:
        token = _anonymous_token(http, head.headers.get("www-authenticate", ""), path)
        head = http.head(url, key=token, headers=accept, timeout=HTTP_TIMEOUT_S)
    if head.status != 200:
        raise _Unknown(f"{host} answered {head.status}" if head.status else f"no answer from {host}")
    digest = head.headers.get("docker-content-digest", "")
    if not _DIGEST.fullmatch(digest):
        raise _Unknown(f"{host} named no sha256 digest")
    return digest


def _anonymous_token(http: Http, challenge: str, path: str) -> str:
    scheme, _, params = challenge.partition(" ")
    found = dict(_CHALLENGE_PARAM.findall(params))
    realm = found.get("realm", "")
    if scheme.lower() != "bearer" or not realm.startswith("https://"):
        raise _Unknown("the registry asks for credentials pins check does not send")
    query = {"service": found["service"]} if "service" in found else {}
    query["scope"] = found.get("scope") or f"repository:{path}:pull"
    answer = _json(http, f"{realm}?{urllib.parse.urlencode(query)}", "the registry's token service")
    for name in ("token", "access_token"):
        token = answer.get(name)
        if isinstance(token, str) and token:
            return token
    raise _Unknown("the registry's token service gave no token")


def _git(pin: Pin, cmd: Commands, env: Mapping[str, str], folder: Path) -> str:
    """The commit the repo's HEAD, or the tag `track` names (peeled: an annotated tag's commit), points at now. git
    runs in `folder`, outside any repository (lookup_env), so it reads no git configuration at all, and follows no
    redirect (GIT_LS_REMOTE): a redirected repository is unknown, as moved. A GitHub rename does not show here:
    GitHub's git service answers the old URL directly, without a redirect (docs/pins.md)."""
    if not pin.source.startswith("https://"):
        raise _Unknown("not a repository URL")
    patterns = [pin.track] if pin.track == "HEAD" else [pin.track, f"{pin.track}^{{}}"]
    argv = [*GIT_LS_REMOTE, pin.source, *patterns]
    found = cmd.query(argv, cwd=folder, env=lookup_env(env, folder=folder), timeout=GIT_TIMEOUT_S)
    if found.returncode != 0:
        if redirect := _GIT_REDIRECT.search(found.stderr):
            raise _Unknown(f"{urllib.parse.urlsplit(pin.source).hostname} answered {redirect.group(1)}: {MOVED}")
        raise _Unknown(f"git ls-remote failed (status {found.returncode})")
    refs = {}  # `<oid> TAB <ref>` lines: a ref's commit, and an annotated tag's as `<ref>^{}`
    for line in found.stdout.splitlines():
        oid, _, ref = line.partition("\t")
        refs[ref] = oid
    commit = refs.get(patterns[-1]) or refs.get(pin.track, "")  # the peeled commit, else the ref's own
    if not COMMIT.fullmatch(commit):
        raise _Unknown(f"git ls-remote names no {pin.track}")
    return commit


# ---------------------------------------------------------------- the check


def _newer(pin: Pin, upstream: str) -> bool:
    """Whether `upstream` is newer than the pin: a higher version when both are numbers (`v1.2.3` as `1.2.3`), any
    other value otherwise (a commit or digest has no order)."""
    if pin.kind in ("release", "pypi"):
        ours, theirs = _VERSION.fullmatch(pin.current), _VERSION.fullmatch(upstream)
        if ours is not None and theirs is not None:
            a, b = ([int(n) for n in m["numbers"].split(".")] for m in (ours, theirs))
            width = max(len(a), len(b))
            return b + [0] * (width - len(b)) > a + [0] * (width - len(a))
    return upstream != pin.current


def check(pins: Sequence[Pin], http: Http, cmd: Commands, env: Mapping[str, str], *, folder: Path) -> list[PinStatus]:
    """Each pin's status, in order; each source (kind, source, track) asked once, through `latest` (git in `folder`).
    A held pin is held whatever its source answers (unknown when it answers nothing)."""
    asked: dict[tuple[str, str, str], tuple[str | None, str]] = {}
    found = []
    for pin in pins:
        key = (pin.kind, pin.source, pin.track)
        if key not in asked:
            why: list[str] = []
            asked[key] = (latest(pin, http, cmd, env, folder=folder, why=why), "; ".join(why))
        upstream, reason = asked[key]
        if upstream is None:
            found.append(PinStatus(pin, "unknown", None, reason))
        elif pin.held:  # what upstream has, whatever it is: the file says this pin does not move
            found.append(PinStatus(pin, "held", upstream, pin.held))
        else:
            found.append(PinStatus(pin, "outdated" if _newer(pin, upstream) else "current", upstream))
    return found


def report(statuses: Sequence[PinStatus]) -> list[str]:
    """One line per pin, a note when an image pin is outdated, then each kind's counts (held ones apart)."""
    lines = []
    for status in statuses:
        pin = status.pin
        line = f"{status.state:<10}{pin.kind:<9}{pin.name}: {pin.source} ({pin.track}) at {pin.current}"
        if status.state == "outdated":
            line += f", upstream has {status.latest}"
        elif status.state == "held":
            line += f", upstream has {status.latest} (held: {status.reason})"
        elif status.state == "unknown":
            line += f": {status.reason}"
        lines.append(line)
    if any(status.state == "outdated" and status.pin.kind == "image" for status in statuses):
        lines.append(
            "note: an image pin bumped needs its new image ID in tests/parity/world.py PINNED_IMAGE_IDS "
            "(docker image inspect -f '{{.Id}}' <the new reference>, on the Spark)"
        )
    for kind in KINDS:
        counts = Counter(status.state for status in statuses if status.pin.kind == kind)
        total = sum(counts.values())
        lines.append(
            f"{kind}: {total} pins, {counts['current']} current, {counts['outdated']} outdated, {counts['held']} held, "
            f"{counts['unknown']} unknown"
        )
    return lines


def exit_status(statuses: Sequence[PinStatus]) -> int:
    """OUTDATED (1) when a pin it follows is outdated, else UNKNOWN (3) when one could not be looked up, else 0: a
    check that could look nothing up never passes for one that found everything current. A held pin never counts,
    whatever its lookup gave."""
    followed = {status.state for status in statuses if not status.pin.held}
    return OUTDATED if "outdated" in followed else UNKNOWN if "unknown" in followed else 0
