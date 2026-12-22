"""Downloads: the Hugging Face CLI in the state folder's venv and `hf download`, `curl` (plain, or resumable up to a
pinned size), SHA-256 checks remembered in `.spark-llm-verified`, linking a file a sibling folder already holds,
pinned release tarballs, and the disk preflight before an install (spark-llm.sh hf_cli 235-242, make_dirs and
preflight 249-256, download 270-280, st_real/st_stat/st_ok/st_verify 590-612, st_curl 614-624, st_fetch 625-640,
tf_install 851-870, vg_install 922-938).

Every program runs with the oracle's exact argv (the parity world answers on it), and as the oracle runs it: what it
runs through `run` goes through Commands.run (under --dry-run only its `+ ` line), what it calls directly goes through
Commands.run with check=False when its output reaches the terminal (curl, `sha256sum -c`, tar) or Commands.query when
the script reads it (`df`, `sha256sum < "$f"`, their stderr left on the terminal), and its direct file changes (mkdir
-p, rm -f, mv) through Files. The
oracle's dry-run descriptions (599, 617, 859, 929) are printed verbatim through Commands.describe.

Core holds no engine or model value: repos, revisions, URLs, SHA-256s, sizes and sibling folders come from the
callers, which read them from the declarations."""

import re
import string
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from spark_llm.core.containers import Containers
from spark_llm.core.context import Ctx
from spark_llm.core.pythons import make_venv, need_python3
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.ports import has_content
from spark_llm.schema import EngineSpec
from spark_llm.settings import hf_token

# Where a hashed file's result is kept, beside the file: one line "SHA-256 size mtime name" per file.
VERIFIED = ".spark-llm-verified"
GATED_NOTE = "Note: some repos are gated. Request access on Hugging Face, then export HF_TOKEN or run 'hf auth login'."
HF_CLI_PACKAGE = "huggingface_hub"  # its pin, if any, is tools.toml's [pypi] entry of this name
RESUME_TRIES = 40  # st_curl: transfers before it gives up
RESUME_PAUSE_S = 20  # st_curl: the pause after a transfer that broke off
# st_curl's transfer: fail on an HTTP error, follow redirects (each pass resolves the Hub's URL to a fresh signed
# link), and give up on a stalled connection (under 100 kB/s for two minutes) so the loop can try again.
RESUMABLE_CURL = [
    "curl", "-fL", "--progress-bar", "--connect-timeout", "30", "--speed-limit", "100000", "--speed-time", "120",
]  # fmt: skip
STATE_DIRS = ("models", "logs", "results", "speed")  # make_dirs, in its order
DEFAULT_NEED_GB = 80  # preflight's want=${2:-80}
_AWK_BLANKS = re.compile(r"[ \t\n]+")  # awk's default field separator: runs of blanks


def split_source(source: str) -> tuple[str, str]:
    """`repo@revision` as the oracle splits it: `${spec%%@*}` and `${spec#*@}` (without an `@`, both are the whole
    text): link_or_fetch's source of a file (Strata's pinned files). Its one caller is link_or_fetch, so the strata
    engine (engines/strata) is the only user; the plan keeps it here with the other download pieces."""
    repo, _, revision = source.partition("@")
    return repo, revision if "@" in source else source


def sibling_link(sibling: Path, name: str) -> str:
    """The text of the link link_or_fetch makes at `<model_dir>/<name>` to the same file in `sibling`, a folder beside
    `model_dir`: read from the link's own folder, so one `../` per folder of `name`, then `<sibling>/<name>`. For a
    name with no folder in it, that is the oracle's `../<sibling>/<name>` (st_fetch, spark-llm.sh 634), byte for byte.
    The oracle writes that form for every name, which dangles for one in a subfolder (1214's `IQ2_XXS/<shard>`, which
    a set moved aside or a second set may hold: review of Task 32 round 2, M1); no case of v1.0.0 links one
    (differences.toml, builds-added-since-v1)."""
    # Assumed, not checked: `sibling` is a child of model_dir's parent, as the oracle's `../$(basename "$o")` assumes.
    # Every caller holds it: the strata engine's siblings are its glob of the sets' folder (sets()), and each build's
    # folder and shared_folder are in that folder. A sibling elsewhere would need the path from the link's folder to it.
    up = "../" * len(PurePosixPath(name).parts)
    return f"{up}{sibling.name}/{name}"


def make_dirs(ctx: Ctx) -> None:
    """make_dirs: the state folder's models/, logs/, results/ and speed/ (with every parent); nothing under --dry-run.
    An install's preflight, a start and the speed benchmark call it."""
    if ctx.settings.dry_run:
        return
    for name in STATE_DIRS:
        ctx.files.mkdir(ctx.paths.home / name)


class Downloads:
    """What an install downloads, and how each file is checked before it is trusted."""

    def __init__(self, ctx: Ctx) -> None:
        self._ctx = ctx

    # ---------------------------------------------------------------- programs and the Hugging Face CLI

    def need(self, *programs: str) -> None:
        """`need NAME` for each in turn: the first one not installed fails with `missing: NAME`."""
        for program in programs:
            if self._ctx.cmd.which(program) is None:
                raise SparkLlmError(f"missing: {program}")

    def hf(self) -> Path:
        """The Hugging Face CLI the downloads run: `$BASE/venv/bin/hf`."""
        return self._ctx.paths.venv / "bin" / "hf"

    def ensure_hf_cli(self) -> None:
        """hf_cli: python3 must be there (`need python3`); then, unless `$BASE/venv/bin/hf` is executable, say so and
        make the venv and install huggingface_hub[cli] into it, at its tools.toml pin when one is set
        (`huggingface_hub[cli]==<version>`, the Spark's since Task 24; the oracle installs the latest). The oracle's
        python3 is the first on PATH; the package's own environment comes first on PATH under `uv run`, so it is left
        out of the venv's PATH as it is for the key proxy (core.pythons.need_python3, make_venv), and the venv gets
        the interpreter the oracle's would."""
        ctx = self._ctx
        need_python3(ctx)
        if ctx.files.is_executable(self.hf()):
            return
        venv = ctx.paths.venv
        ctx.console.say(f"Installing the Hugging Face CLI into {venv}")
        make_venv(ctx, venv)
        pin = ctx.registry.tools.get(HF_CLI_PACKAGE, "")
        requirement = f"{HF_CLI_PACKAGE}[cli]" + (f"=={pin}" if pin else "")
        ctx.cmd.run([str(venv / "bin" / "pip"), "install", "-q", "-U", requirement])

    def hf_download(self, repo: str, revision: str | None, includes: Sequence[str], local_dir: Path) -> None:
        """download: a build's weights. The gated-repo note when no token is at hand (HF_TOKEN empty, and no
        non-empty `${HF_HOME:-$HOME/.cache/huggingface}/token`), `Downloading <repo>[ at <revision>][ (<includes>)]`,
        then `hf download <repo> [--include <pattern>]... [--revision <revision>] --local-dir <local_dir>`: one
        --include per pattern, since `hf download` reads a second pattern after one flag as a file name. The token
        never goes on the command line: hf reads it from its environment or the file."""
        if not self._has_token():
            self._ctx.console.say(GATED_NOTE)
        at = f" at {revision}" if revision else ""
        patterns = ",".join(includes)
        self._ctx.console.say(f"Downloading {repo}{at}{f' ({patterns})' if patterns else ''}")
        self.hf_fetch(repo, local_dir, includes=includes, revision=revision or None)

    def hf_fetch(
        self,
        repo: str,
        local_dir: Path,
        *,
        files: Sequence[str] = (),
        includes: Sequence[str] = (),
        revision: str | None = None,
    ) -> None:
        """`run $BASE/venv/bin/hf download <repo> [<file>]... [--include <pattern>]... [--revision <revision>]
        --local-dir <local_dir>`, and nothing said: the bare command a build's download (above), the DFlash2 drafter
        (spark-llm.sh 290) and one pinned file (639) run. An empty pattern is skipped, as the oracle's loop skips it.
        A failure ends the run with hf's status (CommandFailed), as under set -e."""
        argv = [str(self.hf()), "download", repo, *files]
        for pattern in includes:
            if pattern:
                argv += ["--include", pattern]
        if revision is not None:
            argv += ["--revision", revision]
        self._ctx.cmd.run([*argv, "--local-dir", str(local_dir)])

    def _has_token(self) -> bool:
        env = self._ctx.settings.env
        if hf_token(env) is not None:
            return True
        hf_home = env.get("HF_HOME") or (f"{env['HOME']}/.cache/huggingface" if "HOME" in env else None)
        if hf_home is None:  # HOME unset: no token file to look at (bash would stop on `HOME: unbound variable`)
            return False
        token = Path(f"{hf_home}/token")
        return has_content(self._ctx.files, token)  # [ -s ]

    # ---------------------------------------------------------------- curl

    def fetch(self, url: str, dest: Path, *, resume: bool = False, size: int | None = None) -> bool:
        """Download `url` to `dest` with curl. Plain: `curl -fsSL -o <dest> <url>` once (a `run` line under dry run),
        True when curl exits 0; the caller fails with its own message otherwise. With the pinned `size`, st_curl
        (`resume` changes nothing then: st_curl always resumes): curl -C - into `<dest>.part` until it has `size`
        bytes, pausing 20 s after each transfer that breaks off and giving up after 40 transfers; a `.part` larger
        than `size` is refused; then the `.part` becomes `dest`, and the result is True. Under dry run only its
        description (spark-llm.sh 617). Messages name the file by `dest`'s name. `resume` without `size` is a
        ValueError: the oracle's one resumable download is st_curl, always with the size (614-624; its other curls,
        679, 863 and 933, are plain). The plain form's callers are `release` and Strata's engine package, the `size`
        form's link_or_fetch (Strata's Engram): the strata engine (engines/strata) is the `size` form's only user."""
        if resume and size is None:
            raise ValueError(
                "a resumable fetch is st_curl's, which needs the pinned size (spark-llm.sh 614-624; the plain curls at "
                "679, 863 and 933 never resume)"
            )
        if size is not None:
            self._resumable(url, dest, size, dest.name)
            return True
        return self._ctx.cmd.run(["curl", "-fsSL", "-o", str(dest), url], check=False) == 0

    def _resumable(self, url: str, dest: Path, size: int, name: str) -> None:
        """st_curl (fetch's `size` form, link_or_fetch's `resume`)."""
        ctx = self._ctx
        part = f"{dest}.part"
        if ctx.settings.dry_run:
            ctx.cmd.describe(f"curl -fL -C - -o {part} {url}   (until it has {size} bytes; then mv {part} {dest})")
            return
        tries = 0
        while self._size_or_zero(Path(part)) < size:
            tries += 1
            if tries > RESUME_TRIES:
                raise SparkLlmError(
                    f"the download of {name} broke off {RESUME_TRIES} times: run --install again to resume it"
                )
            if ctx.cmd.run([*RESUMABLE_CURL, "-C", "-", "-o", part, url], check=False) != 0:
                ctx.clock.sleep(RESUME_PAUSE_S)
        if ctx.files.size(Path(part)) != size:
            raise SparkLlmError(
                f"{part} is larger than the pinned file ({size} bytes): delete it and run --install again"
            )
        ctx.files.rename(Path(part), dest)

    def _size_or_zero(self, path: Path) -> int:
        """`stat -c %s <path> 2>/dev/null || echo 0`."""
        return self._ctx.files.size(path) if self._ctx.files.is_file(path) else 0

    # ---------------------------------------------------------------- SHA-256 checks and the verified cache

    def verified(self, folder: Path, name: str, sha256: str, size: int) -> bool:
        """st_ok, which hashes nothing: `<folder>/<name>`, followed through links to the file itself, is a file of
        the pinned `size` whose `.spark-llm-verified` (beside that file) holds the whole line `<sha256> <size>
        <mtime> <its name>` for its current size and modification time. Any change to either, and it is no longer
        vouched for. Strata's missing files and link_or_fetch ask it, and verify first: the strata engine
        (engines/strata) is its only user, through them; the plan keeps it here with the other download pieces."""
        real = self._real_file(folder, name)
        if real is None:
            return False
        try:
            got, mtime = self._ctx.files.size(real), self._seconds(real)
            stamp = self._ctx.files.read_bytes(real.parent / VERIFIED)
        except OSError:
            return False
        return got == size and f"{sha256} {got} {mtime} {real.name}".encode() in stamp.split(b"\n")  # grep -qxF

    def verify(self, folder: Path, name: str, sha256: str, size: int) -> bool:
        """st_verify: True when the cache already vouches for the file (verified), with nothing hashed. Otherwise,
        under dry run, describe the check (`+ check sha256 of <folder>/<name> is <sha256>`) and return False. In a
        real run, fail unless the file is there and has the pinned size, say `Checking <name> against its pinned
        SHA-256`, hash it with `sha256sum < <file>` and fail unless it matches (the file is kept: the message says to
        delete it); then record its line, replacing any line for the same name, and return False (Strata's
        st_verify). Its one caller is the strata engine's install (engines/strata); the plan keeps it here."""
        ctx = self._ctx
        if self.verified(folder, name, sha256, size):
            return True
        shown = f"{folder}/{name}"
        if ctx.settings.dry_run:
            ctx.cmd.describe(f"check sha256 of {shown} is {sha256}")
            return False
        real = self._real_file(folder, name)
        if real is None:
            raise SparkLlmError(f"missing {shown}")
        got_size, mtime = ctx.files.size(real), self._seconds(real)
        if got_size != size:
            raise SparkLlmError(
                f"{shown} is {got_size} bytes, the pinned file {size}: delete it and run --install again"
            )
        ctx.console.say(f"Checking {name} against its pinned SHA-256")
        hashed = ctx.cmd.query(["sha256sum"], input_file=real, show_stderr=True)  # $(...) reads only its stdout
        if hashed.returncode != 0:
            raise CommandFailed(["sha256sum"], hashed.returncode, "", shown=True)
        got = hashed.stdout.rstrip("\n").split(" ", 1)[0]  # ${got%% *} of $(...)
        if got != sha256:
            raise SparkLlmError(
                f"{shown} does not match its pinned SHA-256 ({sha256}, it hashes to {got}): "
                "delete it and run --install again"
            )
        stamp = real.parent / VERIFIED
        kept = self._other_lines(stamp, real.name)
        ctx.files.write_text(Path(f"{stamp}.new"), f"{kept}{sha256} {got_size} {mtime} {real.name}\n")
        ctx.files.rename(Path(f"{stamp}.new"), stamp)
        return False

    def _seconds(self, path: Path) -> int:
        """st_stat's mtime, `stat -L -c %Y`: the whole seconds of the exact nanoseconds, never a float rounded up to
        the next second (both tools read and write the same `.spark-llm-verified`)."""
        return self._ctx.files.mtime_ns(path) // 1_000_000_000

    def _real_file(self, folder: Path, name: str) -> Path | None:
        """st_real, then `[ -f ]`: the file `<folder>/<name>` names, every link followed; None when there is no
        such file (missing, a folder, a dangling link or a loop)."""
        try:
            real = self._ctx.files.resolve(Path(f"{folder}/{name}"))
        except OSError:
            return None
        return real if self._ctx.files.is_file(real) else None

    def _other_lines(self, stamp: Path, name: str) -> str:
        """`awk -v n=<name> '$4 != n' <stamp>`: every line whose fourth blank-separated field is not `name`, each
        ended with a newline; nothing when the file cannot be read."""
        try:
            text = self._ctx.files.read_bytes(stamp).decode("utf-8", errors="replace")
        except OSError:
            return ""
        records = text.split("\n")
        if text.endswith("\n"):
            records.pop()
        kept = []
        for record in records if text else []:
            fields = [field for field in _AWK_BLANKS.split(record) if field]
            if (fields[3] if len(fields) > 3 else "") != name:
                kept.append(f"{record}\n")
        return "".join(kept)

    def pin_matches(self, folder: Path, name: str, sha256: str) -> bool:
        """`( cd <folder> && printf '%s  %s\\n' <sha256> <name> | sha256sum -c --quiet - )`: whether the file
        matches its pin, which is never the release's own checksum file; sha256sum's FAILED line and warning go to
        the terminal. A real run's check: a dry run describes it instead."""
        argv = ["sha256sum", "-c", "--quiet", "-"]
        return self._ctx.cmd.run(argv, cwd=folder, input=f"{sha256}  {name}\n", check=False) == 0

    # ---------------------------------------------------------------- one pinned file: link it or fetch it

    def link_or_fetch(
        self,
        model_dir: Path,
        name: str,
        sha256: str,
        size: int,
        *,
        source: str,
        siblings: Sequence[Path],
        resume: bool,
    ) -> None:
        """st_fetch: put `<model_dir>/<name>` in place unless it is there (verify checks it afterwards). A link
        whose file is gone is removed first (`run rm -f`). The file's folder is made (not under dry run). Then, from
        `siblings` (the caller's glob of the folders that may hold it, `model_dir` among them or not), the first one
        that is not `model_dir`, whose `<name>` is not itself a link and that the cache vouches for, is linked to
        (`run ln -s <sibling_link> <model_dir>/<name>`: the oracle's `../<sibling>/<name>` for a name with no folder
        in it) instead of a second download. Otherwise it is fetched
        from `source` (`repo@revision`): with `resume`, by curl from the Hub's resolve URL (fetch with resume: a
        file above huggingface_hub's 50 GB plain-HTTP limit), else by `hf download <repo> <name> --revision
        <revision> --local-dir <model_dir>` (Strata's st_fetch). Its one caller is the strata engine's install
        (engines/strata); the plan keeps it here with the other download pieces."""
        ctx = self._ctx
        target = Path(f"{model_dir}/{name}")
        if ctx.files.is_symlink(target) and not ctx.files.exists(target):
            ctx.cmd.run(["rm", "-f", str(target)])
        if ctx.files.exists(target):
            return
        if not ctx.settings.dry_run:
            ctx.files.mkdir(target.parent)
        for sibling in siblings:
            if str(sibling) == str(model_dir) or ctx.files.is_symlink(Path(f"{sibling}/{name}")):
                continue
            if self.verified(sibling, name, sha256, size):
                ctx.console.say(f"Linking {name} from {sibling.name} (the same file)")
                ctx.cmd.run(["ln", "-s", sibling_link(sibling, name), str(target)])
                return
        repo, revision = split_source(source)
        if resume:
            ctx.console.say(
                f"Downloading {name} ({size // 1_000_000_000} GB) from {repo} at {revision}, over HTTP (resumable)"
            )
            self._resumable(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", target, size, name)
            return
        ctx.console.say(f"Downloading {name} from {repo} at {revision}")
        self.hf_fetch(repo, model_dir, files=[name], revision=revision)

    # ---------------------------------------------------------------- pinned release tarballs

    def release(self, url: str, sha256: str, dest_dir: Path, *, expect: Path, name: str, version: str) -> None:
        """tf_install's and vg_install's download (after the engine's own "already installed", `need` and
        "Installing" steps): the tarball (the last part of `url`) into `dest_dir`, checked against its pinned
        `sha256` (deleted when it does not match), unpacked there, and `expect` must then be executable. Under dry
        run: `run mkdir`, `run curl`, then the check and the unpack described (spark-llm.sh 859, 929). The messages
        name `name` (`<name> download failed (<url>)`) and `name` and `version`."""
        ctx = self._ctx
        tarball = f"{dest_dir}/{url.rsplit('/', 1)[-1]}"
        if ctx.settings.dry_run:
            ctx.cmd.run(["mkdir", "-p", str(dest_dir)])
            self.fetch(url, Path(tarball))
            ctx.cmd.describe(f"check sha256 of {tarball} is {sha256}")
            ctx.cmd.describe(f"tar -xzf {tarball} -C {dest_dir}")
            return
        ctx.files.mkdir(dest_dir)
        if not self.fetch(url, Path(tarball)):
            raise SparkLlmError(f"{name} download failed ({url})")
        if not self.pin_matches(dest_dir, Path(tarball).name, sha256):
            ctx.files.remove(Path(tarball))
            raise SparkLlmError(f"{name} {version} tarball does not match the pinned SHA-256 ({sha256}); deleted it")
        if ctx.cmd.run(["tar", "-xzf", tarball, "-C", str(dest_dir)], check=False) != 0:
            raise SparkLlmError(f"could not unpack {tarball}")
        if not ctx.files.is_executable(expect):
            raise SparkLlmError(f"the {name} {version} tarball has no {expect}")

    # ---------------------------------------------------------------- disk preflight

    def preflight(self, spec: EngineSpec | None, need_gb: int = DEFAULT_NEED_GB) -> None:
        """preflight, before an install: Docker for a Docker engine (or when no engine is named), the state folders
        (make_dirs), then the free space `df -BG --output=avail` gives for the state folder, or under dry run, which
        makes nothing, for its nearest existing parent: the digits of df's last line (`| tail -1 | tr -dc 0-9`) must
        be at least `need_gb`, else `need ~<need_gb> GB free in <state folder> (have <free or ?> GB)`. df's stderr
        stays on the terminal, as it does in the oracle; a failing df ends the run with its own status (CommandFailed,
        its message already shown), as pipefail and set -e do."""
        ctx = self._ctx
        if spec is None or spec.kind == "docker":
            Containers(ctx).need_docker()
        make_dirs(ctx)
        folder = ctx.paths.home
        while not ctx.files.is_dir(folder):
            folder = folder.parent
        argv = ["df", "-BG", "--output=avail", str(folder)]
        answer = ctx.cmd.query(argv, show_stderr=True)  # the pipe reads only its stdout
        if answer.returncode != 0:
            raise CommandFailed(argv, answer.returncode, "", shown=True)
        lines = answer.stdout.split("\n")
        if answer.stdout.endswith("\n"):
            lines.pop()
        free = "".join(char for char in (lines[-1] if answer.stdout else "") if char in string.digits)
        if int(free or "0") < need_gb:
            raise SparkLlmError(f"need ~{need_gb} GB free in {ctx.paths.home} (have {free or '?'} GB)")
