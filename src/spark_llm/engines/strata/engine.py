"""Strata v0.2.13 with its DeepSeek engine, natively (spark-llm.sh ST_* 80-86, the CTX check 1524-1527, st_shared to
st_start 545-776, ST_MARK 784, missing_for 1322-1327, wait_ready 1430, stop_all 1475, write_active 1585-1588, status
1635 and 1641; engine map 1.2).

The last release of the Strata project that runs DeepSeek-V4.1-Flash, from a checkout of its tag: its server, its
pack tool and the signed engine package published with it (strata-dsv41). An install fetches the pinned files one by
one, links a shard the set beside it already holds, hashes each once (the verified cache), installs the engine package
by its SHA-256 and Strata's own installer (its signed manifest), and packs the set. Every start has Strata's own
interpreter write the run config, checking every file of the engine package against its manifest.

What a set needs comes from its build (engine map P11, P12, G12): its pinned files and the shared ones (each `SHA-256
size name`), where a file is downloaded from when not from the build's repo, the shared folder, the Engram, metadata
and drafter files the pack reads, and the run config's arch; the sets beside it are the folders beside the build's own
(`models/<the folder of the build's folder>/*/`). No model id is here."""

import json
from dataclasses import dataclass
from pathlib import Path

from spark_llm.core.downloads import Downloads
from spark_llm.core.engine import Engine, Identity, Launch, NativeServer, Prepared, check_max_ctx
from spark_llm.core.pythons import make_venv, need_python3
from spark_llm.core.serving import show_log_tail
from spark_llm.core.strata_server import RunConfigScript, launch_server, printed, read_json, stamp_says, write_stamp
from spark_llm.errors import EngineExited, SparkLlmError
from spark_llm.ports import has_content
from spark_llm.schema import Build

LABEL = "Strata"
ENGINE_PROGRAM = "DeepSeek"  # its engine program, as a dry run names it
LOG_TAIL = 40  # tail -40 of the server's log when it is gone
SERVER_LOG = "strata-server.log"
PACK_STAMP = ".spark-llm-pack"
PLATFORM = "linux-aarch64-cuda-cuda13"  # the engine package's build: strata-dsv41-<version>-<platform>.tar.gz
ENGINE_FOLDER = "engine-dsv41"  # where Strata's installer puts the engine, under the engine's folder
EXECUTABLE = "strata-dsv41"
PACKER = "tools/dsv41/pack_gguf.py"  # in the checkout
# setup's drafter settings for an ISTA-DAS set (its files do not carry them; without them it drafts deep less often)
DRAFTER_ARGS = ["--dspark-noise-token", "128799", "--dspark-markov-rank", "256"]
EXPERT_PROFILE = "data/dsv41/profile-2.00.bin"  # in the checkout: the experts the 2.00 bpw sets route to most
PACKED_PROFILE = "expert-profile.bin"  # its copy in the pack
ARCH = "@ARCH@"  # where the build's arch goes in the run config's script

# The run config of a set, written (or printed, for a dry run) by Strata's own interpreter from its checkout: st_json's
# here-document, byte for byte once the build's arch is in it (tests/unit/test_engine_strata compares it with the
# oracle's); the model's id is the build's (engine map G12). It is the engine's input, never imported or run by the
# package itself.
RUN_CONFIG_SCRIPT = r"""import json, sys
from pathlib import Path
mode, cfg, exe, pack, ctx, name, log, port, src = sys.argv[1:]
sys.path.insert(0, src)
from strata_control import dsv41_engine, engine_component as ec
try:
    ec.verify(ec.read_manifest(Path(exe).parent), full=(mode == "write"))
except Exception as exc:
    sys.exit(f"the DeepSeek engine in {Path(exe).parent} does not match its package: {exc} (run --install again)")
conf = {"exe": exe,
        "args": ["--pack", pack, "--max-context", ctx, "--eos", "1", "--vision", "off", "--dspark", "auto", "--dspark-conf", "0.65",
                 "--prefill-chunk", "16384", "--experts", "6"],
        "env": {"DS4_ASYNC_T": "4"}, "cwd": src, "tokenizer": f"{pack}/tokenizer", "model_name": name, "arch": @ARCH@,
        "lib_dirs": dsv41_engine.lib_dirs(exe), "log": log, "port": int(port), "engine_ready_s": 3600}
text = json.dumps(conf, indent=1)
if mode == "write":
    Path(cfg).write_text(text + "\n", encoding="utf-8")
else:
    print(text)
"""  # noqa: E501 - the oracle's bytes, one line of them longer than this repository's lines

# Strata's installer of the engine package (st_engine_install's here-document, byte for byte): it checks the package's
# signature and every file in it, then unpacks it into the folder given.
INSTALL_SCRIPT = r"""import sys
from pathlib import Path
sys.path.insert(0, ".")
from strata_control import dsv41_engine
sys.exit(0 if dsv41_engine.install_package(Path(sys.argv[1]), sys.argv[2]) else 1)
"""


@dataclass(frozen=True)
class Pinned:
    """A pinned file (st_files): its SHA-256, its size in bytes, and its name relative to its folder."""

    sha256: str
    size: int
    name: str

    @classmethod
    def parse(cls, line: object) -> Pinned:
        sha256, size, name = str(line).split(" ", 2)
        return cls(sha256, int(size), name)

    def line(self) -> str:
        return f"{self.sha256} {self.size} {self.name}"


class Strata(Engine):
    """Strata v0.2.13 and its DeepSeek engine (pins: repo, tag, ref, engine_version, package_sha256, releases), one
    server on BIND:PORT."""

    # ---------------------------------------------------------------- its folders and files

    @property
    def folder(self) -> Path:
        """ST_DIR: the checkout, the engine package and its engine, and the run configs."""
        return self.path("folder")

    @property
    def source(self) -> Path:
        """ST_SRC: the checkout of the release."""
        return self.path("source")

    @property
    def python(self) -> Path:
        """st_py: the interpreter of Strata's environment."""
        return self.source / ".venv" / "bin" / "python"

    @property
    def version(self) -> str:
        return self.spec.pins["engine_version"]

    @property
    def package(self) -> str:
        """ST_PKG: the release's signed engine package."""
        return f"strata-dsv41-{self.version}-{PLATFORM}.tar.gz"

    @property
    def package_url(self) -> str:
        return f"{self.spec.pins['releases']}/{self.spec.pins['tag']}/{self.package}"

    @property
    def engine_dir(self) -> Path:
        return self.folder / ENGINE_FOLDER

    @property
    def exe(self) -> Path:
        """st_exe: the engine, where Strata's installer puts it."""
        return self.engine_dir / f"{self.version}-{PLATFORM}" / EXECUTABLE

    def pinned_files(self, build: Build) -> list[Pinned]:
        """st_files <model>: the set's own files."""
        return [Pinned.parse(line) for line in self._list(build, "files")]

    def shared_files(self, build: Build) -> list[Pinned]:
        """st_files shared: the files every set reads."""
        return [Pinned.parse(line) for line in self._list(build, "shared_files")]

    def _list(self, build: Build, option: str) -> list[object]:
        value = build.options[option]
        assert isinstance(value, list)  # the option's declared type (engine.toml), checked when the registry loads
        return list(value)

    def shared_dir(self, build: Build) -> Path:
        """st_shared: the shared files' folder, under models/."""
        return self.ctx.paths.models / str(build.options["shared_folder"])

    def sets_root(self, build: Build) -> Path:
        """The folder of the sets: the one that holds the build's own folder (and the shared folder)."""
        return self.ctx.paths.models / Path(build.folder).parent

    def sets(self, build: Build) -> list[Path]:
        """`"$BASE"/models/<sets>/*/`: every folder (or link to one) in the sets' folder, in the shell's order."""
        files = self.ctx.files
        return [path for path in files.glob(self.sets_root(build), "*") if files.is_dir(path)]

    def source_of(self, build: Build, name: str) -> str:
        """st_source: the `repo@revision` the file is downloaded from, the build's own unless its file_sources say."""
        sources = build.options["file_sources"]
        assert isinstance(sources, dict)
        own = f"{build.repo}@{build.revision}" if build.revision else build.repo
        return str(sources.get(name, own))

    def pack_dir(self, build: Build) -> Path:
        """st_pack_dir: the set's pack, in its folder."""
        return self.model_dir(build) / "pack"

    def pack_want(self, build: Build) -> str:
        """st_pack_want: `strata <ref>`, then the set's files and the shared files, one line each."""
        lines = [f"strata {self.spec.pins['ref']}"]
        lines += [pinned.line() for pinned in [*self.pinned_files(build), *self.shared_files(build)]]
        return "\n".join(lines) + "\n"

    def pack_ok(self, build: Build) -> bool:
        """st_pack_ok: the pack's stamp says what it wants."""
        return stamp_says(self.ctx.files, self.pack_dir(build) / PACK_STAMP, self.pack_want(build))

    def config_path(self, build: Build) -> Path:
        """The run config a start writes, `$ST_DIR/spark-llm-<model>.json`, which ST_MARK finds in the server's argv."""
        return self.folder / f"spark-llm-{build.model}.json"

    def identity(self) -> Identity:
        """Its PID file, and ST_MARK: the run configs' folder and prefix (`$ST_DIR/spark-llm-`)."""
        return Identity(self.path("pid_file"), f"{self.folder}/spark-llm-", LABEL)

    def run_config_script(self, build: Build) -> RunConfigScript:
        script = RUN_CONFIG_SCRIPT.replace(ARCH, json.dumps(str(build.options["arch"])))
        return RunConfigScript(self.ctx, python=self.python, folder=self.source, script=script, label=LABEL,
                               engine=ENGINE_PROGRAM)  # fmt: skip

    def run_config_args(self, build: Build, context: str) -> list[str]:
        """st_json's arguments after its mode and config path: the engine, the pack, CTX, the served name, the
        engine's log, PORT and the checkout."""
        log = self.ctx.paths.logs / f"strata-{build.model}.log"
        return [str(self.exe), str(self.pack_dir(build)), context, build.served, str(log), self.ctx.settings.port,
                str(self.source)]  # fmt: skip

    # ---------------------------------------------------------------- the contract

    def context(self, build: Build) -> str:
        """start_model 1524-1527: CTX, or the model's native window (default_ctx) when CTX is not set; a whole number
        of at most max_ctx, or `CTX=<CTX>: DeepSeek-V4.1-Flash reads at most <max> tokens`. The value every later
        reader gets (the preview, the run config, the Starting line, .active.json)."""
        settings = self.ctx.settings
        limit = self.spec.max_ctx or 0
        context = settings.ctx if settings.ctx_asked or self.spec.default_ctx is None else str(self.spec.default_ctx)
        check_max_ctx(context, limit, f"CTX={context}: DeepSeek-V4.1-Flash reads at most {limit} tokens")
        return context

    def need_gb(self, build: Build) -> int:
        """st_need_gb: the bytes of each of the set's files whose size is found neither in its folder nor in any
        folder of the sets (`stat -L`: through a link, any file of that size), plus each shared file not in the shared
        folder at its size, in whole GB, plus 5 for Strata and its engine. It reads the disk in every mode."""
        missing = 0
        for pinned in self.pinned_files(build):
            places = [Path(f"{self.model_dir(build)}/{pinned.name}")]
            places += self.ctx.files.glob(self.sets_root(build), f"*/{pinned.name}")
            if not any(self._has_size(place, pinned.size) for place in places):
                missing += pinned.size
        for pinned in self.shared_files(build):
            if not self._has_size(Path(f"{self.shared_dir(build)}/{pinned.name}"), pinned.size):
                missing += pinned.size
        return missing // 1_000_000_000 + 5

    def _has_size(self, path: Path, size: int) -> bool:
        """`[ "$(stat -L -c %s -- <path> 2>/dev/null)" = <size> ]`: a file, through any link, of that size (stat also
        sizes a folder, never at a pinned file's size)."""
        return self.ctx.files.is_file(path) and self.ctx.files.size(path) == size

    def download(self, build: Build) -> None:
        """Nothing: install_model skips the download for Strata (287); its install fetches each pinned file after the
        checkout, the environment and the engine package (engine map G9)."""

    def missing(self, build: Build) -> list[str]:
        """missing_for 1322-1327: each pinned file the verified cache does not vouch for (nothing hashed), then
        Strata's environment, the engine and the pack."""
        files, downloads = self.ctx.files, Downloads(self.ctx)
        found = [
            f"{pinned.name} (downloaded and checked)"
            for folder, pinned in self._all_pinned(build)
            if not downloads.verified(folder, pinned.name, pinned.sha256, pinned.size)
        ]
        if not files.is_executable(self.python):
            found.append(f"Strata {self.spec.pins['tag']} and its Python environment ({self.source})")
        if not files.is_executable(self.exe):
            found.append(f"Strata's DeepSeek engine {self.version}")
        if not self.pack_ok(build):
            found.append(f"the Strata pack of {build.model} ({self.pack_dir(build)})")
        return found

    def _all_pinned(self, build: Build) -> list[tuple[Path, Pinned]]:
        """The set's files in its folder, then the shared files in theirs (missing_for's order)."""
        own = [(self.model_dir(build), pinned) for pinned in self.pinned_files(build)]
        return own + [(self.shared_dir(build), pinned) for pinned in self.shared_files(build)]

    def install(self, build: Build) -> None:
        """st_install: git, curl, sha256sum and python3; the checkout of the tag (cloned when missing; refused when
        it is another commit); Strata's environment and its requirements; the engine package; each shared file, then
        each of the set's, linked or fetched; then each checked against its pin (the shared ones first); the pack."""
        ctx = self.ctx
        files, downloads = ctx.files, Downloads(ctx)
        downloads.need("git", "curl", "sha256sum")
        need_python3(ctx)
        tag, repo, ref, source = self.spec.pins["tag"], self.spec.pins["repo"], self.spec.pins["ref"], self.source
        if not files.is_dir(source / ".git"):
            ctx.console.say(f"Cloning Strata {tag} ({repo})")
            ctx.cmd.run(["git", "clone", "-q", "--depth", "1", "--branch", tag, repo, str(source)])
        if files.is_dir(source / ".git"):
            head = ctx.cmd.query(["git", "-C", str(source), "rev-parse", "HEAD"], show_stderr=True).stdout
            if head.rstrip("\n") != ref:
                raise SparkLlmError(f"{source} is not Strata {tag} ({ref}): move it aside and install again")
        if not files.is_executable(self.python):
            ctx.console.say("Creating Strata's Python environment")
            make_venv(ctx, source / ".venv")
        requirements = str(source / "requirements.txt")
        ctx.cmd.run([str(self.python), "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", requirements])
        self._install_engine()
        shared, own = self.shared_dir(build), self.model_dir(build)
        for pinned in self.shared_files(build):
            self._fetch(build, shared, pinned)
        for pinned in self.pinned_files(build):
            self._fetch(build, own, pinned)
        for pinned in self.shared_files(build):
            downloads.verify(shared, pinned.name, pinned.sha256, pinned.size)
        for pinned in self.pinned_files(build):
            downloads.verify(own, pinned.name, pinned.sha256, pinned.size)
        self._pack(build)

    def _fetch(self, build: Build, folder: Path, pinned: Pinned) -> None:
        """st_fetch: the file put in place unless it is there, linked from a set beside it that holds it, else
        downloaded from its source (the Engram by curl, resumable: it is above huggingface_hub's 50 GB limit)."""
        Downloads(self.ctx).link_or_fetch(
            folder, pinned.name, pinned.sha256, pinned.size, source=self.source_of(build, pinned.name),
            siblings=self.sets(build), resume=pinned.name == build.options["engram"],
        )  # fmt: skip

    def _install_engine(self) -> None:
        """st_engine_install: nothing when the engine is there; else the release's package (fetched unless there),
        checked against its pinned SHA-256 (deleted when it does not match), then Strata's own installer, which
        checks its signature and every file; then the engine must be there. Under --dry-run, the fetch and two
        descriptions (673-676)."""
        ctx = self.ctx
        files, downloads, version = ctx.files, Downloads(ctx), self.version
        if files.is_executable(self.exe):
            ctx.console.say(f"Strata's DeepSeek engine {version} already installed")
            return
        url, package, sha256 = self.package_url, self.folder / self.package, self.spec.pins["package_sha256"]
        ctx.console.say(
            f"Installing Strata's DeepSeek engine {version} (the release's signed package for linux-aarch64, CUDA 13)"
        )
        if ctx.settings.dry_run:
            downloads.fetch(url, package)
            ctx.cmd.describe(f"check sha256 of {package} is {sha256}")
            ctx.cmd.describe(f"strata_control.dsv41_engine.install_package -> {self.exe}")
            return
        files.mkdir(self.folder)
        if not has_content(files, package) and not downloads.fetch(url, package):
            raise SparkLlmError(f"the engine package download failed ({url})")
        if not downloads.pin_matches(self.folder, self.package, sha256):
            files.remove(package)
            raise SparkLlmError(f"{self.package} does not match the pinned SHA-256 ({sha256}); deleted it")
        installer = [str(self.python), "-B", "-", str(self.engine_dir), str(package)]
        if ctx.cmd.run(installer, cwd=self.source, input=INSTALL_SCRIPT, check=False) != 0:
            raise SparkLlmError("Strata's installer refused the engine package (see above)")
        if not files.is_executable(self.exe):
            raise SparkLlmError(f"the engine package installed no {self.exe}")

    def _pack(self, build: Build) -> None:
        """st_pack: nothing when the pack's stamp is current; else the pack made again with Strata's pack tool and
        the shipped expert profile; then (not under --dry-run) the engine must find every tensor of it (--pack-info,
        into its log), and the stamp is written last."""
        ctx = self.ctx
        pack, shared, source = self.pack_dir(build), self.shared_dir(build), self.source
        if self.pack_ok(build):
            ctx.console.say(f"Strata pack of {build.model} is up to date ({pack})")
            return
        ctx.console.say(f"Packing {build.model} for Strata's DeepSeek engine ({PACKER}, a few seconds)")
        ctx.cmd.run(["rm", "-rf", str(pack)])
        reads = [f"{shared}/{build.options[option]}" for option in ("engram", "engram_meta", "dspark")]
        ctx.cmd.run([
            "env", "-C", str(source), str(self.python), PACKER, "--model", str(self.model_dir(build)),
            "--shards", *(pinned.name for pinned in self.pinned_files(build)),
            "--engram", reads[0], "--engram-meta", reads[1], "--dspark-gguf", reads[2], *DRAFTER_ARGS,
            "--out", str(pack),
        ])  # fmt: skip
        ctx.cmd.run(["cp", str(source / EXPERT_PROFILE), str(pack / PACKED_PROFILE)])
        if ctx.settings.dry_run:
            return
        info = ctx.paths.logs / f"strata-pack-info-{build.model}.log"
        argv = ["env", f"LD_LIBRARY_PATH={self.exe.parent}", str(self.exe), "--pack-info", "--pack", str(pack)]
        status = ctx.cmd.run(argv, log=info, check=False)
        said = ctx.files.read_bytes(info)  # the log the run made (`>"$info" 2>&1`)
        if status != 0 or b"all present" not in said or b"MISSING" in said:  # grep -q, grep -q
            raise SparkLlmError(f"the engine finds the pack of {build.model} incomplete: see {info}")
        write_stamp(ctx.files, pack / PACK_STAMP, self.pack_want(build))

    def prepare(self, build: Build, prepared: Prepared) -> Prepared:
        """st_config, a real start's step before anything is stopped: Strata's own interpreter writes the run config
        at every start, after checking every file of the engine package against its signed manifest; its path
        returned."""
        config = self.config_path(build)
        self.run_config_script(build).write(build.model, config, self.run_config_args(build, prepared.context))
        return Prepared(prepared.context, prepared.model_args, config)

    def preview(self, build: Build, prepared: Prepared) -> None:
        """st_start's dry branch: the start it would make, then the run config Strata's interpreter would write
        (checking the engine package by sizes only), or why there is none to show."""
        ctx = self.ctx
        settings, tag = ctx.settings, self.spec.pins["tag"]
        where = f"{settings.bind}:{settings.port}"
        ctx.console.say(f"(dry run: would start {build.model} on Strata {tag}'s DeepSeek engine on {where}, "
                        f"{prepared.context} ctx)")  # fmt: skip
        installed = ctx.files.is_executable(self.python) and ctx.files.is_executable(self.exe)
        self.run_config_script(build).preview(self.run_config_args(build, prepared.context),
                                              config=self.config_path(build), installed=installed,
                                              installed_under=self.folder)  # fmt: skip

    def launch(self, build: Build, prepared: Prepared) -> Launch:
        """st_start: the Starting line, then serve/server.py from the checkout with the run config prepare wrote, the
        key in its environment."""
        ctx = self.ctx
        tag = self.spec.pins["tag"]
        ctx.console.say(
            f"Starting {build.title} on Strata {tag}'s DeepSeek engine {self.version} (DSpark drafter, "
            f"{prepared.context} ctx)"
        )
        config = prepared.config if prepared.config is not None else self.config_path(build)
        launch_server(ctx, self.identity(), folder=self.source, config=config, log=ctx.paths.logs / SERVER_LOG,
                      install_hint=build.model)  # fmt: skip
        return Launch()

    def check_alive(self, build: Build, launch: Launch) -> None:
        """The server gone: the server log's tail, then the error (nothing else is left to stop)."""
        if not NativeServer(self.ctx, self.identity()).alive():
            log = self.ctx.paths.logs / SERVER_LOG
            raise EngineExited(f"{LABEL} exited", lambda: show_log_tail(self.ctx, log, LOG_TAIL))

    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        """write_active's strata keys: the release's repo, ref and the checkout's head, the engine's version and
        package SHA-256, the set's first file and its last file's SHA-256, then the run config's args and env as
        st_cfg_get prints them."""
        pins = self.spec.pins
        head = self.ctx.cmd.query(["git", "-C", str(self.source), "rev-parse", "HEAD"]).stdout.rstrip("\n")
        files = self.pinned_files(build)
        config = self.config_path(build)
        return {
            "strata_repo": pins["repo"],
            "strata_ref": pins["ref"],
            "strata_head": head,
            "engine_version": self.version,
            "engine_sha256": pins["package_sha256"],
            "gguf": files[0].name if files else "",
            "shard4_sha256": files[-1].sha256 if files else "",
            "engine_args": self.config_entry(config, "args"),
            "engine_env": self.config_entry(config, "env"),
        }

    def config_entry(self, config: Path, key: str) -> str:
        """st_cfg_get: the run config's `key` on one line, as the oracle's python3 prints it (a list joined with
        spaces, a table as `NAME=VALUE` words), read as it reads the file (read_json); "" on any error (`2>/dev/null
        || true`), and as `$(...)` keeps it (printed)."""
        try:
            value = read_json(self.ctx.files, config).get(key)  # type: ignore[attr-defined]
            if isinstance(value, list):
                text = " ".join(value)
            else:
                text = " ".join(f"{name}={each}" for name, each in (value or {}).items())
        except Exception:  # the oracle's `2>/dev/null || true`: nothing on any error
            return ""
        return printed(text)

    def stop(self) -> None:
        """native_stop of its server."""
        NativeServer(self.ctx, self.identity()).stop()

    def status_lines(self) -> list[str]:
        return [NativeServer(self.ctx, self.identity()).status_line()]

    def owned_dirs(self) -> list[Path]:
        """status's du: ST_DIR (its sets and packs are under models/, removed with it by cleanup weights)."""
        return [self.folder]

    def identities(self) -> list[Identity]:
        return [self.identity()]


ENGINE = Strata
"""The Strata engine (engine.toml, engine.py)."""
