"""PolyStrata, natively (spark-llm.sh: PS_* 55-70, ps_kind 311, ps_install 313-333, ps_build_poly 335-351, ps_py to
ps_projection 365-379, ps_strata_install 381-413, ps_set_name and ps_engine_env 416-421, ps_strata_json 436-479,
ps_engine_version 481-488, ps_strata_config, ps_config and ps_poly_config 490-522, ps_start 524-542, PS_MARK 784,
missing_for 1310-1321, check_options 1359-1363, wait_ready 1429, stop_all 1474, write_active 1580-1584, status 1635;
engine map 1.1).

One engine, two engine programs behind the same server (`serve/server.py --engine strata`), key, PID file and stop;
each build names its program in the option engine_program (ps_kind):
  poly    strata-poly, built here from the pinned checkout for the GB10 (sm_121); its run config is written here
          (ps_poly_config), with the tokenizer exported into the build's pack folder first
  strata  the Strata project's engine from PolyStrata's signed update feed, with PolyStrata's tuned DFlash2 drafter
          and the build's pack; PolyStrata's own interpreter writes its run config at every start, resolving the
          engine against its signed manifest in full (ps_strata_json)
What a model needs comes from its build (engine map P4-P10, 4.2): the pack options, the shard of the PLE table, the
set name, the engine's variables, the drafter and the model it was tuned for, and the refusal projection, whose build
is the only one
PS_REFUSAL_PROJECTION=on may start (check_settings)."""

import json
from dataclasses import dataclass
from pathlib import Path

from spark_llm.core.checkouts import checkout_head
from spark_llm.core.downloads import Downloads
from spark_llm.core.engine import Identity, Launch, NativeServer, Prepared, SingleNativeServer
from spark_llm.core.gguf import first_gguf, gguf_shards, missing_shards
from spark_llm.core.pythons import make_venv, need_python3
from spark_llm.core.strata_server import RunConfigScript, launch_server, printed, read_json, stamp_says, write_stamp
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError
from spark_llm.ports import Quiet, has_content
from spark_llm.schema import Build

LABEL = "PolyStrata"
SERVER_LOG = "polystrata-server.log"
BUILD_LOG = "polystrata-build.log"
BUILD_DIR = "build-poly-spark"  # strata-poly's build tree, in the checkout
TOOLKIT_NVCC = Path("/usr/local/cuda/bin/nvcc")  # the CUDA toolkit's own, before the one on PATH
PACK_STAMP = ".spark-llm-pack"
NINJA_PACKAGE = "ninja"  # installed into its venv from PyPI, at tools.toml's version of this name
NO_SHARD = "<first GGUF shard>"  # ps_strata_json's stand-in for a shard that is not downloaded yet
# what a build of the Strata engine carries
STRATA_NEEDS = ("set_name", "ple_shard", "drafter_set", "drafter_file", "drafter_title")
# strata-poly's run config options (added after v1.0.0, Task 32), which a build of the Strata engine may not carry
POLY_RUN_CONFIG = ("arch", "expert_profile")
PACK_PROFILE = "expert-profile.txt"  # the pack's expert profile, which strata-poly reads and updates (--expert-profile)
TOKENIZER_PYTHONPATH = "../engine/third_party/strata-gguf-py"  # tools/strata_tokenizer.py's reader, from terminal/
# cmake's configure of strata-poly for the GB10 (ps_build_poly 343-345), without the compiler, which comes last
CONFIGURE = [
    "cmake", "-G", "Ninja", "-S", "engine", "-B", BUILD_DIR, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CCACHE=OFF",
    "-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_PORTABLE=OFF",
    "-DCMAKE_CUDA_ARCHITECTURES=121-real;121-virtual",
]  # fmt: skip
BUILD = ["cmake", "--build", BUILD_DIR, "--target", "strata-poly", "-j", "16"]

# The run config of a build of the Strata engine, written (or printed, for a dry run) by PolyStrata's own interpreter
# from its terminal/ folder: ps_strata_json's here-document, byte for byte (tests/unit/test_engine_polystrata compares
# it with the oracle's). It is the engine's input, never imported or run by the package itself.
RUN_CONFIG_SCRIPT = r"""import json, site, sys
from pathlib import Path
mode, cfg, terminal, store, data, shard1, ple, pack, ctx, name, alias, log, esp, envs = sys.argv[1:]
sys.path.insert(0, terminal)
from strata_control import drafting, engine_component as ec
try:   # the installed engine package; a start checks every file against the package's manifest
    eng = ec.resolve(Path(store), backend="cuda", full=(mode == "write"))
except Exception as exc:
    sys.exit(f"no usable Strata engine in {store}: {exc} (run --install again)")
drafter = drafting.tuned_path(data)
if mode == "write" and not drafting.tuned_ok(data):   # the pinned size and SHA-256
    sys.exit(f"the DFlash2 drafter {drafter} is missing or not the pinned file (run --install again)")
lib_dirs = []
for sp in site.getsitepackages():
    nv = Path(sp) / "nvidia"
    for hit in sorted(nv.rglob("libcublas.so.13*")) if nv.is_dir() else []:
        if str(hit.parent) not in lib_dirs:
            lib_dirs.append(str(hit.parent))
args = ["--pack", pack, "--native", shard1, "--ple-gguf", ple,
        "--expert-profile", f"{terminal}/data/expert-profile.bin", "--expert-cache", "auto",
        "--prefill", "auto:32768", "--max-context", ctx, "--kv", "int8", "--mmap-experts", "--ple-io", "ram"]
if int(ctx) >= 65536:
    args += ["--kv-resident", "32768"]
if esp:   # strata_control/setup_config.py: the package's profile, llama.cpp's flags
    args += ["--control-vector-scaled", f"{esp}:1.0", "--control-vector-layer-range", "4", "44",
             "--cvec-mode", "project", "--cvec-dir", "per-layer"]
conf = {"exe": str(eng.exe), "args": args, "user_args": ["--draft-model", str(drafter)], "cwd": terminal,
        "tokenizer": f"{pack}/tokenizer", "model_name": name, "aliases": [alias], "log": log, "lib_dirs": lib_dirs}
if envs:   # serve/server.py passes these to the engine
    conf["env"] = dict(p.split("=", 1) for p in envs.split())
text = json.dumps(conf, indent=1)
if mode == "write":
    Path(cfg).write_text(text + "\n", encoding="utf-8")
else:
    print(text)
"""


@dataclass(frozen=True)
class StrataBuild:
    """What a build of the Strata engine carries beyond its program (Task 5 fix report, concern 2)."""

    set_name: str  # PolyStrata's name for the model's set (the run config's model_name)
    ple_shard: str  # "first" or "last": the shard that holds the PLE table (--ple-gguf)
    drafter_set: str  # the set whose tuned DFlash2 drafter `strata drafting fetch` installs
    drafter_file: str  # where it lands, under the data folder
    drafter_title: str  # the model it was tuned for, as the install names it


class PolyStrata(SingleNativeServer):
    """PolyStrata (pins: cuda_wheels; settings: PS_REPO, PS_REF, PS_REFUSAL_PROJECTION), one server on BIND:PORT."""

    # ---------------------------------------------------------------- its folders and files

    @property
    def folder(self) -> Path:
        """PS_DIR's counterpart: the package's own checkout of PS_REF, with PolyStrata's environment, the strata-poly
        build and the engine store in it. The Bash tool's checkout (polystrata/) is never written: an install at
        another commit would move it (differences.toml, polystrata-checkout)."""
        return self.path("folder")

    @property
    def data(self) -> Path:
        """PS_DATA: packs, run configs and the drafter."""
        return self.path("data")

    @property
    def store(self) -> Path:
        """PS_STORE: where `strata update --no-control` installs the Strata engine."""
        return self.path("engine_store")

    @property
    def terminal(self) -> Path:
        """PolyStrata's own folder in the checkout, where its CLI, server and environment are."""
        return self.folder / "terminal"

    @property
    def python(self) -> Path:
        """ps_py: the interpreter of PolyStrata's environment."""
        return self.terminal / ".venv" / "bin" / "python"

    @property
    def pip(self) -> Path:
        return self.terminal / ".venv" / "bin" / "pip"

    @property
    def poly_binary(self) -> Path:
        return self.folder / BUILD_DIR / "strata-poly"

    def repo(self) -> str:
        return self.setting("PS_REPO")

    def ref(self) -> str:
        return self.setting("PS_REF")

    def model_log(self, build: Build) -> Path:
        """The engine's own log, a field of the run config: logs/polystrata-<model>.log."""
        return self.ctx.paths.logs / f"polystrata-{build.model}.log"

    def pack_dir(self, build: Build) -> Path:
        """ps_pack_dir: the build's pack (and, for strata-poly, its tokenizer and expert profile)."""
        return self.data / "packs" / build.model

    def config_path(self, build: Build) -> Path:
        """The run config a start writes, `$PS_DATA/strata-<model>.json`, which PS_MARK finds in the server's argv."""
        return self.data / f"strata-{build.model}.json"

    def identity(self) -> Identity:
        """Its PID file, and PS_MARK: the run configs' folder and prefix (`$PS_DATA/strata-`)."""
        return Identity(self.path("pid_file"), f"{self.data}/strata-", LABEL)

    def log(self, build: Build) -> Path:
        """The server's log, the same for every build: logs/polystrata-server.log."""
        return self.ctx.paths.logs / SERVER_LOG

    # ---------------------------------------------------------------- what a build needs

    def is_strata(self, build: Build) -> bool:
        """ps_kind: the build runs the Strata engine (engine_program strata), else strata-poly."""
        return build.options["engine_program"] == "strata"

    def strata(self, build: Build) -> StrataBuild:
        """The options of a build of the Strata engine; SparkLlmError when it lacks one (the schema cannot require
        them for one program only, so every hook that starts work on such a build asks here first)."""
        lacking = [name for name in STRATA_NEEDS if not isinstance(build.options.get(name), str)]
        if lacking:
            options = f"option {lacking[0]}" if len(lacking) == 1 else f"options {', '.join(lacking)}"
            needed = f"{', '.join(STRATA_NEEDS[:-1])} and {STRATA_NEEDS[-1]}"
            raise SparkLlmError(
                f"the {build.engine} build of {build.model} runs the Strata engine (engine_program strata) but lacks "
                f"the {options}: it needs {needed}"
            )
        values = [build.options[name] for name in STRATA_NEEDS]
        return StrataBuild(*(str(value) for value in values))

    def _check(self, build: Build) -> None:
        if self.is_strata(build):
            self.strata(build)
            if "ple_table" in build.options:
                raise SparkLlmError(
                    f"the {build.engine} build of {build.model} runs the Strata engine (engine_program strata), which "
                    "reads its PLE table from a shard (ple_shard): the option ple_table is strata-poly's"
                )
            for option in POLY_RUN_CONFIG:
                if option in build.options:
                    raise SparkLlmError(
                        f"the {build.engine} build of {build.model} runs the Strata engine (engine_program strata), "
                        f"whose run config PolyStrata writes: the option {option} is strata-poly's"
                    )

    def pack_args(self, build: Build) -> list[str]:
        """ps_pack_args: tools/iq_pack.py's options for the build's pack (none when it has no option pack_args)."""
        args = build.options.get("pack_args", [])
        assert isinstance(args, list)  # the option's declared type (engine.toml), checked when the registry loads
        return [str(arg) for arg in args]

    def engine_env(self, build: Build) -> str:
        """ps_engine_env: the engine's variables as `NAME=VALUE` words joined by spaces ("" when none)."""
        variables = build.options.get("engine_env", {})
        assert isinstance(variables, dict)
        return " ".join(f"{name}={value}" for name, value in variables.items())

    def drafter(self, build: Build) -> Path:
        """PS_DRAFTER: the tuned DFlash2 drafter, under the data folder."""
        return self.data / self.strata(build).drafter_file

    def _has_projection(self, build: Build) -> bool:
        return build.engine == self.name and "refusal_projection_file" in build.options

    def projection_on(self, build: Build) -> bool:
        """ps_projection: on for the build that has a refusal projection, when PS_REFUSAL_PROJECTION is on."""
        return self._has_projection(build) and self.setting("PS_REFUSAL_PROJECTION") == "on"

    def projection_file(self, build: Build) -> Path:
        """PS_PROJECTION_FILE: the build's projection, in the checkout."""
        return self.folder / str(build.options["refusal_projection_file"])

    def ple_table(self, build: Build) -> Path | None:
        """The GGUF in the build's folder that holds its PLE (n-gram) table in place of its split's last shard (the
        option ple_table, strata-poly's --ple-gguf), or None: the table is in the split, where strata-poly finds it."""
        table = build.options.get("ple_table")
        return None if table is None else self.model_dir(build) / str(table)

    def first(self, build: Build) -> Path | None:
        """first_gguf of the build's folder, never its PLE table (ple_table), which may sort first."""
        table = self.ple_table(build)
        return first_gguf(self.ctx.files, self.model_dir(build), but=() if table is None else (table,))

    def _missing_weights(self, build: Build, first: Path | None) -> list[str]:
        """missing_for's GGUF lines: the weights when there is no first shard, else each shard not there or empty
        (missing_shards); with a PLE table (ple_table), never the split's last shard, which strata-poly then reads
        the table in place of (its Shards, allow_missing_tail), and the table when it is not there or empty."""
        files = self.ctx.files
        table = self.ple_table(build)
        if first is None:
            found = [f"GGUF weights ({self.model_dir(build)})"]
        elif table is None:
            found = missing_shards(files, first)
        else:
            shards = gguf_shards(first)
            found = [f"GGUF shard {shard.name}" for shard in shards[: max(1, len(shards) - 1)]
                     if not has_content(files, shard)]  # fmt: skip
        if table is not None and not has_content(files, table):
            found.append(f"GGUF PLE table {build.options['ple_table']}")
        return found

    def ple_gguf(self, build: Build, shard: str) -> str:
        """ps_ple_gguf: the shard that holds the PLE table, the first one or (gguf_shards | tail -1) the last."""
        if self.strata(build).ple_shard == "first":
            return shard
        return str(gguf_shards(Path(shard))[-1]) if shard != NO_SHARD else shard

    def pack_want(self, build: Build, first: Path) -> str:
        """ps_pack_want: what the pack's stamp must say, the first shard's name and the pack options."""
        return f"{first.name} {' '.join(self.pack_args(build))}"

    def pack_ok(self, build: Build) -> bool:
        """ps_pack_ok: a first shard, and a pack whose stamp says what it wants."""
        first = self.first(build)
        return first is not None and stamp_says(
            self.ctx.files, self.pack_dir(build) / PACK_STAMP, self.pack_want(build, first)
        )

    def engine_installed(self) -> bool:
        """ps_engine_installed: `compgen -G "$PS_STORE/engine/*/strata"` (the start checks it in full)."""
        return bool(self.ctx.files.glob(self.store, "engine/*/strata"))

    def cuda_libs(self) -> bool:
        """ps_cuda_libs: cuBLAS 13 in PolyStrata's environment."""
        pattern = ".venv/lib/python3*/site-packages/nvidia/*/lib/libcublas.so.13*"
        return bool(self.ctx.files.glob(self.terminal, pattern))

    def program_text(self, build: Build) -> str:
        """`prog`, as the Starting line and the dry run name the program."""
        if not self.is_strata(build):
            return "strata-poly"
        return f"Strata engine + DFlash2, refusal projection {'on' if self.projection_on(build) else 'off'}"

    def run_config_script(self) -> RunConfigScript:
        return RunConfigScript(self.ctx, python=self.python, folder=self.terminal, script=RUN_CONFIG_SCRIPT,
                               label=LABEL, engine="Strata")  # fmt: skip

    def run_config_args(self, build: Build, context: str) -> list[str]:
        """ps_strata_json's arguments after its mode and config path: the folders, the shards (placeholders when none
        is downloaded), the pack, CTX, the set name, the served name, the engine's log, the projection when on, and
        the engine's variables."""
        first = self.first(build)
        shard = NO_SHARD if first is None else str(first)
        projection = str(self.projection_file(build)) if self.projection_on(build) else ""
        return [
            str(self.terminal), str(self.store), str(self.data), shard, self.ple_gguf(build, shard),
            str(self.pack_dir(build)), context, self.strata(build).set_name, build.served, str(self.model_log(build)),
            projection, self.engine_env(build),
        ]  # fmt: skip

    # ---------------------------------------------------------------- the contract

    def check_settings(self, target: Build) -> None:
        """check_options 1359-1363: PS_REFUSAL_PROJECTION on or off (its declared rule), and on only for a start of
        the build the projection was made for; the message names that build (the one with the option
        refusal_projection_file), so no model id lives here."""
        super().check_settings(target)
        if self.setting("PS_REFUSAL_PROJECTION") != "on" or self._has_projection(target):
            return
        carriers = [b for b in self.ctx.registry.builds() if self._has_projection(b)]
        names = " or ".join(f"{b.model} on {b.engine}" for b in carriers) or "no build"
        raise SparkLlmError(
            f"PS_REFUSAL_PROJECTION=on is for {names} only (the projection was made for the stock model)"
        )

    def context(self, build: Build) -> str:
        """CTX as given (PolyStrata has no limit); a build of the Strata engine without its options is refused here,
        a start's first step of the engine's."""
        self._check(build)
        return super().context(build)

    def need_gb(self, build: Build) -> int:
        """disk_gb; a build of the Strata engine without its options is refused here, an install's first step."""
        self._check(build)
        return super().need_gb(build)

    def missing(self, build: Build) -> list[str]:
        """missing_for 1310-1321: the GGUF and its shards; the Strata engine's builds the engine, the CUDA libraries,
        the drafter, the pack and (when on) the projection; strata-poly's the build; both PolyStrata's environment."""
        self._check(build)
        files = self.ctx.files
        found = self._missing_weights(build, self.first(build))
        if self.is_strata(build):
            if not self.engine_installed():
                found.append(f"the Strata engine ({self.store})")
            if not self.cuda_libs():
                found.append("the NVIDIA CUDA libraries in PolyStrata's Python environment")
            if not has_content(files, self.drafter(build)):
                found.append(f"the DFlash2 drafter ({self.drafter(build)})")
            if not self.pack_ok(build):
                found.append(f"the PolyStrata pack of {build.model} ({self.pack_dir(build)})")
            if self.projection_on(build) and not has_content(files, self.projection_file(build)):
                found.append(f"the refusal projection ({self.projection_file(build)})")
        elif not files.is_executable(self.poly_binary):
            found.append("the strata-poly build")
        if not files.is_executable(self.python):
            found.append("PolyStrata's Python environment")
        return found

    def install(self, build: Build) -> None:
        """ps_install: git; strata-poly also cmake and nvcc; python3; the checkout at PS_REF (cloned when missing,
        fetched, checked out); PolyStrata's environment and its requirements; then the program's own steps."""
        self._check(build)
        ctx = self.ctx
        downloads = Downloads(ctx)
        downloads.need("git")
        nvcc = ""
        if not self.is_strata(build):
            downloads.need("cmake")
            nvcc = self._nvcc()
        need_python3(ctx)
        folder = str(self.folder)
        if not ctx.files.is_dir(self.folder / ".git"):
            ctx.console.say(f"Cloning PolyStrata ({self.repo()})")
            ctx.cmd.run(["git", "clone", "-q", self.repo(), folder])
        ctx.cmd.run(["git", "-C", folder, "fetch", "-q", "origin", self.ref()], quiet=Quiet.STDERR, check=False)
        ctx.cmd.run(["git", "-C", folder, "checkout", "-q", self.ref()])
        if not ctx.files.is_executable(self.python):
            ctx.console.say("Creating PolyStrata's Python environment")
            make_venv(ctx, self.terminal / ".venv")
        requirements = str(self.terminal / "requirements.txt")
        ninja = ctx.registry.tools.get(NINJA_PACKAGE, "")  # pinned to the Spark's version; the oracle's floats
        ctx.cmd.run([str(self.pip), "install", "-q", "--disable-pip-version-check", "-r", requirements,
                     f"{NINJA_PACKAGE}=={ninja}" if ninja else NINJA_PACKAGE])  # fmt: skip
        if self.is_strata(build):
            self._install_strata(build)
        else:
            self._build_poly(nvcc)

    def _nvcc(self) -> str:
        """`nvcc=/usr/local/cuda/bin/nvcc; [ -x "$nvcc" ] || nvcc=$(command -v nvcc) || die ...`."""
        if self.ctx.files.is_executable(TOOLKIT_NVCC):
            return str(TOOLKIT_NVCC)
        found = self.ctx.cmd.which("nvcc")
        if found is None:
            raise SparkLlmError("the CUDA 13 toolkit (nvcc) is needed")
        return found

    def _build_poly(self, nvcc: str) -> None:
        """ps_build_poly: nothing under --dry-run; nothing when strata-poly is there and its stamp says PS_REF; else
        cmake's configure and build (once more when the first build fails: CUDA 13.0's ptxas now and then fails on a
        file it just wrote) from the checkout, into polystrata-build.log, with PolyStrata's environment and nvcc's
        folder first on PATH; then the stamp."""
        ctx = self.ctx
        if ctx.settings.dry_run:
            return
        ref = self.ref()
        stamp = self.folder / BUILD_DIR / ".built-from"
        if ctx.files.is_executable(self.poly_binary) and stamp_says(ctx.files, stamp, ref):
            ctx.console.say(f"strata-poly already built from {ref}")
            return
        ctx.console.say("Building strata-poly for sm_121 (about 10 minutes)")
        log = ctx.paths.logs / BUILD_LOG
        path = f"{self.terminal / '.venv' / 'bin'}:{Path(nvcc).parent}:{ctx.settings.env.get('PATH', '')}"
        env = Environment.inherit(ctx.settings.env).with_(PATH=path)
        configure = [*CONFIGURE, f"-DCMAKE_CUDA_COMPILER={nvcc}"]
        configured = ctx.cmd.run(configure, cwd=self.folder, env=env, log=log, check=False) == 0

        def build_once() -> bool:
            return ctx.cmd.run(BUILD, cwd=self.folder, env=env, log=log, append=True, check=False) == 0

        if not (configured and (build_once() or build_once())):  # ( configure && { build || build; } ) || die
            raise SparkLlmError(f"strata-poly build failed: see {log}")
        write_stamp(ctx.files, stamp, ref)

    def _install_strata(self, build: Build) -> None:
        """ps_strata_install: the CUDA wheels; the engine from PolyStrata's signed feed unless installed (refused while
        PolyStrata serves); the drafter unless there; the pack unless its stamp is current, from a complete download;
        each check of what a step made skipped under --dry-run, as the oracle skips it."""
        ctx = self.ctx
        dry_run = ctx.settings.dry_run
        python = str(self.python)
        wheels = self.spec.pins["cuda_wheels"].split()  # pinned requirements, word-split as $PS_CUDA_WHEELS is
        ctx.cmd.run([str(self.pip), "install", "-q", "--disable-pip-version-check", *wheels])
        if self.engine_installed():
            ctx.console.say(f"Strata engine already installed ({self.store})")
        else:
            if not dry_run and NativeServer(ctx, self.identity()).alive():
                raise SparkLlmError("PolyStrata is serving a model: run --stop first, then install again")
            ctx.console.say("Installing the Strata engine from PolyStrata's signed update feed (setup.py's own step)")
            self._cli(f"STRATA_COMPONENTS_DIR={self.store}", "STRATA_ENGINE_BACKEND=cuda", python, "strata.py",
                      "update", "--no-control", "--yes")  # fmt: skip
            if not dry_run and not self.engine_installed():
                raise SparkLlmError(f"PolyStrata's update installed no engine into {self.store} (see above)")
        drafter = self.drafter(build)
        if has_content(ctx.files, drafter):
            ctx.console.say(f"DFlash2 drafter already here ({drafter})")
        else:
            # the model it was tuned for comes from the build (drafter_title): no model name here (Task 19 review, F3)
            title = self.strata(build).drafter_title
            ctx.console.say(f"Fetching the DFlash2 drafter (PolyStrata's tuned one for {title})")
            ctx.cmd.run(["mkdir", "-p", str(self.data)])
            self._cli(python, "strata.py", "drafting", "fetch", "--data-dir", str(self.data), "--model",
                      self.strata(build).drafter_set)  # fmt: skip
            if not dry_run and not has_content(ctx.files, drafter):
                raise SparkLlmError(f"the drafter fetch did not produce {drafter} (see above)")
        first, pack, pack_args = self.first(build), self.pack_dir(build), self.pack_args(build)
        if self.pack_ok(build):
            ctx.console.say(f"PolyStrata pack of {build.model} is up to date ({pack})")
            return
        if not dry_run:
            if first is None:
                raise SparkLlmError(f"no GGUF under {self.model_dir(build)}")
            short = missing_shards(ctx.files, first)
            if short:
                raise SparkLlmError(f"the download of {build.model} is incomplete: {' '.join(short)}")
        shown = f"tools/iq_pack.py {' '.join(pack_args)}" if pack_args else "tools/iq_pack.py"
        ctx.console.say(f"Packing {build.model} for the Strata engine ({shown})")
        ctx.cmd.run(["rm", "-rf", str(pack)])
        shard = str(first) if first is not None else f"<first GGUF shard under {self.model_dir(build)}>"
        self._cli(python, "tools/iq_pack.py", "--gguf", shard, "--out", str(pack), *pack_args)
        if not dry_run and first is not None:
            write_stamp(ctx.files, pack / PACK_STAMP, self.pack_want(build, first))

    def _cli(self, *args: str) -> None:
        """ps_cli: PolyStrata's own CLI, from its folder, allowed to download (STRATA_NO_ACQUIRE would refuse it), with
        the caller's whole environment."""
        self.ctx.cmd.run(["env", "-C", str(self.terminal), "-u", "STRATA_NO_ACQUIRE", *args])

    def prepare(self, build: Build, prepared: Prepared) -> Prepared:
        """ps_config, a real start's step before anything is stopped: the run config of the build's program, written
        (the Strata engine's by PolyStrata's interpreter, at every start), its path returned."""
        self._check(build)
        first = self.first(build)
        if first is None:
            raise SparkLlmError(f"no GGUF under {self.model_dir(build)}")
        config = self.config_path(build)
        if self.is_strata(build):
            self.run_config_script().write(build.model, config, self.run_config_args(build, prepared.context))
        else:
            self._poly_config(build, first, config, prepared.context)
        return Prepared(prepared.context, prepared.model_args, config)

    def _poly_config(self, build: Build, first: Path, config: Path, context: str) -> None:
        """ps_poly_config: the pack folder; the tokenizer exported into it unless there (said on stderr, since the
        oracle's stdout there is the config's path; the exporter's stdout dropped, its stderr on the terminal); then
        strata-poly's run config, as the oracle's python3 writes it (`json.dump(..., indent=1)`, no newline at the
        end). No speculative-decoding flag: strata-poly drafts with the GGUF's own MTP head."""
        ctx = self.ctx
        pack = self.pack_dir(build)
        ctx.files.mkdir(pack)
        if not has_content(ctx.files, pack / "tokenizer" / "vocab.json"):
            ctx.console.say_err(f"Exporting {build.model}'s tokenizer for PolyStrata")
            argv = [".venv/bin/python", "tools/strata_tokenizer.py", "--gguf", str(first), "--out", str(pack)]
            env = Environment.inherit(ctx.settings.env).with_(PYTHONPATH=TOKENIZER_PYTHONPATH)
            # a program that writes (the pack's tokenizer), so a run: `>/dev/null || die` (review of Task 19, F1)
            if ctx.cmd.run(argv, cwd=self.terminal, env=env, quiet=Quiet.STDOUT, check=False) != 0:
                raise SparkLlmError("tokenizer export failed")
        profile = pack / PACK_PROFILE
        shipped = build.options.get("expert_profile")
        if isinstance(shipped, str) and not ctx.files.exists(profile):  # prepare_expert_profile: seeded once
            ctx.cmd.run(["cp", str(self.terminal / "data" / shipped), str(profile)])
        table = self.ple_table(build)
        arch = build.options.get("arch")
        run_config = {
            "exe": f"{self.folder}/{BUILD_DIR}/strata-poly",
            "args": ["--model", str(first), *([] if table is None else ["--ple-gguf", str(table)]), "--max-context",
                     context, "--expert-profile", str(profile), "--prompt-batch", "2048"],
            "cwd": f"{self.folder}/terminal",
            "tokenizer": f"{pack}/tokenizer",
            "model_name": build.served,
            **({} if arch is None else {"arch": arch}),
            "log": str(self.model_log(build)),
        }  # fmt: skip
        ctx.files.write_text(config, json.dumps(run_config, indent=1))

    def preview(self, build: Build, prepared: Prepared) -> None:
        """ps_start's dry branch: the start it would make; a build of the Strata engine also says its program, then
        the run config PolyStrata's interpreter would write (resolving the engine by sizes only), or why there is
        none to show."""
        self._check(build)
        ctx = self.ctx
        settings = ctx.settings
        ctx.console.say(f"(dry run: would start PolyStrata for {build.model} on {settings.bind}:{settings.port})")
        if not self.is_strata(build):
            return
        ctx.console.say(f"(dry run: on the {self.program_text(build)})")
        installed = ctx.files.is_executable(self.python) and self.engine_installed()
        self.run_config_script().preview(self.run_config_args(build, prepared.context), config=self.config_path(build),
                                         installed=installed, installed_under=self.folder)  # fmt: skip

    def launch(self, build: Build, prepared: Prepared) -> Launch:
        """ps_start: the Starting line, then serve/server.py from the terminal folder with the run config prepare
        wrote, the key in its environment."""
        self._check(build)
        ctx = self.ctx
        ctx.console.say(f"Starting {build.title} on PolyStrata ({self.program_text(build)}, {prepared.context} ctx)")
        config = prepared.config if prepared.config is not None else self.config_path(build)
        launch_server(ctx, self.identity(), folder=self.terminal, config=config, log=self.log(build),
                      install_hint=f"{build.model} --engine {self.name}")  # fmt: skip
        return Launch()

    def run_config(self, build: Build, prepared: Prepared, launch: Launch) -> dict[str, str]:
        """write_active's polystrata keys: the checkout's repo, ref and head, the first shard; a build of the Strata
        engine adds the engine's version, the drafter, the pack options, the engine's variables and the projection."""
        first = self.first(build)
        head = checkout_head(self.ctx, self.folder)
        config = {"ps_repo": self.repo(), "ps_ref": self.ref(), "ps_head": head, "gguf": first.name if first else ""}
        if self.is_strata(build):
            config |= {
                "ps_engine": "strata",
                "ps_engine_version": self.engine_version(self.config_path(build)),
                "drafter": self.drafter(build).name,
                "pack_args": " ".join(self.pack_args(build)),
                "engine_env": self.engine_env(build),
                "refusal_projection": "on" if self.projection_on(build) else "off",
            }
        return config

    def engine_version(self, config: Path) -> str:
        """ps_engine_version: the version in the BUILD.json beside the engine the run config names, as the oracle's
        python3 reads the two files (read_json: text, so a byte-order mark or UTF-16 fails as there) and prints it
        into `$(...)` (`print(...get("version", ""))`, printed); "" on any error (`2>/dev/null || true`)."""
        files = self.ctx.files
        try:
            exe = Path(read_json(files, config)["exe"])  # type: ignore[index]
            version = read_json(files, exe.parent / "BUILD.json").get("version", "")  # type: ignore[attr-defined]
        except Exception:  # the oracle's `2>/dev/null || true`: nothing on any error
            return ""
        return printed(f"{version}")

    def owned_dirs(self) -> list[Path]:
        """status's du: the package's checkout and PS_DATA, the data folder both tools use."""
        return [self.folder, self.data]

    def weight_dirs(self) -> list[Path]:
        """cleanup weights: PS_DATA (its packs, run configs and drafter)."""
        return [self.data]


ENGINE = PolyStrata
"""The PolyStrata engine (engine.toml, engine.py)."""
