"""PolyStrata's missing files and install (spark-llm.sh missing_for 1310-1321; ps_install 313-333, ps_build_poly
335-351, ps_strata_install 381-413, ps_pack_* 371-375), against the oracle's own functions on the same tree."""

import os
from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.engines.polystrata.engine import PolyStrata
from spark_llm.errors import SparkLlmError
from spark_llm.registry import Registry
from spark_llm.schema import Build
from tests.fakes import RunCall
from tests.unit import unpinned
from tests.unit.half_drafter import declarations
from tests.unit.machine import Machine, registry
from tests.unit.test_engine_polystrata.helpers import (
    BUILDS,
    ENGINE_VERSION,
    IDS,
    NVCC,
    PIECES,
    POLY,
    PRELUDE,
    REF,
    STRATA,
    WHEELS,
    base,
    data,
    drafter,
    engine,
    first_shard,
    home_machine,
    installed,
    lay_out,
    model_dir,
    oracle,
    oracle_calls_made,
    outcome,
    pack_dir,
    ps_dir,
    ps_py,
    put,
    stamp_text,
    store,
    terminal,
)


def test_the_engine_is_found_by_its_folder() -> None:
    assert app.engine_class(registry().engines["polystrata"]) is PolyStrata
    assert IDS == ["cybertiel", "cybertiel-q8", "flashnext", "flashnext-abl"]
    assert [build.model for build in STRATA] == ["flashnext", "flashnext-abl"]  # ps_kind: flashnext* (311)


# ---------------------------------------------------------------- missing

MISSING = {
    "installed": ((), {}),
    "nothing": (PIECES, {}),
    "no weights": (("weights",), {}),
    "no checkout or venv": (("checkout", "venv"), {}),
    "no poly build": (("poly",), {}),
    "no engine": (("engine",), {}),
    "no cuda libraries": (("cuda",), {}),
    "no drafter": (("drafter",), {}),
    "no pack": (("pack",), {}),
    "projection on": ((), {"PS_REFUSAL_PROJECTION": "on"}),
    "projection on, no file": (("projection",), {"PS_REFUSAL_PROJECTION": "on"}),
}


@pytest.mark.parametrize("case", list(MISSING))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_missing_is_missing_for(build: Build, case: str, tmp_path: Path) -> None:
    without, env = MISSING[case]
    m = home_machine(tmp_path, env)
    installed(m, tmp_path, build, without=without)
    [(status, said)] = oracle(tmp_path, [f"missing_for {build.model} polystrata"], env)

    assert status == 0
    assert engine(m).missing(build) == ([] if said == "" else said.split("\n"))
    assert (said == "") == (case in ("installed", "projection on", "no pack" if build in POLY else "installed")
                            or (case, build in POLY) in {("no engine", True), ("no cuda libraries", True),
                                                         ("no drafter", True), ("no poly build", False)}
                            or (case == "projection on, no file" and build.model != "flashnext"))  # fmt: skip


@pytest.mark.parametrize("shard", ["empty", "gone"])
@pytest.mark.parametrize("build", STRATA, ids=[build.model for build in STRATA])
def test_a_shard_short_is_named(build: Build, shard: str, tmp_path: Path) -> None:
    # missing_shards (362): `GGUF shard <name>` for each shard that is not there or is empty
    m = home_machine(tmp_path)
    installed(m, tmp_path, build)
    last = next(model_dir(tmp_path, build).rglob("*-00002-of-*.gguf"))
    if shard == "empty":
        put(m, last, b"")
    else:
        last.unlink()
        m.files.remove(last)
    [(_, said)] = oracle(tmp_path, [f"missing_for {build.model} polystrata"])

    assert engine(m).missing(build) == said.split("\n")
    assert f"GGUF shard {last.name}" in said.split("\n")


# ---------------------------------------------------------------- the dry-run install, through the Lifecycle

STATES = {"fresh": PIECES, "installed": (), "checkout only": ("venv", "poly", "engine", "cuda", "drafter", "pack")}
INSTALL_ENVS = {
    "default": {},
    "ps-repo": {"PS_REPO": "https://example.invalid/PolyStrata.git"},
    "ps-ref": {"PS_REF": "0123456789abcdef0123456789abcdef01234567"},
}


@pytest.mark.parametrize("env", list(INSTALL_ENVS))
@pytest.mark.parametrize("state", list(STATES))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_a_dry_run_install_is_install_models(build: Build, state: str, env: str, tmp_path: Path) -> None:
    # install_model (285-305): the preflight (no Docker: a native engine), the Hugging Face CLI, the build's download,
    # then ps_install: git, the checkout, the environment, its requirements, then the program's own steps (strata-poly:
    # nothing under --dry-run, 337; the Strata engine: the CUDA wheels, the engine, the drafter and the pack)
    settings = INSTALL_ENVS[env]
    m = home_machine(tmp_path, settings, dry_run=True)
    installed(m, tmp_path, build, without=STATES[state])
    m.commands.answer(["df", "-BG", "--output=avail", str(base(tmp_path))], "Avail\n 900G\n")
    [said] = oracle(tmp_path, [f"set +u; DRY=1; install_model {build.model} polystrata"], {"NVCC": NVCC, **settings})

    done = outcome(m, lambda: app.lifecycle(m.ctx).install(build.model, "polystrata"))
    assert unpinned.outcome(done) == said  # Task 24's pins aside
    assert m.commands.runs == [] and oracle_calls_made(tmp_path) == []


def test_ninja_is_installed_at_its_pinned_version(tmp_path: Path) -> None:
    # ps_install 328 installs ninja from PyPI unpinned; the package installs the version on the Spark (tools.toml,
    # Task 24; differences.toml, pinned-tools)
    build = BUILDS[0]
    m = home_machine(tmp_path, dry_run=True)
    installed(m, tmp_path, build, without=STATES["fresh"])

    engine(m).install(build)

    pip = [line for line in m.console.texts("info") if " install -q --disable-pip-version-check -r " in line]
    assert len(pip) == 1 and pip[0].endswith(" ninja==1.13.2"), pip


NEEDS = {
    "no git": ({"cmake": "/usr/bin/cmake", "nvcc": NVCC}, "git"),
    "no cmake": ({"git": "/usr/bin/git", "nvcc": NVCC}, "cmake"),
    "no nvcc": ({"git": "/usr/bin/git", "cmake": "/usr/bin/cmake"}, "nvcc"),
    "no python3": ({"git": "/usr/bin/git", "cmake": "/usr/bin/cmake", "nvcc": NVCC}, "python3"),
}


@pytest.mark.parametrize("case", list(NEEDS))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_the_install_needs_its_tools_first(build: Build, case: str, tmp_path: Path) -> None:
    # ps_install 314-320: `need git`; strata-poly also `need cmake` and nvcc (/usr/local/cuda/bin/nvcc, or the one on
    # PATH, else `the CUDA 13 toolkit (nvcc) is needed`); then `need python3`; before anything is said or run
    which, tool = NEEDS[case]
    m = home_machine(tmp_path, dry_run=True, which=which)
    if tool == "python3":
        m.files.remove(Path("/usr/bin/python3"))
    need = 'need(){ case " $MISSING_TOOLS " in *" $1 "*) die "missing: $1" ;; esac; }\n'
    env = {"MISSING_TOOLS": tool, "NVCC": "" if tool == "nvcc" else NVCC}
    [said] = oracle(tmp_path, [f"DRY=1; ps_install {build.model}"], env, prelude=PRELUDE + need)

    assert unpinned.outcome(outcome(m, lambda: engine(m).install(build))) == said  # Task 24's pins aside
    refused = tool in ("git", "python3") or build in POLY
    assert (said[0] == 1) == refused
    if refused:
        assert m.commands.runs == [] and m.console.lines == []


def test_nvcc_comes_from_usr_local_cuda_first(tmp_path: Path) -> None:
    # `nvcc=/usr/local/cuda/bin/nvcc; [ -x "$nvcc" ] || nvcc=$(command -v nvcc)`: the toolkit's own nvcc, even when
    # another is on PATH; it is the compiler strata-poly is built with
    m = home_machine(tmp_path, {"PATH": os.environ["PATH"]})
    m.files.add_file(Path("/usr/local/cuda/bin/nvcc"), mode=0o755)
    installed(m, tmp_path, POLY[0], without=("poly",))
    m.files.add_dir(ps_dir(tmp_path) / "build-poly-spark")

    engine(m).install(POLY[0])

    configure = next(run for run in m.commands.runs if run.argv[:3] == ["cmake", "-G", "Ninja"])
    assert configure.argv[-1] == "-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc"
    assert configure.env is not None and configure.env.as_dict()["PATH"].startswith(
        f"{terminal(tmp_path)}/.venv/bin:/usr/local/cuda/bin:"
    )


# ---------------------------------------------------------------- the real install: strata-poly


def shown_run(run: RunCall) -> str:
    """A package run as the oracle's stand-ins record their calls, Task 24's pins mapped back (ninja's version)."""
    argv = unpinned.argv(run.argv)
    name = Path(argv[0]).name
    if name == "pip":
        return "pip" + "".join(f" <{arg}>" for arg in argv[1:])
    if name == "cmake":
        assert run.env is not None
        return f"cmake {' '.join(argv[1:])} (in {run.cwd}, PATH {run.env.as_dict()['PATH']})"
    return " ".join(argv)


POLY_STATES = {
    "fresh": ((), 0),
    "built": (("poly",), 0),
    "built from another ref": (("poly", "other ref"), 0),
    "ptxas fails once": ((), 1),
    "the build fails": ((), 2),
}


@pytest.mark.parametrize("state", list(POLY_STATES))
@pytest.mark.parametrize("build", POLY, ids=[build.model for build in POLY])
def test_a_real_install_builds_strata_poly_as_ps_build_poly(build: Build, state: str, tmp_path: Path) -> None:
    # ps_build_poly (335-351): nothing when strata-poly is there and its stamp says PS_REF; else cmake's configure,
    # then its build, once more when the first fails (CUDA 13.0's ptxas), into polystrata-build.log; die when both
    # fail; the stamp written last
    pieces, fails = POLY_STATES[state]
    m = home_machine(tmp_path, {"PATH": os.environ["PATH"]})
    installed(m, tmp_path, build, without=("poly",))
    stamp = ps_dir(tmp_path) / "build-poly-spark" / ".built-from"
    if "poly" in pieces:
        lay_out(m, tmp_path, build, ["poly"])
    if "other ref" in pieces:
        put(m, stamp, "0" * 40 + "\n")
    log = base(tmp_path) / "logs" / "polystrata-build.log"
    build_argv = ["cmake", "--build", "build-poly-spark", "--target", "strata-poly", "-j", "16"]
    binary = ps_dir(tmp_path) / "build-poly-spark" / "strata-poly"
    configure = ["cmake", "-G", "Ninja", "-S", "engine", "-B", "build-poly-spark", "-DCMAKE_BUILD_TYPE=Release",
                 "-DGGML_CCACHE=OFF", "-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_PORTABLE=OFF",
                 "-DCMAKE_CUDA_ARCHITECTURES=121-real;121-virtual", f"-DCMAKE_CUDA_COMPILER={NVCC}"]  # fmt: skip
    m.commands.run_returns(configure, 0, cwd=ps_dir(tmp_path), effect=lambda: m.files.add_dir(binary.parent))
    for attempt in range(2):
        m.commands.run_returns(build_argv, 1 if attempt < fails else 0, cwd=ps_dir(tmp_path),
                               stderr="ptxas fatal\n" if attempt < fails else "",
                               effect=None if attempt < fails else (lambda: put(m, binary, b"elf", 0o755)))  # fmt: skip
    [said] = oracle(tmp_path, [f"ps_install {build.model}"], {"NVCC": NVCC, "BUILD_FAILS": str(fails)})

    assert unpinned.outcome(outcome(m, lambda: engine(m).install(build))) == said  # Task 24's pins aside
    assert [shown_run(run) for run in m.commands.runs] == oracle_calls_made(tmp_path)
    rebuilt = "poly" not in pieces or "other ref" in pieces
    if rebuilt:
        builds = [run for run in m.commands.runs if run.argv[0] == "cmake"]
        assert [(run.log, run.append) for run in builds] == [(log, False)] + [(log, True)] * min(fails + 1, 2)
    kept = f"{REF}\n" if fails < 2 or ("poly" in pieces and "other ref" not in pieces) else None
    kept = "0" * 40 + "\n" if kept is None and "other ref" in pieces else kept
    if kept is None:
        assert not m.files.exists(stamp) and not stamp.exists()
    else:
        assert m.files.read_text(stamp) == stamp.read_text() == kept


def test_a_dry_run_builds_nothing(tmp_path: Path) -> None:
    # ps_build_poly's `[ "$DRY" = 1 ] && return` (337): no cmake line, no say, no stamp
    m = home_machine(tmp_path, dry_run=True)
    installed(m, tmp_path, POLY[0], without=("poly",))

    engine(m).install(POLY[0])

    assert not any("cmake" in " ".join(run.argv) for run in m.commands.runs)
    assert not any("strata-poly" in text for text in m.console.texts("say"))


# ---------------------------------------------------------------- the real install: the Strata engine

# The pieces each state leaves out, and what the oracle's stand-ins are told (SERVING: native_alive finds PolyStrata's
# server; NO_ENGINE: the update installs none; NO_DRAFTER: the fetch fetches nothing).
STRATA_STATES: dict[str, tuple[tuple[str, ...], dict[str, str]]] = {
    "fresh": (("engine", "cuda", "drafter", "pack"), {}),
    "up to date": ((), {}),
    "no pack": (("pack",), {}),
    "serving": (("engine",), {"SERVING": "1"}),
    "the update installs nothing": (("engine",), {"NO_ENGINE": "1"}),
    "the fetch fetches nothing": (("drafter",), {"NO_DRAFTER": "1"}),
    "no GGUF": (("weights", "pack"), {}),
    "an incomplete download": (("pack",), {"SHORT": "1"}),
}
RECORDING = (
    PRELUDE
    + r"""
native_alive(){ [ -n "${SERVING:-}" ]; }
mkdir(){ calls "mkdir $*"; command mkdir "$@"; }
rm(){ calls "rm $*"; command rm "$@"; }
"""
)


def strata_machine(tmp_path: Path, build: Build, state: str) -> Machine:
    """A machine where `build` is installed but for what `state` leaves out, with the package's side of each
    program's work scripted as the oracle's stand-ins do it."""
    without, env = STRATA_STATES[state]
    m = home_machine(tmp_path, {"PATH": os.environ["PATH"]})
    installed(m, tmp_path, build, without=without)
    if env.get("SHORT"):
        last = next(model_dir(tmp_path, build).rglob("*-00002-of-*.gguf"))
        last.unlink()
        m.files.remove(last)
    if env.get("SERVING"):
        server = [".venv/bin/python", "serve/server.py", "--config", f"{data(tmp_path)}/strata-flashnext.json"]
        m.processes.running(base(tmp_path) / ".polystrata.pid", server)
    cli = ["env", "-C", str(terminal(tmp_path)), "-u", "STRATA_NO_ACQUIRE"]
    exe = store(tmp_path) / "engine" / "0.3.1-cuda" / "strata"
    if not env.get("NO_ENGINE"):
        update = [*cli, f"STRATA_COMPONENTS_DIR={store(tmp_path)}", "STRATA_ENGINE_BACKEND=cuda", str(ps_py(tmp_path)),
                  "strata.py", "update", "--no-control", "--yes"]  # fmt: skip
        m.commands.run_returns(update, 0, effect=lambda: m.files.add_file(exe, mode=0o755))
    if not env.get("NO_DRAFTER"):
        fetch = [*cli, str(ps_py(tmp_path)), "strata.py", "drafting", "fetch", "--data-dir", str(data(tmp_path)),
                 "--model", str(build.options["drafter_set"])]  # fmt: skip
        m.commands.run_returns(fetch, 0, effect=lambda: m.files.add_file(drafter(tmp_path, build), b"x"))
    pack = pack_dir(tmp_path, build)
    m.commands.run_returns(["rm", "-rf", str(pack)], 0, effect=lambda: m.files.delete_tree(pack))
    packer = [*cli, str(ps_py(tmp_path)), "tools/iq_pack.py", "--gguf", str(first_shard(tmp_path, build)), "--out",
              str(pack), *build.options.get("pack_args", [])]  # type: ignore[misc]  # fmt: skip
    m.commands.run_returns(packer, 0, effect=lambda: m.files.add_dir(pack))
    return m


@pytest.mark.parametrize("state", list(STRATA_STATES))
@pytest.mark.parametrize("build", STRATA, ids=[build.model for build in STRATA])
def test_a_real_install_of_the_strata_engine_is_ps_strata_install(build: Build, state: str, tmp_path: Path) -> None:
    m = strata_machine(tmp_path, build, state)
    env = STRATA_STATES[state][1]
    [said] = oracle(tmp_path, [f"ps_install {build.model}"], env, prelude=RECORDING)

    assert unpinned.outcome(outcome(m, lambda: engine(m).install(build))) == said  # Task 24's pins aside
    assert [shown_run(run) for run in m.commands.runs] == oracle_calls_made(tmp_path)
    stamp = pack_dir(tmp_path, build) / ".spark-llm-pack"
    assert m.files.exists(stamp) == stamp.exists()
    if stamp.exists():
        assert m.files.read_text(stamp) == stamp.read_text() == stamp_text(build, tmp_path)


@pytest.mark.parametrize("build", STRATA, ids=[build.model for build in STRATA])
def test_pack_stamp_mismatch_rebuilds(build: Build, tmp_path: Path) -> None:
    # ps_pack_ok (375): the stamp must say the first shard's name and the build's pack options (ps_pack_want, 374);
    # one that names other options (or another shard) is stale: missing names the pack, and an install packs again
    # (rm -rf, tools/iq_pack.py) and writes the stamp last; then nothing is missing
    m = strata_machine(tmp_path, build, "up to date")
    stamp = pack_dir(tmp_path, build) / ".spark-llm-pack"
    other = "--compat-bf16" if not build.options.get("pack_args") else ""
    put(m, stamp, f"{first_shard(tmp_path, build).name} {other}\n")
    [(_, before), said, (_, after)] = oracle(
        tmp_path, [f"missing_for {build.model} polystrata", f"ps_install {build.model}",
                   f"missing_for {build.model} polystrata"], prelude=RECORDING)  # fmt: skip
    polystrata = engine(m)

    assert polystrata.missing(build) == before.split("\n") == [f"the PolyStrata pack of {build.model} ({stamp.parent})"]
    assert unpinned.outcome(outcome(m, lambda: polystrata.install(build))) == said  # Task 24's pins aside
    assert f"Packing {build.model} for the Strata engine (tools/iq_pack.py" in said[1]
    assert [shown_run(run) for run in m.commands.runs] == oracle_calls_made(tmp_path)
    assert m.files.read_text(stamp) == stamp.read_text() == stamp_text(build, tmp_path)
    assert polystrata.missing(build) == [] and after == ""


def test_a_dry_run_install_packs_with_a_placeholder_when_nothing_is_downloaded(tmp_path: Path) -> None:
    # `--gguf "${g:-<first GGUF shard under D>}"` (411): under --dry-run there is no download yet
    m = home_machine(tmp_path, dry_run=True)
    build = STRATA[1]

    engine(m).install(build)

    packer = (
        f"+ env -C {terminal(tmp_path)} -u STRATA_NO_ACQUIRE {ps_py(tmp_path)} tools/iq_pack.py --gguf "
        f"<first GGUF shard under {model_dir(tmp_path, build)}> --out {pack_dir(tmp_path, build)} --compat-bf16"
    )
    assert packer in m.console.texts("info")


def test_the_cuda_wheels_are_the_pinned_ones(tmp_path: Path) -> None:
    m = home_machine(tmp_path, dry_run=True)

    engine(m).install(STRATA[0])

    pip = str(terminal(tmp_path) / ".venv" / "bin" / "pip")
    assert f"+ {pip} install -q --disable-pip-version-check {' '.join(WHEELS)}" in m.console.texts("info")
    assert WHEELS == ["nvidia-cublas==13.0.2.14", "nvidia-cuda-runtime==13.0.96"]


def test_a_lifecycle_install_without_nvcc_stops_in_ps_install(tmp_path: Path) -> None:
    # install_model's download comes first (287), then ps_install's check of the toolkit (316-319)
    m = home_machine(tmp_path, dry_run=True, which={"git": "/usr/bin/git", "cmake": "/usr/bin/cmake"})
    m.commands.answer(["df", "-BG", "--output=avail", str(base(tmp_path))], "Avail\n 900G\n")

    with pytest.raises(SparkLlmError, match=r"^the CUDA 13 toolkit \(nvcc\) is needed$"):
        Lifecycle(m.ctx, app.engines(m.ctx)).install("cybertiel", "polystrata")


def test_the_drafter_line_names_the_model_the_drafter_was_tuned_for(tmp_path: Path) -> None:
    # `Fetching the DFlash2 drafter (PolyStrata's tuned one for Qwen3.8-Flash-Next)` (395): the model the drafter was
    # tuned for is the build's option drafter_title, so no model name is in engine code (review of Task 19, F3, ruling
    # R20-8). A model file that renames it renames the line; the oracle comparisons above keep today's wording.
    root = declarations(tmp_path / "declared")
    for path in (root / "models").glob("*.toml"):
        text = path.read_text()
        path.write_text(text.replace('drafter_title = "Qwen3.8-Flash-Next"', 'drafter_title = "Renamed-Model"'))
    assert [build.options["drafter_title"] for build in STRATA] == ["Qwen3.8-Flash-Next"] * 2
    for loaded, model in ((registry(), "Qwen3.8-Flash-Next"), (Registry.load(root), "Renamed-Model")):
        m = home_machine(tmp_path / model, dry_run=True)
        object.__setattr__(m.ctx, "registry", loaded)

        engine(m).install(loaded.resolve(STRATA[1].model, STRATA[1].engine))

        assert f"Fetching the DFlash2 drafter (PolyStrata's tuned one for {model})" in m.console.texts("say")


@pytest.mark.parametrize("build", [POLY[0], STRATA[0]], ids=["poly", "strata"])
def test_the_install_runs_nothing_in_the_bash_tools_checkout(build: Build, tmp_path: Path) -> None:
    # R31-11: the package lives beside the Bash tool on one state folder. Its checkout is its own
    # (polystrata-checkout), so the Bash tool's (polystrata/, at its own commit, with its environment, strata-poly and
    # engine store) is never checked out, installed into or built in, and stays as it is; the data folder is the one
    # both use
    m = home_machine(tmp_path, {"PATH": os.environ["PATH"]})
    lay_out(m, tmp_path, build, ["weights", "drafter", "pack"])
    theirs = base(tmp_path) / "polystrata"
    files = {".git/HEAD": "0" * 40 + "\n", "terminal/.venv/bin/python": "#!/bin/sh\n",
             "terminal/.venv/bin/pip": "#!/bin/sh\n", "build-poly-spark/strata-poly": "elf",
             "build-poly-spark/.built-from": "0" * 40 + "\n", "terminal/requirements.txt": "numpy\n",
             f"terminal/engine-feed/engine/{ENGINE_VERSION}/strata": "elf"}  # fmt: skip
    for name, text in files.items():
        m.files.add_file(theirs / name, text, mode=0o755, mtime_ns=5)
    store_glob = ps_dir(tmp_path) / "terminal" / "engine-feed" / "engine" / ENGINE_VERSION / "strata"
    if build in STRATA:
        m.commands.run_returns(["env", "-C", str(terminal(tmp_path)), "-u", "STRATA_NO_ACQUIRE",
                                f"STRATA_COMPONENTS_DIR={store(tmp_path)}", "STRATA_ENGINE_BACKEND=cuda",
                                str(ps_py(tmp_path)), "strata.py", "update", "--no-control", "--yes"], 0,
                               effect=lambda: m.files.add_file(store_glob, b"elf", mode=0o755))  # fmt: skip
    m.commands.run_returns(["python3", "-m", "venv", str(terminal(tmp_path) / ".venv")], 0,
                           effect=lambda: m.files.add_file(ps_py(tmp_path), b"", mode=0o755))  # fmt: skip
    configure = ["cmake", "-G", "Ninja", "-S", "engine", "-B", "build-poly-spark", "-DCMAKE_BUILD_TYPE=Release",
                 "-DGGML_CCACHE=OFF", "-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=OFF", "-DSTRATA_PORTABLE=OFF",
                 "-DCMAKE_CUDA_ARCHITECTURES=121-real;121-virtual", f"-DCMAKE_CUDA_COMPILER={NVCC}"]  # fmt: skip
    if build in POLY:
        m.commands.run_returns(configure, 0, cwd=ps_dir(tmp_path),
                               effect=lambda: m.files.add_dir(ps_dir(tmp_path) / "build-poly-spark"))  # fmt: skip

    engine(m).install(build)

    assert m.commands.unused() == []
    named = [Path(word.split("=", 1)[-1]) for run in m.commands.runs for word in run.argv if "/" in word]
    named += [run.cwd for run in m.commands.runs if run.cwd is not None]
    assert [path for path in named if path == theirs or path.is_relative_to(theirs)] == []
    assert ps_dir(tmp_path) != theirs and any(path.is_relative_to(ps_dir(tmp_path)) for path in named)
    for name, text in files.items():
        assert (m.files.read_text(theirs / name), m.files.mtime_ns(theirs / name)) == (text, 5), name


# The PS_REF at which polystrata-data/, which both tools use, was checked to hold packs both read (review of fix round
# 2, M6), against the Bash tool's 34e454b: the packer is byte-identical (terminal/tools/iq_pack.py and the helpers it
# loads: gguf_reader.py, _paths.py, strata_gguf.py, strata_quants.py, exit_with_parent.py; the vendored
# engine/third_party/strata-gguf-py/gguf/), the tokenizer export (terminal/tools/strata_tokenizer.py) only gained
# formats and writes the same files for these builds' gpt2 BPE tokenizers, the drafter's pin
# (terminal/strata_control/drafting.py) is identical, and strata-poly's expert profile (Engine::save_profile) keeps its
# `layer expert count` lines. A pack's stamp names no commit, so each tool takes the other's pack without asking.
DATA_CHECKED_AT = "12448999b7fa0197296f225e4db0bdead3cb8fa7"


def test_the_shared_data_folder_was_checked_at_this_ps_ref() -> None:
    # Moving PS_REF: compare those files at the new commit with the Bash tool's 34e454b, record what was found in
    # differences.toml (polystrata-checkout) and here, and only then move DATA_CHECKED_AT
    assert REF == DATA_CHECKED_AT, "PS_REF moved: recheck that polystrata-data/ stays valid for both tools (M6)"
