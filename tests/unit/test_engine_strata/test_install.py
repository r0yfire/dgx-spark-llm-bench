"""Strata's disk need, missing files and install (spark-llm.sh st_need_gb 641-649, missing_for 1322-1327, st_install
651-667 with st_ok, st_verify, st_curl and st_fetch 590-640, st_engine_install 669-691, st_pack 694-713), against the
oracle's own functions on the same tree."""

from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core.pythons import PACKAGE_BIN
from spark_llm.engines.strata.engine import INSTALL_SCRIPT, Strata
from spark_llm.schema import Build
from tests.unit.machine import Machine, registry
from tests.unit.test_engine_strata.helpers import (
    ADDED,
    BUILDS,
    ENGINE_SUBDIR,
    IDS,
    INTERPRETER,
    PACK_INFO,
    PIECES,
    PKG,
    PKG_SHA,
    PKG_URL,
    PRELUDE,
    REF,
    REPO,
    SPEC,
    TAG,
    base,
    checkout,
    engine,
    home_machine,
    installed,
    lay_out,
    model_dir,
    oracle,
    oracle_calls_made,
    oracle_heredoc,
    other,
    outcome,
    pack_dir,
    pack_want,
    pinned,
    put,
    put_link,
    put_pinned,
    put_sized,
    shared,
    shown_calls,
    st_dir,
    st_exe,
    st_py,
    st_src,
)


def test_the_engine_is_found_by_its_folder() -> None:
    assert app.engine_class(SPEC) is Strata
    assert IDS == ["deepseek41", "deepseek41-abl"]
    assert [shard[2] for shard in pinned(BUILDS[0])[:3]] == [shard[2] for shard in pinned(BUILDS[1])[:3]]


# ---------------------------------------------------------------- the disk need

NEED_STATES = {
    "nothing": (),
    "installed": ("set", "shared"),
    "the set only": ("set",),
    "the shared files only": ("shared",),
    "the other set": ("other set", "shared"),
    "the other set, nothing shared": ("other set",),
    "a shard of another size": ("set", "shared", "short shard"),
    "a dangling link": ("shared", "dangling link"),
    "a link to the other set": ("other set", "linked shard"),
}


@pytest.mark.parametrize("state", list(NEED_STATES))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_need_gb_counts_only_missing_bytes(build: Build, state: str, tmp_path: Path) -> None:
    # st_need_gb (641-649): the bytes of each of the set's files whose size is found neither in its folder nor in any
    # folder beside it (`stat -L`, a link followed; any file of that size counts), plus each shared file not in the
    # shared folder at its size, in whole GB, plus 5 for Strata and its engine; it asks stat in every mode
    pieces = NEED_STATES[state]
    m = home_machine(tmp_path)
    lay_out(m, tmp_path, build, [piece for piece in pieces if piece in PIECES])
    sets = model_dir(tmp_path, build)
    first = pinned(build)[0]
    if "other set" in pieces:
        lay_out(m, tmp_path, other(build), ["set"])
    if "short shard" in pieces:
        put_sized(m, sets / first[2], first[1] - 1)
    if "dangling link" in pieces:
        put_link(m, sets / first[2], "../gone/x.gguf")
    if "linked shard" in pieces:
        put_link(m, sets / first[2], f"../{Path(other(build).folder).name}/{first[2]}")
    [(status, said)] = oracle(tmp_path, build, [f"st_need_gb {build.model}"])

    assert status == 0
    assert engine(m).need_gb(build) == int(said)
    if state == "nothing":
        total = sum(size for _, size, _ in [*pinned(build), *pinned(build, "shared_files")])
        assert int(said) == total // 1_000_000_000 + 5
    if state in ("installed", "the other set"):
        assert int(said) == 5


def test_an_install_refuses_on_low_disk_with_what_it_still_downloads(tmp_path: Path) -> None:
    # install_model: preflight's `need ~<st_need_gb> GB free` (252-255), before anything else is asked or said
    build = BUILDS[0]
    m = home_machine(tmp_path, dry_run=True)
    lay_out(m, tmp_path, build, ["shared"])
    m.commands.answer(["df", "-BG", "--output=avail", str(base(tmp_path))], "Avail\n 20G\n")
    prelude = "df(){ printf 'Avail\\n 20G\\n'; }\n"
    [said] = oracle(tmp_path, build, [f"DRY=1; install_model {build.model} strata"], prelude=PRELUDE + prelude)

    assert outcome(m, lambda: app.lifecycle(m.ctx).install(build.model, "strata")) == said
    assert said[1].startswith("error: need ~143 GB free in ")


# ---------------------------------------------------------------- missing

MISSING = {
    "installed": (),
    "nothing": PIECES,
    "no set": ("set",),
    "no shared files": ("shared",),
    "no checkout or environment": ("checkout", "venv"),
    "no engine": ("engine",),
    "no pack": ("pack",),
    "a stale pack": (),
    "a file not hashed": (),
    "a file changed since": (),
    "shards linked from the other set": ("set",),
}


@pytest.mark.parametrize("case", list(MISSING))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_missing_is_missing_for(build: Build, case: str, tmp_path: Path) -> None:
    # missing_for 1322-1327: each pinned file not st_ok (in place, at its size, in the verified cache as it is now;
    # nothing hashed), then Strata's environment, the engine and the pack
    m = home_machine(tmp_path)
    installed(m, tmp_path, build, without=MISSING[case])
    sets, (sha, size, name) = model_dir(tmp_path, build), pinned(build)[1]
    if case == "a stale pack":
        put(m, pack_dir(tmp_path, build) / ".spark-llm-pack", pack_want(other(build)))
    if case == "a file not hashed":
        put_pinned(m, sets, sha, size, name, verified=False)
        put(m, sets / ".spark-llm-verified", "")
    if case == "a file changed since":
        put_sized(m, sets / name, size)
        (sets / name).touch()  # a later mtime than the verified cache holds
        m.files.remove(sets / name)
        m.files.add_file(sets / name, size=size, mtime_ns=(sets / name).stat().st_mtime_ns)
    if case == "shards linked from the other set":
        lay_out(m, tmp_path, other(build), ["set"])
        for shard_sha, shard_size, shard in pinned(build):
            if (shard_sha, shard_size, shard) in pinned(other(build)):
                put_link(m, sets / shard, f"../{Path(other(build).folder).name}/{shard}")
            else:
                put_pinned(m, sets, shard_sha, shard_size, shard)
    [(status, said)] = oracle(tmp_path, build, [f"missing_for {build.model} strata"])

    assert status == 0
    assert engine(m).missing(build) == ([] if said == "" else said.split("\n"))
    assert (said == "") == (case in ("installed", "shards linked from the other set"))


# ---------------------------------------------------------------- the dry-run install, through the Lifecycle

DRY_STATES = {
    "fresh": PIECES,
    "installed": (),
    "checkout only": ("venv", "engine", "set", "shared", "pack"),
    "no engine": ("engine",),
    "the other set installed": ("set", "pack"),
}


@pytest.mark.parametrize("state", list(DRY_STATES))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_a_dry_run_install_is_install_models(build: Build, state: str, tmp_path: Path) -> None:
    # install_model (285-305): the disk need, the preflight (no Docker: a native engine), the Hugging Face CLI, no
    # download of its own (287), then st_install: the checkout, the environment, its requirements, the engine package
    # (fetched, its check and its installer described, 673-676), each pinned file linked or fetched (the Engram by curl,
    # described) then each checked (described unless the cache vouches for it), and the pack
    m = home_machine(tmp_path, dry_run=True)
    installed(m, tmp_path, build, without=DRY_STATES[state])
    if state == "the other set installed":
        lay_out(m, tmp_path, other(build), ["set"])
    m.commands.answer(["df", "-BG", "--output=avail", str(base(tmp_path))], "Avail\n 900G\n")
    m.commands.answer(["git", "-C", str(st_src(tmp_path)), "rev-parse", "HEAD"], f"{REF}\n")
    [said] = oracle(tmp_path, build, [f"set +u; DRY=1; install_model {build.model} strata"])

    assert outcome(m, lambda: app.lifecycle(m.ctx).install(build.model, "strata")) == said
    assert m.commands.runs == [] and [call for call in oracle_calls_made(tmp_path) if not call.startswith("git")] == []
    if state == "the other set installed":
        assert said[1].count("(the same file)") == sum(file in pinned(other(build)) for file in pinned(build))


# ---------------------------------------------------------------- the real install


def scripted(m: Machine, tmp_path: Path, build: Build, *, head: str = REF, pack_info: str = PACK_INFO,
             pack_info_status: int = 0, installer: int = 0, installs: bool = True,
             download: int = 0) -> None:  # fmt: skip
    """The package's side of each program's work in a real install, as the oracle's stand-ins do it."""
    src, sets, common = st_src(tmp_path), model_dir(tmp_path, build), shared(tmp_path, build)
    m.commands.run_returns(["git", "clone", "-q", "--depth", "1", "--branch", TAG, REPO, str(src)], 0,
                           effect=lambda: checkout(m, tmp_path, disk=False))  # fmt: skip
    m.commands.answer(["git", "-C", str(src), "rev-parse", "HEAD"], f"{head}\n", repeat=True)
    m.commands.run_returns(["python3", "-m", "venv", str(src / ".venv")], 0,
                           effect=lambda: put(m, st_py(tmp_path), INTERPRETER, 0o755, disk=False))  # fmt: skip
    package = st_dir(tmp_path) / PKG
    m.commands.run_returns(["curl", "-fsSL", "-o", str(package), PKG_URL], download,
                           effect=None if download else lambda: put(m, package, "pkg", disk=False))  # fmt: skip
    m.commands.run_returns([str(st_py(tmp_path)), "-B", "-", str(st_dir(tmp_path) / "engine-dsv41"), str(package)],
                           installer, cwd=src, input=INSTALL_SCRIPT,
                           effect=None if installer or not installs else lambda: put(m, st_exe(tmp_path), b"elf",
                                                                                     0o755, disk=False))  # fmt: skip
    for folder, files in ((common, pinned(build, "shared_files")), (sets, pinned(build))):
        for sha, size, name in files:
            source = build.options["file_sources"].get(name, f"{build.repo}@{build.revision}")  # type: ignore[union-attr]
            repo, _, revision = str(source).partition("@")
            target = folder / name

            def make(target: Path = target, size: int = size) -> None:
                put_sized(m, target, size, disk=False)

            hf = [str(base(tmp_path) / "venv" / "bin" / "hf"), "download", repo, name, "--revision", revision,
                  "--local-dir", str(folder)]  # fmt: skip
            m.commands.run_returns(hf, 0, effect=make)
            part = Path(f"{target}.part")
            curl = ["curl", "-fL", "--progress-bar", "--connect-timeout", "30", "--speed-limit", "100000",
                    "--speed-time", "120", "-C", "-", "-o", str(part),
                    f"https://huggingface.co/{repo}/resolve/{revision}/{name}"]  # fmt: skip
            m.commands.run_returns(curl, 0, effect=lambda part=part, size=size: put_sized(m, part, size, disk=False))
            for place in (folder, model_dir(tmp_path, other(build))):
                m.commands.answer(["sha256sum"], f"{sha}  -\n", input_file=place / name, repeat=True)
            for sibling in (Path(build.folder).name, Path(other(build).folder).name):
                link, points = folder / name, Path(f"../{sibling}/{name}")

                def linked(link: Path = link, points: Path = points) -> None:
                    m.files.add_symlink(link, points)

                m.commands.run_returns(["ln", "-s", str(points), str(link)], 0, effect=linked)
    pack = pack_dir(tmp_path, build)
    m.commands.run_returns(["rm", "-rf", str(pack)], 0, effect=lambda: m.files.delete_tree(pack))
    packer = ["env", "-C", str(src), str(st_py(tmp_path)), "tools/dsv41/pack_gguf.py", "--model", str(sets),
              "--shards", *(name for _, _, name in pinned(build)),
              "--engram", f"{common}/{build.options['engram']}",
              "--engram-meta", f"{common}/{build.options['engram_meta']}",
              "--dspark-gguf", f"{common}/{build.options['dspark']}", "--dspark-noise-token", "128799",
              "--dspark-markov-rank", "256", "--out", str(pack)]  # fmt: skip
    m.commands.run_returns(packer, 0, effect=lambda: m.files.add_dir(pack))
    profile, copy = src / "data" / "dsv41" / "profile-2.00.bin", pack / "expert-profile.bin"
    m.commands.run_returns(["cp", str(profile), str(copy)], 0, effect=lambda: put(m, copy, "profile", disk=False))
    info = ["env", f"LD_LIBRARY_PATH={st_exe(tmp_path).parent}", str(st_exe(tmp_path)), "--pack-info", "--pack",
            str(pack)]  # fmt: skip
    m.commands.run_returns(info, pack_info_status, stdout=pack_info)


REAL_STATES: dict[str, tuple[tuple[str, ...], dict[str, str]]] = {
    "fresh": (PIECES, {}),
    "up to date": ((), {}),
    "no pack": (("pack",), {}),
    "another checkout": (("venv", "engine", "set", "shared", "pack"), {"HEAD_SHA": "0" * 40}),
    "the package download fails": (("engine",), {"CURL_STATUS": "22"}),
    "the package is not the pinned one": (("engine",), {"PIN_FAILS": "1"}),
    "the installer refuses it": (("engine",), {"INSTALLER_REFUSES": "1"}),
    "the installer installs no engine": (("engine",), {"NO_EXE": "1"}),
    "the engine finds the pack incomplete": (("pack",), {"PACK_INFO": "pack: 3 tensors MISSING"}),
    "the engine says nothing of it": (("pack",), {"PACK_INFO": "pack: done"}),
    "the engine's check fails": (("pack",), {"PACK_INFO_STATUS": "3"}),
}


@pytest.mark.parametrize("state", list(REAL_STATES))
@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_a_real_install_is_st_install(build: Build, state: str, tmp_path: Path) -> None:
    without, env = REAL_STATES[state]
    m = home_machine(tmp_path, {"PATH": "/usr/bin"})
    installed(m, tmp_path, build, without=without)
    scripted(m, tmp_path, build, head=env.get("HEAD_SHA", REF), pack_info=env.get("PACK_INFO", PACK_INFO) + "\n",
             pack_info_status=int(env.get("PACK_INFO_STATUS", "0")), installer=1 if "INSTALLER_REFUSES" in env else 0,
             installs="NO_EXE" not in env, download=int(env.get("CURL_STATUS", "0")))  # fmt: skip
    if "PIN_FAILS" in env:
        m.commands.run_returns(["sha256sum", "-c", "--quiet", "-"], 1, cwd=st_dir(tmp_path),
                               input=f"{PKG_SHA}  {PKG}\n")  # fmt: skip
    [said] = oracle(tmp_path, build, [f"st_install {build.model}"], env)
    package = st_dir(tmp_path) / PKG

    assert outcome(m, lambda: engine(m).install(build)) == said
    made = oracle_calls_made(tmp_path)
    removed = [f"rm -f {package}"] if "PIN_FAILS" in env else []  # the oracle's direct rm, the package's Files.remove
    assert shown_calls(m, tmp_path) + removed == made
    assert m.files.exists(package) == package.exists()
    stamp = pack_dir(tmp_path, build) / ".spark-llm-pack"
    assert m.files.exists(stamp) == stamp.exists()
    if stamp.exists():
        assert m.files.read_text(stamp) == stamp.read_text() == pack_want(build)
    for folder in (model_dir(tmp_path, build), shared(tmp_path, build), shared(tmp_path, build) / "UD-Q8_K_XL"):
        verified = folder / ".spark-llm-verified"
        assert m.files.exists(verified) == verified.exists()
        if verified.exists():
            assert m.files.read_text(verified) == verified.read_text()
    if state == "fresh":
        assert said == (0, said[1]) and stamp.exists()


@pytest.mark.parametrize("build", BUILDS, ids=IDS)
def test_shards_linked_from_other_set(build: Build, tmp_path: Path) -> None:
    # st_fetch 631-635: a shard the other set's folder holds and the verified cache vouches for there is linked
    # (`ln -s ../<set>/<name>`), not downloaded again; only the set's own shard 4 is fetched and hashed. The links are
    # checked as the files they lead to (st_ok, st_verify): nothing is hashed twice, and missing_for is then satisfied.
    m = home_machine(tmp_path, {"PATH": "/usr/bin"})
    installed(m, tmp_path, build, without=("set", "pack"))
    lay_out(m, tmp_path, other(build), ["set"])
    scripted(m, tmp_path, build)
    [said, (_, after)] = oracle(tmp_path, build, [f"st_install {build.model}", f"missing_for {build.model} strata"])
    sets, sibling = model_dir(tmp_path, build), Path(other(build).folder).name
    strata = engine(m)

    assert outcome(m, lambda: strata.install(build)) == said
    assert shown_calls(m, tmp_path) == oracle_calls_made(tmp_path)
    common = [name for sha, size, name in pinned(build) if (sha, size, name) in pinned(other(build))]
    own = [name for _, _, name in pinned(build) if name not in common]
    assert len(common) == 3 and len(own) == 1
    for name in common:
        assert f"Linking {name} from {sibling} (the same file)" in said[1]
        assert m.files.readlink(sets / name) == Path(f"../{sibling}/{name}") == (sets / name).readlink()
    links = [run.argv for run in m.commands.runs if run.argv[0] == "ln"]
    assert links == [["ln", "-s", f"../{sibling}/{name}", str(sets / name)] for name in common]
    hashed = [call.input_file for call in m.commands.queries if call.argv == ["sha256sum"]]
    assert hashed == [sets / name for name in own]
    assert m.files.read_text(sets / ".spark-llm-verified") == (sets / ".spark-llm-verified").read_text()
    assert strata.missing(build) == [] and after == ""


def test_the_installer_script_is_the_oracles_here_document() -> None:
    assert oracle_heredoc("st_engine_install") == INSTALL_SCRIPT
    assert "dsv41_engine.install_package(Path(sys.argv[1]), sys.argv[2])" in INSTALL_SCRIPT


NEEDS = {
    "no git": ({"curl": "/usr/bin/curl", "sha256sum": "/usr/bin/sha256sum"}, "git"),
    "no curl": ({"git": "/usr/bin/git", "sha256sum": "/usr/bin/sha256sum"}, "curl"),
    "no sha256sum": ({"git": "/usr/bin/git", "curl": "/usr/bin/curl"}, "sha256sum"),
    "no python3": ({"git": "/usr/bin/git", "curl": "/usr/bin/curl", "sha256sum": "/usr/bin/sha256sum"}, "python3"),
}


@pytest.mark.parametrize("case", list(NEEDS))
def test_the_install_needs_its_tools_first(case: str, tmp_path: Path) -> None:
    # st_install 653: `need git; need curl; need sha256sum; need python3`, before anything is said or run
    which, tool = NEEDS[case]
    build = BUILDS[0]
    m = home_machine(tmp_path, dry_run=True, which=which)
    if tool == "python3":
        m.files.remove(Path("/usr/bin/python3"))
    need = 'need(){ case " $MISSING_TOOLS " in *" $1 "*) die "missing: $1" ;; esac; }\n'
    [said] = oracle(tmp_path, build, [f"DRY=1; st_install {build.model}"], {"MISSING_TOOLS": tool},
                    prelude=PRELUDE + need)  # fmt: skip

    assert outcome(m, lambda: engine(m).install(build)) == said == (1, f"error: missing: {tool}")
    assert m.commands.runs == [] and m.console.lines == []


def test_the_environment_is_made_with_the_oracles_python3(tmp_path: Path) -> None:
    # `run python3 -m venv "$ST_SRC/.venv"` (657): the first python3 on PATH outside the package's own environment
    # (core.pythons.make_venv, as the Hugging Face CLI's and PolyStrata's environments are made)
    if PACKAGE_BIN is None:
        pytest.skip("the tests run outside a virtual environment")
    build = BUILDS[0]
    m = home_machine(tmp_path, {"PATH": f"{PACKAGE_BIN}:/usr/bin"})
    m.files.add_file(PACKAGE_BIN / "python3", mode=0o755)
    installed(m, tmp_path, build, without=("venv",))
    m.commands.answer(["git", "-C", str(st_src(tmp_path)), "rev-parse", "HEAD"], f"{REF}\n")

    engine(m).install(build)

    [venv] = [run for run in m.commands.runs if run.argv[:3] == ["python3", "-m", "venv"]]
    assert venv.argv == ["python3", "-m", "venv", str(st_src(tmp_path) / ".venv")]
    assert venv.env is not None and venv.env.as_dict()["PATH"] == "/usr/bin"


def test_the_engine_package_is_the_pinned_release(tmp_path: Path) -> None:
    m = home_machine(tmp_path, dry_run=True)
    installed(m, tmp_path, BUILDS[0], without=("engine",))
    m.commands.answer(["git", "-C", str(st_src(tmp_path)), "rev-parse", "HEAD"], f"{REF}\n")

    engine(m).install(BUILDS[0])

    shown = m.console.texts("info")
    fetch = shown.index(f"+ curl -fsSL -o {st_dir(tmp_path)}/{PKG} {PKG_URL}")
    assert shown[fetch + 1 : fetch + 3] == [
        f"+ check sha256 of {st_dir(tmp_path)}/{PKG} is {PKG_SHA}",
        f"+ strata_control.dsv41_engine.install_package -> {st_exe(tmp_path)}",
    ]
    assert ENGINE_SUBDIR in str(st_exe(tmp_path)) and registry().engines["strata"].pins["package_sha256"] == PKG_SHA


def test_every_option_of_a_build_but_the_engram_files_is_required() -> None:
    # engine.toml requires each of them, so the registry refuses a build that lacks one when it loads: the engine
    # never meets a build without its pinned files, their sources, the shared folder or the run config's arch. The
    # Engram and its metadata are optional since v1.0.0 (Task 32, R32-8): a set whose shards hold them (1214's) names
    # neither; the 1017 sets name both, as the oracle's do
    optional = {"engram", "engram_meta"}
    assert {option.name for option in SPEC.options if not option.required} == optional
    assert all(set(build.options) == {option.name for option in SPEC.options} for build in BUILDS)
    assert all(set(build.options) == {option.name for option in SPEC.options} - optional for build in ADDED)
