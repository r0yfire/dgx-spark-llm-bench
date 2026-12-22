"""The strata builds added since v1.0.0 (Task 32, ruling R32-8): DeepSeek-V4.1-Flash-1214, AtomicChat's GSQ-RCO
IQ2_XXS set on Strata v0.2.13. The oracle has no such build, so these tests say what the package does on their own
terms; the 1017 sets' tests (test_install.py, test_start.py) compare them with the oracle as before.

What Strata v0.2.13 takes for this set (tools/dsv41/pack_gguf.py at the engine's ref, d2f09647):
- all seven shards in --shards, as the split counts them (main: `here = len(shards) + engram_is_last_shard(...)` must
  be split.count). The Engram table is shard 3, so --engram is not given: engram_is_last_shard counts only an Engram
  that is the split's last shard, so 1017's form (--engram naming shard 3) stops with "<n> of the 7 shards are here".
  Nor --engram-meta: the Engram's ple.* metadata and token map are in shard 1 (ple_to_engram, split_ple);
- --model as the folder the shards are in (IQ2_XXS/): the pack records `model_dir <model>` (ds4.txt) and each shard
  by its file name alone (`names = [g.path.name ...]`, tensors.txt), which the engine reads under model_dir;
- the 1214 drafter with --dspark-gguf, and the drafter settings the ISTA-DAS sets take (setup.py's dsv41_pack_cmd):
  the 1214 GGUFs do not state the noise token or the Markov rank either."""

import re
from pathlib import Path

import pytest

from spark_llm.core.engine import Prepared
from spark_llm.engines.strata.engine import SCRIPT_OPTIONS
from spark_llm.errors import SparkLlmError
from tests.unit.machine import Machine, registry
from tests.unit.test_engine_strata.helpers import (
    ADDED,
    BUILDS,
    PACK_INFO,
    base,
    engine,
    home_machine,
    installed,
    model_dir,
    pack_dir,
    pack_want,
    pinned,
    put,
    put_sized,
    rendered,
    shared,
    st_dir,
    st_exe,
    st_py,
    st_src,
    vouch,
)

[BUILD] = ADDED
REPO = "AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
DRAFTER_REPO = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
SHARD = "IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-0000{}-of-00007.gguf"
DRAFTER = "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
# The Hub's tree at the pinned revisions (2026-12-21): each file's LFS SHA-256 and size. AtomicChat's main
# (9186e7a5) changed only the README since b2a70d8f, the revision the 1214 research packed.
HUB = {
    SHARD.format(1): ("6dc8ea53ac8d2a3db43aee954b80b13f6e43c3cc2ed6f33d0bdf8fad1c7f8fff", 5779232),
    SHARD.format(2): ("88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84", 455086304),
    SHARD.format(3): ("b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93", 110595290592),
    SHARD.format(4): ("fe767d9528510fe33c1b41b0580cfbb66cfdbb8c1cae5c203542ca7bcc02fc09", 37857465952),
    SHARD.format(5): ("fedaafc99b59a9366ea97a25bc9bc00e5c8e117fa1f6ce939f4921e0781f9417", 37282531776),
    SHARD.format(6): ("94fe94bf30a2060355cec24645aa635e69752cea93a301b1b2160b635233a0e3", 36755743168),
    SHARD.format(7): ("5b00bbff550918c9e641b0260678b601293c1c344ab7e3bb3cc1fe261d45f50e", 26039645760),
    DRAFTER: ("adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887", 7976914912),
}
HF_LIMIT = 50 * 1000 * 1000 * 1000  # huggingface_hub's MAX_HTTP_DOWNLOAD_SIZE (constants.py at 2.4.0)


def test_the_1214_build_is_pinned_to_the_hubs_files() -> None:
    assert (BUILD.model, BUILD.served, BUILD.repo) == ("deepseek41-1214", "DeepSeek-V4.1-Flash-1214", REPO)
    assert re.fullmatch(r"[0-9a-f]{40}", BUILD.revision or "")
    assert [name for _, _, name in pinned(BUILD)] == [SHARD.format(i) for i in range(1, 8)]
    assert [name for _, _, name in pinned(BUILD, "shared_files")] == [DRAFTER]
    for sha, size, name in [*pinned(BUILD), *pinned(BUILD, "shared_files")]:
        assert (sha, size) == HUB[name], name
    assert BUILD.options["file_sources"] == {DRAFTER: f"{DRAFTER_REPO}@d84dcdef7b153330554f89c54070152486b12b8f"}
    assert BUILD.options["dspark"] == DRAFTER
    assert "engram" not in BUILD.options and "engram_meta" not in BUILD.options
    assert sum(size for size in (size for _, size in HUB.values())) // 1_000_000_000 == 256  # about 257 GB of files


def test_the_1214_build_takes_the_1017_sets_settings() -> None:
    # the same geometry and expert allocation (docs/engines/strata.md): the pack's drafter settings, the run config's
    # options and the 2.00 bpw expert profile are those of the 1017 sets, in a folder of its own
    for build in BUILDS:
        for option in ("arch", "drafter_args", "expert_profile", "model_title", *SCRIPT_OPTIONS.values()):
            assert BUILD.options[option] == build.options[option], option
    assert {Path(BUILD.folder).parent, Path(str(BUILD.options["shared_folder"])).parent} == {Path("deepseek41-1214")}
    assert all(Path(build.folder).parent != Path(BUILD.folder).parent for build in BUILDS)


def packer(tmp_path: Path) -> list[str]:
    folder, common = model_dir(tmp_path, BUILD), shared(tmp_path, BUILD)
    return [
        "env", "-C", str(st_src(tmp_path)), str(st_py(tmp_path)), "tools/dsv41/pack_gguf.py",
        "--model", str(folder / "IQ2_XXS"),
        "--shards", *(Path(SHARD.format(i)).name for i in range(1, 8)),
        "--dspark-gguf", f"{common}/{DRAFTER}", "--dspark-noise-token", "128799", "--dspark-markov-rank", "256",
        "--out", str(pack_dir(tmp_path, BUILD)),
    ]  # fmt: skip


def scripted(m: Machine, tmp_path: Path) -> None:
    """Each program's work in a real install of the set, its drafter and its pack (the checkout, the environment and
    the engine are there)."""
    m.commands.answer(["git", "-C", str(st_src(tmp_path)), "rev-parse", "HEAD"], f"{st_ref()}\n", repeat=True)
    hf = str(base(tmp_path) / "venv" / "bin" / "hf")
    for folder, files in ((shared(tmp_path, BUILD), pinned(BUILD, "shared_files")), (model_dir(tmp_path, BUILD),
                                                                                      pinned(BUILD))):  # fmt: skip
        for sha, size, name in files:
            repo, _, revision = engine(m).source_of(BUILD, name).partition("@")
            target, part = folder / name, Path(f"{folder / name}.part")
            m.commands.run_returns(
                [hf, "download", repo, name, "--revision", revision, "--local-dir", str(folder)],
                0,
                effect=lambda target=target, size=size: put_sized(m, target, size, disk=False),
            )
            curl = ["curl", "-fL", "--progress-bar", "--connect-timeout", "30", "--speed-limit", "100000",
                    "--speed-time", "120", "-C", "-", "-o", str(part),
                    f"https://huggingface.co/{repo}/resolve/{revision}/{name}"]  # fmt: skip
            m.commands.run_returns(curl, 0, effect=lambda part=part, size=size: put_sized(m, part, size, disk=False))
            m.commands.answer(["sha256sum"], f"{sha}  -\n", input_file=target, repeat=True)
    pack = pack_dir(tmp_path, BUILD)
    m.commands.run_returns(["rm", "-rf", str(pack)], 0, effect=lambda: m.files.delete_tree(pack))
    m.commands.run_returns(packer(tmp_path), 0, effect=lambda: m.files.add_dir(pack))
    profile, copy = st_src(tmp_path) / "data" / "dsv41" / "profile-2.00.bin", pack / "expert-profile.bin"
    m.commands.run_returns(["cp", str(profile), str(copy)], 0, effect=lambda: put(m, copy, "profile", disk=False))
    info = ["env", f"LD_LIBRARY_PATH={st_exe(tmp_path).parent}", str(st_exe(tmp_path)), "--pack-info", "--pack",
            str(pack)]  # fmt: skip
    m.commands.run_returns(info, 0, stdout=PACK_INFO)


def st_ref() -> str:
    return registry().engines["strata"].pins["ref"]


def test_a_real_install_fetches_the_set_and_packs_all_seven_shards(tmp_path: Path) -> None:
    m = home_machine(tmp_path, {"PATH": "/usr/bin"})
    installed(m, tmp_path, BUILD, without=("set", "shared", "pack"))
    scripted(m, tmp_path)
    strata = engine(m)

    assert strata.need_gb(BUILD) == 256 + 5
    strata.install(BUILD)

    runs = [run.argv for run in m.commands.runs]
    fetched = [argv[3] for argv in runs if argv[1:2] == ["download"]]
    curled = [argv[-1].rsplit("/", 1)[-1] for argv in runs if argv[0] == "curl"]
    assert fetched == [DRAFTER, *(SHARD.format(i) for i in (1, 2, 4, 5, 6, 7))]
    assert curled == [Path(SHARD.format(3)).name]  # above huggingface_hub's plain-HTTP limit, as 1017's Engram is
    assert [name for name, (_, size) in HUB.items() if size > HF_LIMIT] == [SHARD.format(3)]
    assert [argv for argv in runs if "tools/dsv41/pack_gguf.py" in argv] == [packer(tmp_path)]
    stamp = pack_dir(tmp_path, BUILD) / ".spark-llm-pack"
    assert m.files.read_text(stamp) == pack_want(BUILD)
    assert strata.missing(BUILD) == [] and strata.need_gb(BUILD) == 5
    assert m.files.is_file(model_dir(tmp_path, BUILD) / "IQ2_XXS" / ".spark-llm-verified")


def test_a_set_moved_aside_is_linked_from_and_the_install_completes(tmp_path: Path) -> None:
    # Review of Task 32 round 2, M1: the set moved aside (atomic-iq2xxs.old, a backup or to force a clean install)
    # still holds the seven shards, hashed. The install links each from there instead of downloading it again, and the
    # link, in the set's IQ2_XXS/, must lead from that folder: `../../atomic-iq2xxs.old/IQ2_XXS/<shard>`. As the
    # oracle's `../<set>/<name>` it would dangle, and every install would fail with "missing" until the old set went.
    m = home_machine(tmp_path, {"PATH": "/usr/bin"})
    installed(m, tmp_path, BUILD, without=("set", "pack"))
    folder, old = model_dir(tmp_path, BUILD), model_dir(tmp_path, BUILD).with_name("atomic-iq2xxs.old")
    for sha, size, name in pinned(BUILD):
        put_sized(m, old / name, size, disk=False)
        vouch(m, old / name, sha, size, disk=False)
    scripted(m, tmp_path)
    for _, _, name in pinned(BUILD):
        link, points = folder / name, Path("../..") / old.name / name

        def linked(link: Path = link, points: Path = points) -> None:
            m.files.add_symlink(link, points)

        m.commands.run_returns(["ln", "-s", str(points), str(link)], 0, effect=linked)
    strata = engine(m)

    assert strata.need_gb(BUILD) == 5  # the shards are found in the old folder (its glob), so only the pack is new
    strata.install(BUILD)

    runs = [run.argv for run in m.commands.runs]
    assert [argv for argv in runs if argv[0] == "ln"] == [
        ["ln", "-s", f"../../atomic-iq2xxs.old/{name}", str(folder / name)] for _, _, name in pinned(BUILD)
    ]
    assert not any(argv[1:2] == ["download"] and argv[3].startswith("IQ2_XXS/") for argv in runs)
    assert not any(argv[0] == "curl" for argv in runs)
    for _, _, name in pinned(BUILD):
        assert m.files.resolve(folder / name) == old / name
    assert strata.missing(BUILD) == [] and m.files.read_text(
        pack_dir(tmp_path, BUILD) / ".spark-llm-pack"
    ) == pack_want(BUILD)


def test_a_dry_run_install_shows_the_pack_command(tmp_path: Path) -> None:
    m = home_machine(tmp_path, dry_run=True)
    installed(m, tmp_path, BUILD, without=("set", "shared", "pack"))
    m.commands.answer(["git", "-C", str(st_src(tmp_path)), "rev-parse", "HEAD"], f"{st_ref()}\n")

    engine(m).install(BUILD)

    said = rendered(m.console.lines)
    folder = model_dir(tmp_path, BUILD)
    part = f"{folder}/{SHARD.format(3)}.part"
    assert (
        f"curl -fL -C - -o {part} https://huggingface.co/{REPO}/resolve/{BUILD.revision}/{SHARD.format(3)}   "
        f"(until it has {HUB[SHARD.format(3)][1]} bytes; then mv {part} {folder}/{SHARD.format(3)})"
    ) in said
    assert " ".join(packer(tmp_path)) in said
    assert "--engram" not in said and m.commands.runs == []


def test_the_run_config_is_written_for_the_1214_set(tmp_path: Path) -> None:
    m = home_machine(tmp_path)
    installed(m, tmp_path, BUILD)
    strata = engine(m)
    script = strata.run_config_script(BUILD).script
    log = base(tmp_path) / "logs" / "strata-deepseek41-1214.log"

    assert strata.run_config_args(BUILD, "1048576") == [
        str(st_exe(tmp_path)), str(pack_dir(tmp_path, BUILD)), "1048576", "DeepSeek-V4.1-Flash-1214", str(log), "8000",
        str(st_src(tmp_path)),
    ]  # fmt: skip
    assert script == engine(m).run_config_script(BUILDS[0]).script  # the 1017 sets' run config, byte for byte
    assert strata.config_path(BUILD) == st_dir(tmp_path) / "spark-llm-deepseek41-1214.json"
    assert strata.missing(BUILD) == [] and strata.context(BUILD) == "1048576"
    m.commands.answer(["git", "-C", str(st_src(tmp_path)), "rev-parse", "HEAD"], f"{st_ref()}\n")
    assert strata.run_config(BUILD, Prepared("1048576"), launch=None)["gguf"] == SHARD.format(1)  # type: ignore[arg-type]


def test_the_run_record_names_the_last_shard_by_its_number(tmp_path: Path) -> None:
    # The oracle records a 1017 set's last file as shard4_sha256, shard 4 of its four (write_active, spark-llm.sh 1587),
    # and the 1017 builds keep that key (test_state.py compares their records with the oracle's). 1214's last file is
    # shard 7 of seven, so its record says shard7_sha256 (review of Task 32 round 2, N3), with no shard4_sha256.
    m = home_machine(tmp_path)
    installed(m, tmp_path, BUILD)
    m.commands.answer(["git", "-C", str(st_src(tmp_path)), "rev-parse", "HEAD"], f"{st_ref()}\n", repeat=True)
    strata = engine(m)

    record = strata.run_config(BUILD, Prepared("1048576"), launch=None)  # type: ignore[arg-type]
    old = strata.run_config(BUILDS[0], Prepared("1048576"), launch=None)  # type: ignore[arg-type]

    assert record["shard7_sha256"] == HUB[SHARD.format(7)][0] and "shard4_sha256" not in record
    assert list(record) == [key.replace("shard4", "shard7") for key in old]  # the same fields, in the same order
    assert old["shard4_sha256"] == pinned(BUILDS[0])[-1][0]


@pytest.mark.parametrize("hook", ["need_gb", "install"])
def test_shards_in_more_than_one_folder_are_refused(hook: str, tmp_path: Path) -> None:
    # Strata's pack tool reads the shards of one folder (--model), so a set split over two cannot be packed
    files = [*BUILD.options["files"][:-1], str(BUILD.options["files"][-1]).replace("IQ2_XXS/", "other/")]  # type: ignore[index]
    split = BUILD.model_copy(update={"options": {**BUILD.options, "files": files}})
    m = home_machine(tmp_path)

    with pytest.raises(SparkLlmError) as raised:
        getattr(engine(m), hook)(split)

    assert str(raised.value) == (
        "the strata build of deepseek41-1214 names its shards in more than one folder (IQ2_XXS, other): Strata's pack "
        "tool reads the shards of one folder"
    )
    assert m.commands.calls == []


def test_the_1017_sets_pack_as_before(tmp_path: Path) -> None:
    # their shards are at the top of their folders and they name an Engram and its metadata: --model is the folder
    # itself and --engram and --engram-meta come before the drafter, as st_pack has them (test_install compares the
    # whole install with the oracle's)
    for build in BUILDS:
        assert all("/" not in name for _, _, name in pinned(build))
        assert {"engram", "engram_meta"} <= set(build.options)
    m = home_machine(tmp_path, dry_run=True)
    build = BUILDS[0]
    installed(m, tmp_path, build, without=("pack",))
    m.commands.answer(["git", "-C", str(st_src(tmp_path)), "rev-parse", "HEAD"], f"{st_ref()}\n")

    engine(m).install(build)

    common, folder = shared(tmp_path, build), model_dir(tmp_path, build)
    assert (
        f" tools/dsv41/pack_gguf.py --model {folder} --shards "
        f"{' '.join(name for _, _, name in pinned(build))} --engram {common}/{build.options['engram']} "
        f"--engram-meta {common}/{build.options['engram_meta']} --dspark-gguf {common}/{build.options['dspark']} "
        f"--dspark-noise-token 128799 --dspark-markov-rank 256 --out {pack_dir(tmp_path, build)}"
    ) in rendered(m.console.lines)
