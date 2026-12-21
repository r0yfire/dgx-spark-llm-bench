"""curl, plain and resumable, and one pinned file linked or fetched (spark-llm.sh st_curl 614-624, st_fetch
625-640)."""

import hashlib
import os
import shlex
from collections.abc import Callable
from pathlib import Path

import pytest

from spark_llm.core.downloads import VERIFIED, Downloads, split_source
from spark_llm.errors import SparkLlmError
from tests.fakes import MemoryFiles
from tests.unit.machine import HOME, machine
from tests.unit.oracle_shell import BASE as ORACLE_BASE
from tests.unit.oracle_shell import call
from tests.unit.test_downloads.helpers import (
    HF,
    SHA,
    STAT,
    STAT_ENV,
    build,
    oracle_machine,
    oracle_run,
    oracle_shown,
    shown,
    strata_files,
)

# ---------------------------------------------------------------- curl, plain and resumable

PART_CURL = [
    "curl", "-fL", "--progress-bar", "--connect-timeout", "30", "--speed-limit", "100000", "--speed-time", "120",
]  # fmt: skip


def resumable_argv(dest: Path, url: str) -> list[str]:
    return [*PART_CURL, "-C", "-", "-o", f"{dest}.part", url]


def test_fetch_is_one_curl() -> None:
    m = machine()
    dest = HOME / "tensorfold" / "tf.tar.gz"
    m.commands.run_returns(["curl", "-fsSL", "-o", str(dest), "https://example.org/tf.tar.gz"], 22)

    failed = Downloads(m.ctx).fetch("https://example.org/tf.tar.gz", dest)
    fetched = Downloads(m.ctx).fetch("https://example.org/tf.tar.gz", dest)

    assert (failed, fetched) == (False, True)
    assert [run.check for run in m.commands.runs] == [False, False]


def test_fetch_with_a_size_is_st_curl_with_or_without_resume() -> None:
    # The Interfaces: `fetch(url, dest, *, resume=False, size=None)`, "with size: as st_curl" (review of Task 11, F2).
    m = machine()
    dest = HOME / "models" / "shared" / "engram.gguf"
    m.files.add_dir(dest.parent)
    url = "https://example.org/engram.gguf"
    part = Path(f"{dest}.part")
    m.commands.run_returns(resumable_argv(dest, url), 0, effect=_grow(m.files, part, 10))
    m.commands.run_returns(resumable_argv(dest, url), 0, effect=_grow(m.files, part, 20))

    by_size = Downloads(m.ctx).fetch(url, dest, size=10)
    m.files.remove(dest)
    by_both = Downloads(m.ctx).fetch(url, dest, resume=True, size=20)

    assert (by_size, by_both) == (True, True)
    assert [run.argv for run in m.commands.runs] == [resumable_argv(dest, url)] * 2
    assert m.files.size(dest) == 20 and not m.files.exists(part)


def test_fetch_refuses_resume_without_a_size() -> None:
    # The oracle's one resumable download is st_curl (`curl ... -C -`, spark-llm.sh 620), always with the pinned size;
    # its other downloads (679, 863, 933) are plain `curl -fsSL -o`. A resume without a size has no oracle form.
    m = machine()

    with pytest.raises(ValueError, match=r"pinned size.*spark-llm\.sh 614-624"):
        Downloads(m.ctx).fetch("https://example.org/a", HOME / "a", resume=True)
    assert m.commands.calls == []


def _grow(files: MemoryFiles, part: Path, size: int) -> Callable[[], None]:
    def effect() -> None:
        files.remove(part)
        files.add_file(part, size=size)

    return effect


def test_fetch_loops_until_the_pinned_size() -> None:
    # spark-llm.sh 618-623: curl -C - until the .part file has the pinned size, 20 s after each break, then mv.
    m = machine()
    dest = HOME / "models" / "shared" / "engram.gguf"
    part = Path(f"{dest}.part")
    m.files.add_dir(dest.parent)
    url = "https://huggingface.co/org/repo/resolve/abc/engram.gguf"
    m.commands.run_returns(resumable_argv(dest, url), 18, effect=_grow(m.files, part, 400))
    m.commands.run_returns(resumable_argv(dest, url), 56, effect=_grow(m.files, part, 700))
    m.commands.run_returns(resumable_argv(dest, url), 0, effect=_grow(m.files, part, 1000))

    fetched = Downloads(m.ctx).fetch(url, dest, resume=True, size=1000)

    assert fetched
    assert [run.argv for run in m.commands.runs] == [resumable_argv(dest, url)] * 3
    assert m.clock.sleeps == [20, 20]
    assert (m.files.size(dest), m.files.exists(part)) == (1000, False)
    assert m.commands.unused() == []


def test_fetch_resumes_without_a_curl_when_the_part_is_complete() -> None:
    m = machine()
    dest = HOME / "models" / "shared" / "engram.gguf"
    m.files.add_file(Path(f"{dest}.part"), size=1000)

    Downloads(m.ctx).fetch("https://example.org/engram.gguf", dest, resume=True, size=1000)

    assert m.commands.runs == []
    assert m.files.size(dest) == 1000


def test_fetch_gives_up_after_40_breaks() -> None:
    m = machine()
    dest = HOME / "models" / "shared" / "engram.gguf"
    m.files.add_dir(dest.parent)
    url = "https://example.org/engram.gguf"
    m.commands.run_returns(resumable_argv(dest, url), 56, repeat=True)

    with pytest.raises(SparkLlmError) as raised:
        Downloads(m.ctx).fetch(url, dest, resume=True, size=1000)

    assert str(raised.value) == "the download of engram.gguf broke off 40 times: run --install again to resume it"
    assert (len(m.commands.runs), m.clock.sleeps) == (40, [20] * 40)


def test_fetch_refuses_a_larger_part() -> None:
    m = machine()
    dest = HOME / "models" / "shared" / "engram.gguf"
    m.files.add_file(Path(f"{dest}.part"), size=1001)

    with pytest.raises(SparkLlmError) as raised:
        Downloads(m.ctx).fetch("https://example.org/engram.gguf", dest, resume=True, size=1000)

    assert str(raised.value) == (
        f"{dest}.part is larger than the pinned file (1000 bytes): delete it and run --install again"
    )
    assert m.commands.runs == []
    assert m.files.exists(Path(f"{dest}.part")) and not m.files.exists(dest)


def test_fetch_under_dry_run_prints_the_oracles_lines() -> None:
    # spark-llm.sh 617, verbatim (three spaces before the parenthesis); a plain fetch is its `run curl` line.
    m = oracle_machine()
    dest = Path(ORACLE_BASE) / "models" / "deepseek41" / "shared" / "engram.gguf"
    url = "https://huggingface.co/org/repo/resolve/abc/engram.gguf"

    Downloads(m.ctx).fetch(url, dest, resume=True, size=1000)
    Downloads(m.ctx).fetch(url, dest)

    assert shown(m) == [
        ("info", f"+ curl -fL -C - -o {dest}.part {url}   (until it has 1000 bytes; then mv {dest}.part {dest})"),
        ("info", f"+ curl -fsSL -o {dest} {url}"),
    ]
    assert m.clock.sleeps == []


# ---------------------------------------------------------------- one pinned file: link it or fetch it

SETS = Path(ORACLE_BASE) / "models" / "deepseek41"


def test_link_or_fetch_downloads_one_pinned_file_as_st_fetch_does() -> None:
    b = build("deepseek41", "strata")
    sha, size, name = strata_files("deepseek41")[0]
    m = oracle_machine()
    status, output = oracle_run(f"DRY=1; {call('st_fetch', b.model, str(SETS / 'ista-iq2xxs'), sha, str(size), name)}")

    Downloads(m.ctx).link_or_fetch(
        SETS / "ista-iq2xxs", name, sha, size, source=f"{b.repo}@{b.revision}", siblings=[], resume=False
    )

    assert status == 0
    assert shown(m) == oracle_shown(output)
    assert shown(m)[-1] == (
        "info",
        f"+ {ORACLE_BASE}/venv/bin/hf download {b.repo} {name} --revision {b.revision} --local-dir {SETS}/ista-iq2xxs",
    )


def test_link_or_fetch_with_resume_is_st_curl() -> None:
    # The Engram: above huggingface_hub's 50 GB limit for plain HTTP, so curl from the resolve URL (spark-llm.sh 637).
    b = build("deepseek41", "strata")
    engram, sources, shared_files = b.options["engram"], b.options["file_sources"], b.options["shared_files"]
    assert isinstance(engram, str) and isinstance(sources, dict) and isinstance(shared_files, list)
    [(sha, size, _)] = [line.split(" ", 2) for line in shared_files if line.endswith(f" {engram}")]
    folder = Path(ORACLE_BASE) / "models" / str(b.options["shared_folder"])
    m = oracle_machine()
    status, output = oracle_run(f"DRY=1; {call('st_fetch', b.model, str(folder), sha, size, engram)}")

    Downloads(m.ctx).link_or_fetch(folder, engram, sha, int(size), source=sources[engram], siblings=[], resume=True)

    assert status == 0
    assert shown(m) == oracle_shown(output)
    assert shown(m)[0][1].startswith(f"Downloading {engram} (110 GB) from ISTA-DASLab/")


def test_link_or_fetch_links_a_file_a_sibling_set_holds(tmp_path: Path) -> None:
    # spark-llm.sh 631-635: a shard both sets share, hashed in one set's folder, is linked into the other's.
    home = tmp_path / "home"
    sets = home / "spark-llm" / "models" / "deepseek41"
    sha_data = b"shard one\n"
    sha = hashlib.sha256(sha_data).hexdigest()
    name = "shard-00001.gguf"
    for folder in ("atomic-iq2xxs", "ista-iq2xxs", "zz-linked"):
        (sets / folder).mkdir(parents=True)
    (sets / "ista-iq2xxs" / name).write_bytes(sha_data)
    os.utime(sets / "ista-iq2xxs" / name, (1_700_000_000, 1_700_000_000))
    (sets / "ista-iq2xxs" / VERIFIED).write_text(f"{sha} {len(sha_data)} 1700000000 {name}\n")
    (sets / "zz-linked" / name).symlink_to(Path("..") / "ista-iq2xxs" / name)  # a link is never linked to
    env = {**STAT_ENV, "HOME": str(home)}
    target = sets / "atomic-iq2xxs"
    status, output = oracle_run(
        f"DRY=1; {call('st_fetch', 'deepseek41-abl', str(target), sha, str(len(sha_data)), name)}", env, STAT
    )
    m = machine({"HOME": str(home), "SPARK_LLM_HOME": str(home / "spark-llm")}, dry_run=True)
    m.files.add_file(sets / "ista-iq2xxs" / name, sha_data, mtime=1_700_000_000.0)
    m.files.add_file(sets / "ista-iq2xxs" / VERIFIED, f"{sha} {len(sha_data)} 1700000000 {name}\n")
    m.files.add_symlink(sets / "zz-linked" / name, Path("..") / "ista-iq2xxs" / name)
    m.files.add_dir(target)
    siblings = [sets / "atomic-iq2xxs", sets / "ista-iq2xxs", sets / "zz-linked"]  # the glob, this set included

    downloads = Downloads(m.ctx)
    downloads.link_or_fetch(target, name, sha, len(sha_data), source="org/x@abc", siblings=siblings, resume=False)

    assert status == 0
    assert shown(m) == oracle_shown(output)
    assert shown(m) == [
        ("say", f"Linking {name} from ista-iq2xxs (the same file)"),
        ("info", f"+ ln -s ../ista-iq2xxs/{name} {target}/{name}"),
    ]


def test_link_or_fetch_links_in_a_real_run() -> None:
    m = machine()
    sets = HOME / "models" / "deepseek41"
    m.files.add_file(sets / "ista" / "a.gguf", size=4, mtime=1_700_000_000.0)
    m.files.add_file(sets / "ista" / VERIFIED, f"{SHA} 4 1700000000 a.gguf\n")
    siblings = [sets / "atomic", sets / "ista"]

    Downloads(m.ctx).link_or_fetch(sets / "atomic", "a.gguf", SHA, 4, source="o/r@x", siblings=siblings, resume=False)

    [run] = m.commands.runs
    assert run.argv == ["ln", "-s", "../ista/a.gguf", f"{sets}/atomic/a.gguf"]
    assert m.files.is_dir(sets / "atomic")  # mkdir -p of the file's folder, in a real run


@pytest.mark.parametrize(
    ("name", "points"),
    [
        ("a.gguf", "../old/a.gguf"),  # the oracle's `../<set>/<name>`, byte for byte
        ("IQ2_XXS/a.gguf", "../../old/IQ2_XXS/a.gguf"),  # 1214's shards
        ("x/y/a.gguf", "../../../old/x/y/a.gguf"),
    ],
)
def test_link_or_fetch_links_from_the_links_own_folder(name: str, points: str) -> None:
    # A link is read from the folder it is in: one in a subfolder of the set (1214's IQ2_XXS/) needs one `../` more
    # per folder, or it dangles (review of Task 32 round 2, M1: a set moved aside, then installed again). For a name
    # with no folder in it, the link is the oracle's (spark-llm.sh 634), as test_shards_linked_from_other_set shows.
    m = machine()
    sets = HOME / "models" / "deepseek41-1214"
    m.files.add_file(sets / "old" / name, size=4, mtime=1_700_000_000.0)
    m.files.add_file((sets / "old" / name).parent / VERIFIED, f"{SHA} 4 1700000000 {Path(name).name}\n")
    target = sets / "atomic"

    Downloads(m.ctx).link_or_fetch(target, name, SHA, 4, source="o/r@x", siblings=[target, sets / "old"], resume=False)

    [run] = m.commands.runs
    assert run.argv == ["ln", "-s", points, f"{target}/{name}"]
    assert Path(os.path.normpath((target / name).parent / points)) == sets / "old" / name  # where it leads


@pytest.mark.parametrize("sibling", ["unverified", "other-size", "none"])
def test_link_or_fetch_downloads_when_no_sibling_vouches_for_it(sibling: str) -> None:
    m = machine()
    sets = HOME / "models" / "deepseek41"
    if sibling != "none":
        m.files.add_file(sets / "ista" / "UD/a.gguf", size=4 if sibling == "unverified" else 5, mtime=1_700_000_000.0)
        if sibling == "other-size":
            m.files.add_file(sets / "ista" / "UD" / VERIFIED, f"{SHA} 5 1700000000 a.gguf\n")
    target = sets / "atomic"

    Downloads(m.ctx).link_or_fetch(
        target, "UD/a.gguf", SHA, 4, source="org/repo@rev", siblings=[sets / "ista"], resume=False
    )

    [run] = m.commands.runs
    assert run.argv == [HF, "download", "org/repo", "UD/a.gguf", "--revision", "rev", "--local-dir", str(target)]
    assert m.console.texts("say") == ["Downloading UD/a.gguf from org/repo at rev"]
    assert m.files.is_dir(target / "UD")  # dirname "$d/$n"


def test_link_or_fetch_never_links_to_a_sibling_that_holds_only_a_link() -> None:
    # `[ ! -L "$o/$n" ]`: a set that links the file from elsewhere is not a source, even when the file it reaches is
    # vouched for; nor is the set being filled.
    m = machine()
    sets = HOME / "models" / "deepseek41"
    m.files.add_file(sets / "store" / "a.gguf", size=4, mtime=1_700_000_000.0)
    m.files.add_file(sets / "store" / VERIFIED, f"{SHA} 4 1700000000 a.gguf\n")
    m.files.add_symlink(sets / "linked" / "a.gguf", Path("../store/a.gguf"))
    target = sets / "atomic"
    siblings = [target, sets / "linked"]

    Downloads(m.ctx).link_or_fetch(target, "a.gguf", SHA, 4, source="org/repo@rev", siblings=siblings, resume=False)

    [run] = m.commands.runs
    assert run.argv[:3] == [HF, "download", "org/repo"]
    assert Downloads(m.ctx).verified(sets / "linked", "a.gguf", SHA, 4)  # it would have qualified but for the link


def test_link_or_fetch_removes_a_dangling_link_then_fetches() -> None:
    m = machine(dry_run=True)
    target = HOME / "models" / "deepseek41" / "atomic"
    m.files.add_symlink(target / "a.gguf", Path("../ista/gone.gguf"))

    Downloads(m.ctx).link_or_fetch(target, "a.gguf", SHA, 4, source="org/repo@rev", siblings=[], resume=False)

    assert shown(m) == [
        ("info", f"+ rm -f {target}/a.gguf"),
        ("say", "Downloading a.gguf from org/repo at rev"),
        ("info", f"+ {HF} download org/repo a.gguf --revision rev --local-dir {target}"),
    ]


def test_link_or_fetch_leaves_a_file_that_is_there() -> None:
    m = machine()
    target = HOME / "models" / "deepseek41" / "atomic"
    m.files.add_file(target / "a.gguf", size=1)  # any size: st_verify checks it afterwards

    Downloads(m.ctx).link_or_fetch(target, "a.gguf", SHA, 4, source="org/repo@rev", siblings=[], resume=True)

    assert (m.commands.calls, m.console.lines) == ([], [])


def test_split_source_is_the_oracles_expansions() -> None:
    # ${spec%%@*} and ${spec#*@}: the repo before the first @, the revision after it (the whole text without one).
    for spec in ("org/repo@abc", "org/repo@a@b", "org/repo", "org/repo@"):
        status, output = oracle_run(f'spec={shlex.quote(spec)}; printf "%s|%s" "${{spec%%@*}}" "${{spec#*@}}"')
        assert status == 0
        assert split_source(spec) == tuple(output.split("|"))
