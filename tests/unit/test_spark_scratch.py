"""The scratch state (tests/spark/scratch.py; review of Task 29, F6, and its re-review, N2 and N8): an overlay mount
whose read-only lower layer is the real state folder, prepared so that nothing run on it can reach the real state.

An overlay mount needs Linux and root, so here a full copy of the lower layer stands in for the merged mount: what
overlay gives (every write lands in the upper layer) a copy gives too. What these tests check is what the overlay
cannot give by itself, and the harness must: a link out of the state that a write could follow is refused; every
absolute reference into the real state (links, venv shebangs, pyvenv.cfg, .pth files, editable finders) is rewritten
in the scratch to the scratch's own path, so its venvs and tools are its own; only the run markers at the top level are
hidden. Each of the re-review's three attacks leaves the real state byte-identical. The overlay itself is checked on the
Spark, in tests/integration/test_scratch_overlay.py."""

import ensurepip
import hashlib
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from tests.spark import scratch


def digest(root: Path) -> dict[str, str]:
    """Every entry under `root`, links not followed: a file's SHA-256, a link's target, a folder's mark."""
    found = {}
    for folder, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(folder) / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                found[rel] = "link:" + os.readlink(path)
            elif path.is_dir():
                found[rel] = "dir"
            else:
                found[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


SYSTEM_PYTHON = "/usr/bin/python3"  # root's, outside /home: a venv's link to it may stay (a file no one here can write)


def system_venv(venv: Path, *, pip: bool = True) -> None:
    """A venv on the system's python3, as a state's engine makes one: its bin/python links to a file no one here can
    write, outside /home. With pip: its own ensurepip, or else the pip wheel this interpreter bundles (Ubuntu's
    python3 has no ensurepip without python3-venv)."""
    if pip and subprocess.run([SYSTEM_PYTHON, "-m", "venv", str(venv)], capture_output=True).returncode == 0:
        return
    shutil.rmtree(venv, ignore_errors=True)
    subprocess.run([SYSTEM_PYTHON, "-m", "venv", "--without-pip", str(venv)], check=True, capture_output=True)
    if pip:
        bundled = next((Path(ensurepip.__file__).parent / "_bundled").glob("pip-*.whl"))
        subprocess.run(
            [str(venv / "bin" / "python"), f"{bundled}/pip", "install", "--no-index", "--no-cache-dir",
             "--disable-pip-version-check", str(bundled)],
            check=True, capture_output=True,
        )  # fmt: skip


def stand_in(lower: Path, merged: Path) -> None:
    """What the overlay mount shows at `merged`: the lower layer's tree (here a copy, links kept as links)."""
    shutil.copytree(lower, merged, symlinks=True)


def make_state(root: Path) -> None:
    (root / "models" / "m").mkdir(parents=True)
    (root / "models" / "m" / "config.json").write_text("{}")
    (root / "models" / "m" / "w.safetensors").write_bytes(b"w" * 4096)
    (root / "models" / "shard").symlink_to("m/w.safetensors")  # relative, inside: kept as it is
    (root / "models" / "link-run-sh-reads").symlink_to(root / "models" / "m")  # absolute, inside: retargeted
    (root / "velogb10").mkdir()
    (root / "velogb10" / "velogb10-v0.8.1.tar.gz").write_bytes(b"t" * 4096)
    for left in (".api_key", ".active", ".active.json", ".velogb10.pid", ".bench.lock"):
        (root / left).write_text("x\n")
    for kept in ("logs", "results", "speed"):
        (root / kept).mkdir()
        (root / kept / "x").write_text("x")
    (root / "polystrata" / "logs").mkdir(parents=True)  # a folder named like a hidden one, deeper: kept (N8)
    (root / "polystrata" / "logs" / "build.log").write_text("built\n")
    (root / "polystrata" / "notes.pid").write_text("not a PID file of ours\n")


@pytest.fixture
def state(tmp_path: Path) -> Path:
    lower = tmp_path / "spark-llm"
    lower.mkdir()
    make_state(lower)
    return lower


def test_prepare_hides_only_the_run_markers_at_the_top(state: Path, tmp_path: Path) -> None:
    merged = tmp_path / "merged"
    stand_in(state, merged)

    prepared = scratch.prepare(state, merged)

    assert sorted(prepared.hidden) == [".active", ".active.json", ".api_key", ".bench.lock", ".velogb10.pid"]
    for gone in prepared.hidden:
        assert not (merged / gone).exists()
    for kept in ("logs/x", "results/x", "speed/x", "polystrata/logs/build.log", "polystrata/notes.pid"):
        assert (merged / kept).exists(), kept


def test_prepare_retargets_an_absolute_link_into_the_state(state: Path, tmp_path: Path) -> None:
    merged = tmp_path / "merged"
    stand_in(state, merged)

    prepared = scratch.prepare(state, merged)

    assert os.readlink(merged / "models" / "link-run-sh-reads") == str(merged / "models" / "m")
    assert os.readlink(merged / "models" / "shard") == "m/w.safetensors"
    assert prepared.links == ["models/link-run-sh-reads"]


def test_attack_a_folder_link_out_of_the_state_is_refused(state: Path, tmp_path: Path) -> None:
    """Re-review N2(a): `models/deepseek41 -> /mnt/data/deepseek41` would let a byte flip in the scratch write the real
    weights. The scratch is refused, naming the link, and nothing is changed anywhere."""
    outside = tmp_path / "data" / "deepseek41"
    outside.mkdir(parents=True)
    (outside / "shard.gguf").write_bytes(b"d" * 4096)
    (state / "models" / "deepseek41").symlink_to(outside)
    merged = tmp_path / "merged"
    stand_in(state, merged)
    before, outside_before = digest(state), digest(outside)

    with pytest.raises(scratch.ScratchError, match="models/deepseek41"):
        scratch.prepare(state, merged)

    assert digest(state) == before and digest(outside) == outside_before


def test_a_link_to_a_file_no_one_here_can_write_is_kept_and_listed(state: Path, tmp_path: Path) -> None:
    """A venv's bin/python links to the system interpreter: outside the scratch, but no one here can write it, and it
    is not under /home, the state or its parent. It stays, and the evidence lists it."""
    (state / "venv" / "bin").mkdir(parents=True)
    (state / "venv" / "bin" / "python3").symlink_to(SYSTEM_PYTHON)
    merged = tmp_path / "merged"
    stand_in(state, merged)

    prepared = scratch.prepare(state, merged)

    assert os.readlink(merged / "venv" / "bin" / "python3") == SYSTEM_PYTHON
    assert set(prepared.read_only_targets) <= {SYSTEM_PYTHON, os.path.realpath(SYSTEM_PYTHON)}
    assert prepared.read_only_targets


def test_a_link_to_a_file_this_user_can_write_outside_is_refused(state: Path, tmp_path: Path) -> None:
    """A venv on an interpreter this user can write (Homebrew's, uv's under $HOME) is not the scratch's own."""
    writable = tmp_path / "interpreters" / "python3.15"
    writable.parent.mkdir()
    writable.write_bytes(b"#!/bin/sh\n")
    (state / "venv" / "bin").mkdir(parents=True)
    (state / "venv" / "bin" / "python3").symlink_to(writable)
    merged = tmp_path / "merged"
    stand_in(state, merged)

    with pytest.raises(scratch.ScratchError, match=r"venv/bin/python3 -> .*python3.15: lands in the state's parent"):
        scratch.prepare(state, merged)


def test_attack_b_an_in_place_write_never_reaches_the_real_file(state: Path, tmp_path: Path) -> None:
    """Re-review N2(b): `curl -o DEST` opens an existing file with O_TRUNC, and a transfer that breaks off leaves it
    truncated. The scratch shares no file with the real state (no hard link: on the overlay the write copies the file
    up first), so the real tarball is as it was."""
    merged = tmp_path / "merged"
    stand_in(state, merged)
    scratch.prepare(state, merged)
    before = digest(state)

    with open(merged / "velogb10" / "velogb10-v0.8.1.tar.gz", "wb") as handle:  # what curl -o does first
        handle.write(b"partial")

    assert digest(state) == before
    assert (merged / "velogb10" / "velogb10-v0.8.1.tar.gz").read_bytes() == b"partial"


def wheel(folder: Path) -> Path:
    """A minimal wheel that installs one module, so pip runs offline."""
    path = folder / "canary_pkg-1.0-py3-none-any.whl"
    files = {
        "canary_pkg.py": "VALUE = 1\n",
        "canary_pkg-1.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: canary-pkg\nVersion: 1.0\n",
        "canary_pkg-1.0.dist-info/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: hand\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }
    record = "".join(f"{name},,\n" for name in files) + "canary_pkg-1.0.dist-info/RECORD,,\n"
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
        archive.writestr("canary_pkg-1.0.dist-info/RECORD", record)
    return path


def test_attack_c_the_scratchs_pip_installs_into_the_scratch_only(state: Path, tmp_path: Path) -> None:
    """Re-review N2(c): a venv's bin/pip is a small script whose shebang names the real venv's python, so a copied pip
    installs into the real site-packages. Once prepared, the scratch's pip is its own: an install lands in the
    scratch, and the real state is byte-identical."""
    venv = state / "polystrata" / "terminal" / ".venv"
    system_venv(venv)
    package = wheel(tmp_path)
    merged = tmp_path / "merged"
    stand_in(state, merged)
    before = digest(state)

    prepared = scratch.prepare(state, merged)
    done = subprocess.run(
        [str(merged / "polystrata" / "terminal" / ".venv" / "bin" / "pip"), "install", "--no-index", str(package)],
        capture_output=True, text=True, check=False,
    )  # fmt: skip

    assert done.returncode == 0, done.stdout + done.stderr
    assert digest(state) == before
    assert list((merged / "polystrata" / "terminal" / ".venv").rglob("canary_pkg.py"))
    assert "polystrata/terminal/.venv/bin/pip" in prepared.texts
    assert str(state) not in (merged / "polystrata" / "terminal" / ".venv" / "pyvenv.cfg").read_text()


def test_without_preparing_the_copied_pip_writes_the_real_venv(state: Path, tmp_path: Path) -> None:
    """The control: the attack is real, so the test above passes for the right reason."""
    venv = state / "venv"
    system_venv(venv)
    package = wheel(tmp_path)
    merged = tmp_path / "merged"
    stand_in(state, merged)

    subprocess.run(
        [str(merged / "venv" / "bin" / "pip"), "install", "--no-index", str(package)], capture_output=True, check=False
    )

    assert list(venv.rglob("canary_pkg.py"))


def test_every_text_reference_to_the_state_is_rewritten(state: Path, tmp_path: Path) -> None:
    """Whatever names the real state's path in text is made the scratch's own: where Python reads it (pyvenv.cfg, .pth
    files, editable finders, direct_url.json), a venv's activate script (which puts the venv's bin first on PATH), a
    build's Makefile (whose targets are absolute). A binary file and a longer name are left alone."""
    site = state / "venv" / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    (state / "venv" / "bin").mkdir()
    (state / "venv" / "pyvenv.cfg").write_text(f"home = {state}/base/bin\ninclude-system-site-packages = false\n")
    (state / "venv" / "bin" / "activate").write_text(f"VIRTUAL_ENV='{state}/venv'\nexport VIRTUAL_ENV\n")
    (site / "_terminal.pth").write_text(f"{state}/polystrata/terminal\n")
    (site / "__editable___strata_0_finder.py").write_text(f"MAPPING = {{'strata': '{state}/strata-dsv41/src'}}\n")
    (site / "strata-0.dist-info").mkdir()
    (site / "strata-0.dist-info" / "direct_url.json").write_text(f'{{"url": "file://{state}/strata-dsv41"}}')
    (state / "build").mkdir()
    (state / "build" / "Makefile").write_text(f'HOME_DIR = "{state}"\nall:\n\tcc -o {state}/build/x x.c\n')
    (state / "build" / "Makefile").chmod(0o444)
    (state / "build" / "x.so").write_bytes(b"\x7fELF\0\0" + f"{state}/lib".encode())
    (state / "build" / "old.txt").write_text(f"{state}-old stays\n")
    merged = tmp_path / "merged"
    stand_in(state, merged)
    before = digest(state)

    prepared = scratch.prepare(state, merged)

    rewritten = [
        "build/Makefile",
        "venv/bin/activate",
        "venv/lib/python3.12/site-packages/__editable___strata_0_finder.py",
        "venv/lib/python3.12/site-packages/_terminal.pth",
        "venv/lib/python3.12/site-packages/strata-0.dist-info/direct_url.json",
        "venv/pyvenv.cfg",
    ]
    assert sorted(prepared.texts) == rewritten
    for rel in rewritten:
        text = (merged / rel).read_text()
        assert str(merged) in text and str(state) not in text, rel
    assert (merged / "build" / "Makefile").read_text().startswith(f'HOME_DIR = "{merged}"\n')
    assert (merged / "build" / "Makefile").stat().st_mode & 0o777 == 0o444
    assert (merged / "build" / "Makefile").stat().st_mtime_ns == (state / "build" / "Makefile").stat().st_mtime_ns
    assert (merged / "build" / "x.so").read_bytes() == (state / "build" / "x.so").read_bytes()
    assert (merged / "build" / "old.txt").read_text() == f"{state}-old stays\n"
    assert digest(state) == before


def test_activating_the_scratchs_venv_puts_its_own_bin_first(state: Path, tmp_path: Path) -> None:
    """`. bin/activate; pip install` in the scratch must reach the scratch's pip, not the real one."""
    venv = state / "venv"
    system_venv(venv, pip=False)
    merged = tmp_path / "merged"
    stand_in(state, merged)

    scratch.prepare(state, merged)
    done = subprocess.run(
        ["/bin/sh", "-c", f". {merged}/venv/bin/activate && echo \"$VIRTUAL_ENV\" && command -v python"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip

    assert done.stdout.split() == [f"{merged}/venv", f"{merged}/venv/bin/python"]


def test_a_folder_of_the_state_that_cannot_be_read_is_refused(state: Path, tmp_path: Path) -> None:
    """N8: nothing of the state is left unchecked or out, silently."""
    locked = state / "models" / "locked"
    locked.mkdir()
    merged = tmp_path / "merged"
    stand_in(state, merged)
    for folder in (locked, merged / "models" / "locked"):  # the overlay shows the lower folder's mode
        folder.chmod(0)
    try:
        with pytest.raises(scratch.ScratchError, match=r"cannot read .*models/locked"):
            scratch.prepare(state, merged)
        with pytest.raises(scratch.ScratchError, match=r"cannot read .*models/locked"):
            scratch.fingerprint(state)
    finally:
        for folder in (locked, merged / "models" / "locked"):
            folder.chmod(0o755)


def test_keep_shows_only_those_paths(state: Path, tmp_path: Path) -> None:
    """A fresh install's state: the build's weights and nothing else of the real state."""
    merged = tmp_path / "merged"
    stand_in(state, merged)

    scratch.prepare(state, merged, keep=["models/m"])

    assert sorted(path.name for path in merged.iterdir()) == ["models"]
    assert sorted(path.name for path in (merged / "models").iterdir()) == ["m"]


def test_the_overlay_mount_and_unmount_commands(tmp_path: Path) -> None:
    overlay = scratch.Overlay(lower=tmp_path / "spark-llm", area=tmp_path / "area")

    assert overlay.mount_argv() == [
        "sudo", "-n", "mount", "-t", "overlay", "overlay", "-o",
        f"lowerdir={tmp_path}/spark-llm,upperdir={tmp_path}/area/upper,workdir={tmp_path}/area/work",
        f"{tmp_path}/area/merged",
    ]  # fmt: skip
    assert overlay.unmount_argv() == ["sudo", "-n", "umount", f"{tmp_path}/area/merged"]


@pytest.mark.parametrize("name", ["spark,llm", "spark:llm"])
def test_an_overlay_option_character_in_a_path_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(scratch.ScratchError, match="cannot name"):
        scratch.Overlay(lower=tmp_path / name, area=tmp_path / "area").mount_argv()


def test_the_fingerprint_notices_any_change_and_leaves_the_evidence_out(state: Path) -> None:
    before = scratch.fingerprint(state)
    (state / "verification" / "c").mkdir(parents=True)
    (state / "verification" / "c" / "e.json").write_text("{}")
    same = scratch.fingerprint(state)
    with open(state / "velogb10" / "velogb10-v0.8.1.tar.gz", "r+b") as handle:
        handle.write(b"X")
    changed = scratch.fingerprint(state)

    assert same == before
    assert scratch.fingerprint_changes(before, changed) == ["velogb10/velogb10-v0.8.1.tar.gz: changed"]


def test_a_scratch_area_inside_the_state_is_refused(state: Path) -> None:
    """The upper layer cannot sit in the lower one, and the state must not grow a scratch of itself."""
    with pytest.raises(scratch.ScratchError, match="inside the state"):
        scratch.ScratchHome(state, state / "tmp", run=lambda argv: 0).open()

    assert not (state / "tmp").exists()


# ---------------------------------------------------------------- every link, judged from the scratch (re-review B1)


def other_spelling(path: Path) -> str:
    """The same folder through another path: on the Mac `/var/...` for `/private/var/...` (a link), else `//`."""
    text = str(path)
    if text.startswith("/private/"):
        return text.removeprefix("/private")
    return "/" + text


def test_the_re_reviews_links_never_reach_the_real_state(tmp_path: Path) -> None:
    """Re-review B1's reproduction: the scratch area beside the state, a relative link that is broken from the state
    but reaches it from merged/ (one level deeper), and an absolute link through another spelling of the state's path.
    The first refuses the scratch; nothing is left mounted or made, and the real weights are as they were."""
    from tests.unit.test_spark_session import stand_in_run

    real = tmp_path / "parent" / "spark-llm"
    (real / "models" / "m").mkdir(parents=True)
    (real / "models" / "m" / "w.bin").write_bytes(b"REAL WEIGHTS\n")
    (real / "models" / "alias").symlink_to(f"{other_spelling(real)}/models/m")
    (real / "cache").symlink_to("../../spark-llm/models/m")
    before = digest(real)
    home = scratch.ScratchHome(real, tmp_path / "parent", run=stand_in_run([]))

    with pytest.raises(scratch.ScratchError) as refused:
        home.open()

    assert f"cache -> ../../spark-llm/models/m: lands in the real state ({real}/models/m)" in str(refused.value)
    assert "models/alias" not in str(refused.value)  # retargeted into the scratch: not a finding
    assert digest(real) == before and not home.area.exists()


@pytest.mark.parametrize(
    "spelled",
    ["{state}//models/m", "{state}/./models/m", "{state}/models/../models/m", "{parent}/x/../spark-llm/models/m",
     "{other}/models/m", "{state}/models/m/"],
)  # fmt: skip
def test_every_spelling_of_the_state_is_retargeted_into_the_scratch(state: Path, tmp_path: Path, spelled: str) -> None:
    """`//` (v1 writes it when SPARK_LLM_HOME ends in `/`), `/./`, `..`, a trailing slash and another path to the same
    folder: each is the state, and the link is made the merged folder's, never `/models/m`."""
    (state / "alias").symlink_to(spelled.format(state=state, parent=state.parent, other=other_spelling(state)))
    merged = tmp_path / "merged"
    stand_in(state, merged)

    prepared = scratch.prepare(state, merged)

    assert os.readlink(merged / "alias") == str(merged / "models" / "m")
    assert "alias" in prepared.links


def test_a_link_to_the_state_itself_is_the_merged_folder(state: Path, tmp_path: Path) -> None:
    (state / "home").symlink_to(f"{state}/")
    merged = tmp_path / "merged"
    stand_in(state, merged)

    scratch.prepare(state, merged)

    assert os.readlink(merged / "home") == str(merged)


@pytest.mark.parametrize(
    ("name", "target"),
    [
        ("cache", "../../spark-llm/models/m"),  # climbs out of merged/ into the real state beside the area
        ("up", "../outside"),  # climbs out of merged/ into the area
        ("deep", "a/../../../x"),
        ("sibling", "{parent}/other-project/notes"),  # the state's parent, missing or not
        ("home", "/home/someone-else/.cache/x"),  # under /home: never a container's own path
    ],
)
def test_a_link_that_lands_outside_the_scratch_is_refused(state: Path, tmp_path: Path, name: str, target: str) -> None:
    """Judged from merged/, broken or not; a relative link has no exemption."""
    (state / name).symlink_to(target.format(parent=state.parent))
    merged = tmp_path / "merged"
    stand_in(state, merged)

    with pytest.raises(scratch.ScratchError, match=rf"{name} -> .*: lands"):
        scratch.prepare(state, merged)


def test_the_real_states_link_shapes(state: Path, tmp_path: Path) -> None:
    """What ~/spark-llm holds on the Spark (Task 29, fix round 3): container-internal absolute links, broken on the
    host (`/src/...`, `/npm-install/...`); one absolute link that spells the state's own path; relative links inside,
    some broken. All may stay; each container path is listed, by its missing prefix."""
    tool = state / "polystrata" / "tool"
    (tool / "node_modules" / ".bin").mkdir(parents=True)
    (tool / "node_modules" / ".bin" / "tsc").symlink_to("/npm-install/node_modules/typescript/bin/tsc")
    (tool / "node_modules" / ".bin" / "eslint").symlink_to("/npm-install/node_modules/eslint/bin/eslint.js")
    (tool / "app").symlink_to("/src/app/dist")
    (tool / "state-home").symlink_to(f"{state}/models")
    (tool / "vendored").symlink_to("node_modules/.bin/tsc")  # relative, inside, to a broken link
    (tool / "missing").symlink_to("not-built-yet/out.js")  # relative, inside, broken
    merged = tmp_path / "merged"
    stand_in(state, merged)

    prepared = scratch.prepare(state, merged)

    assert prepared.container_prefixes == {"/npm-install": 3, "/src": 1}  # `vendored` ends at tsc's target too
    assert os.readlink(merged / "polystrata" / "tool" / "state-home") == str(merged / "models")
    assert os.readlink(merged / "polystrata" / "tool" / "missing") == "not-built-yet/out.js"


def test_a_container_path_under_an_existing_folder_must_be_missing_above_the_target(
    state: Path, tmp_path: Path
) -> None:
    """A dangling link to `/tmp/new` would create that file on a write; only a target under a missing folder is a
    container's own."""
    (state / "dangling").symlink_to(f"{tmp_path}/created-by-a-write")
    merged = tmp_path / "merged"
    stand_in(state, merged)

    with pytest.raises(scratch.ScratchError, match="dangling -> "):
        scratch.prepare(state, merged)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("home = {state}//venv/bin\n", "home = {merged}/venv/bin\n"),
        ("home = {state}/./venv/bin\n", "home = {merged}/venv/bin\n"),
        ("home = {parent}/x/../spark-llm/venv\n", "home = {merged}/venv\n"),
        ("home = {parent}/x/y/../../spark-llm/venv\n", "home = {merged}/venv\n"),
        ("url = file://{state}/venv\n", "url = file://{merged}/venv\n"),
        ("CFLAGS = -I{state}/include -L{state}//lib\n", "CFLAGS = -I{merged}/include -L{merged}/lib\n"),
        ("dir = {other}/models\n", "dir = {merged}/models\n"),
        ("trailing = {state}/\n", "trailing = {merged}/\n"),
        ("out = {state}/../other\n", "out = {state}/../other\n"),  # enters the state and climbs out: not its path
        ("old = {state}-old/x\n", "old = {state}-old/x\n"),
    ],
)
def test_every_spelling_of_the_state_in_text_is_rewritten(
    state: Path, tmp_path: Path, text: str, expected: str
) -> None:
    merged = tmp_path / "merged"
    names = {"state": state, "parent": state.parent, "other": other_spelling(state), "merged": merged}
    (state / "notes.cfg").write_text(text.format(**names))
    stand_in(state, merged)

    scratch.prepare(state, merged)

    assert (merged / "notes.cfg").read_text() == expected.format(**names)


# ---------------------------------------------------------------- links judged after every retarget (fix round 3, R1)

# Each: the links made in the state (path -> target; `{state}` is the state's absolute path), the link whose chain
# passes through an absolute link into the state that the walk reaches after it, and where it must land in merged/.
THROUGH_A_LATER_LINK = [
    # beside it, sorted before it (`data` < `home`): the re-review's reproduction
    ({"pt/home": "{state}", "pt/data": "home/polystrata-data/models"}, "pt/data", "polystrata-data/models"),
    # shallower than it: the walk yields a folder's entries before it descends
    (
        {"polystrata/terminal/state": "{state}", "polystrata/data": "terminal/state/polystrata-data"},
        "polystrata/data",
        "polystrata-data",
    ),
    # in a folder walked before the folder that holds it; the state's path with a trailing slash
    ({"z/home": "{state}/", "a/models": "../z/home/polystrata-data/models"}, "a/models", "polystrata-data/models"),
]


def make_links(state: Path, links: dict[str, str]) -> None:
    (state / "polystrata-data" / "models").mkdir(parents=True)
    for rel, target in links.items():
        (state / rel).parent.mkdir(parents=True, exist_ok=True)
        (state / rel).symlink_to(target.format(state=state))


@pytest.mark.parametrize(("links", "name", "lands"), THROUGH_A_LATER_LINK)
def test_a_link_through_a_later_absolute_link_is_judged_once_that_is_retargeted(
    state: Path, tmp_path: Path, links: dict[str, str], name: str, lands: str
) -> None:
    """Re-review of fix round 3, R1: every absolute link into the state is the scratch's before any link is judged, so
    a relative link whose chain passes through one lands in merged/, whatever order the walk finds them in."""
    make_links(state, links)
    merged = tmp_path / "merged"
    stand_in(state, merged)

    prepared = scratch.prepare(state, merged)

    assert (merged / name).resolve() == (merged / lands).resolve()
    assert {rel for rel, target in links.items() if target.startswith("{state}")} <= set(prepared.links)


@pytest.mark.parametrize(
    ("target", "wrong"),
    [
        ("home/..", "lands in the state's parent folder"),  # through the retargeted link, then out of merged/
        ("home/../spark-llm/models", "lands in the real state"),  # and on into the real state beside it
    ],
)
def test_a_link_through_a_retargeted_link_that_leaves_the_scratch_is_still_refused(
    state: Path, tmp_path: Path, target: str, wrong: str
) -> None:
    """Judging after the retargets loosens nothing: a chain through a retargeted link is followed into merged/ and on
    from there, and one that climbs out of merged/ refuses the scratch, as it did before."""
    make_links(state, {"pt/home": "{state}", "pt/data": target})
    merged = tmp_path / "merged"
    stand_in(state, merged)

    with pytest.raises(scratch.ScratchError, match=rf"pt/data -> {re.escape(target)}: {wrong}"):
        scratch.prepare(state, merged)


# ---------------------------------------------------------------- files no one here can read (ruling R29-8)


def unreadable_in_both(state: Path, merged: Path, rel: str, mode: int) -> os.stat_result:
    """A file the tools' containers wrote as root, mode 600, as this user meets it in the lower layer and through the
    overlay: here one this user owns, set to `mode` in the state and in the stand-in copy alike (a copy cannot read
    it). Returns its stat in the state."""
    (state / rel).write_bytes(b"root's bytes\n")
    stand_in(state, merged)
    for root in (state, merged):
        (root / rel).chmod(mode)
    assert not os.access(state / rel, os.R_OK), "this test needs a user the mode keeps out (not root)"
    return (state / rel).lstat()


def test_a_file_no_one_here_can_read_is_listed_and_left_as_it_is(state: Path, tmp_path: Path) -> None:
    """R29-8: a regular file this user can neither read nor write is no refusal. The overlay keeps it read-only to the
    scratch (a write copies it up), the rewrite cannot apply to it, and the fingerprint covers it by its metadata. It
    is listed for the evidence (path, owner, mode, size), and left as it is."""
    merged = tmp_path / "merged"
    before = unreadable_in_both(state, merged, "models/m/model-bf16-00001.safetensors", 0o000)

    prepared = scratch.prepare(state, merged)

    entry = {"path": "models/m/model-bf16-00001.safetensors", "owner": scratch.owner_name(before.st_uid),
             "mode": "000", "size": before.st_size}  # fmt: skip
    assert prepared.unreadable == [entry]
    after = (merged / entry["path"]).lstat()
    assert (after.st_mode, after.st_size, after.st_mtime_ns) == (before.st_mode, before.st_size, before.st_mtime_ns)
    assert entry["path"] not in prepared.texts


def test_a_file_this_user_can_write_but_not_read_refuses_the_scratch(state: Path, tmp_path: Path) -> None:
    """R29-8's one refusal among regular files: unreadable, yet writable by this user. That should not happen, and it
    means something odd: the scratch is refused, naming it."""
    merged = tmp_path / "merged"
    unreadable_in_both(state, merged, "models/m/odd.bin", 0o200)

    with pytest.raises(scratch.ScratchError, match=r"models/m/odd\.bin: this user cannot read it, yet can write it"):
        scratch.prepare(state, merged)


@pytest.mark.parametrize("change", ["mtime", "mode"])
def test_the_fingerprint_notices_a_change_to_a_file_no_one_here_can_read(state: Path, change: str) -> None:
    """The real state's fingerprint is its entries' metadata (lstat, never content), so it covers a file no one here
    can read: a change to its times or its mode is a change."""
    path = state / "models" / "m" / "model-bf16-00001.safetensors"
    path.write_bytes(b"root's bytes\n")
    path.chmod(0o000)
    before = scratch.fingerprint(state)
    if change == "mtime":
        info = path.lstat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
    else:
        path.chmod(0o400)

    assert scratch.fingerprint_changes(before, scratch.fingerprint(state)) == [
        "models/m/model-bf16-00001.safetensors: changed"
    ]


def test_a_special_file_refuses_the_scratch(state: Path, tmp_path: Path) -> None:
    """A FIFO, a socket or a device reaches past the overlay (an open of it is the lower layer's own): R29-8 leaves
    special files to the refusals."""
    merged = tmp_path / "merged"
    stand_in(state, merged)
    os.mkfifo(merged / "models" / "pipe")

    with pytest.raises(scratch.ScratchError, match=r"models/pipe: a FIFO"):
        scratch.prepare(state, merged)


def test_text_naming_the_state_from_the_home_folder_is_listed_not_rewritten(
    state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R29-8 on concern 4: `~/spark-llm`, `$HOME/spark-llm` and `${HOME}/spark-llm` are spellings the rewrite does not
    change. Each file holding one is listed ("mentions the state in a form the rewrite does not change; not run by the
    harness") and left as it is; `~/spark-llm-old` is another folder."""
    monkeypatch.setenv("HOME", str(tmp_path))
    texts = {
        "logs/dl.sh": "cd ~/spark-llm/models\n",
        "logs/env.sh": 'STATE="$HOME/spark-llm"\n',
        "logs/braces.sh": "ls ${HOME}/spark-llm/logs\n",
        "logs/old.sh": "cd ~/spark-llm-old\n",
    }
    for rel, text in texts.items():
        (state / rel).write_text(text)
    merged = tmp_path / "merged"
    stand_in(state, merged)

    prepared = scratch.prepare(state, merged)

    assert prepared.unrewritten == ["logs/braces.sh", "logs/dl.sh", "logs/env.sh"]
    for rel, text in texts.items():
        assert (merged / rel).read_text() == text
