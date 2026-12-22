"""The scratch state's overlay for real (re-review of Task 29, N2, and of its fix round 2, B1, B4):
tests/spark/scratch.py's ScratchHome mounts an overlay whose read-only lower layer is a state folder, prepares the
merged tree, and unmounts it, on the Spark. The re-review's three attacks are run on the mount, and the lower layer must
come out byte-identical; a container of the test's own binds a merged path and writes through it, and must see the
merged tree; links that would lead out of the scratch refuse it, and a container's own paths may stay.

This tier runs without the owner's OK, so the lower layer is a stand-in state the test makes in its own temporary
folder, never ~/spark-llm. Root: ScratchHome's own commands, as it runs them (`sudo -n mount|umount|rm`; the Spark's
user has passwordless sudo), each run only after as_root has checked its exact shape and that every path in it is
inside the test's folder."""

import hashlib
import os
import secrets
import subprocess
import time
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tests.integration.test_containers import BUSYBOX
from tests.spark import scratch
from tests.unit.test_spark_scratch import system_venv

CONTAINER_ROOT = f"/spark-llm-it-src-{secrets.token_hex(4)}"  # never on the host


def as_root(folder: Path, calls: list[list[str]]) -> Callable[[list[str]], int]:
    """ScratchHome's root commands, run as it runs them (scratch.run_argv), each only once its exact shape is one of
    the three ScratchHome makes and every path in it is an absolute path inside `folder` (never `folder` itself):
    the overlay mount (its lower, upper and work folders and its mount point), the unmount and the removal of one
    path. Anything else fails the test, unrun."""

    def inside(path: str) -> bool:
        resolved = Path(path).resolve()
        return os.path.isabs(path) and resolved != folder.resolve() and resolved.is_relative_to(folder.resolve())

    def run(argv: list[str]) -> int:
        calls.append(argv)
        match argv:
            case ["sudo", "-n", "mount", "-t", "overlay", "overlay", "-o", str(options), str(target)]:
                layers = dict(part.split("=", 1) for part in options.split(","))
                assert set(layers) == {"lowerdir", "upperdir", "workdir"}, argv
                assert all(inside(path) for path in (*layers.values(), target)), argv
            case ["sudo", "-n", "umount", str(target)] | [
                "sudo",
                "-n",
                "rm",
                "-rf",
                "--one-file-system",
                "--",
                str(target),
            ]:
                assert inside(target), argv
            case _:
                pytest.fail(f"not a root command of the scratch state: {argv}")
        return scratch.run_argv(argv)

    return run


def mounted(path: Path) -> bool:
    """Whether `path` is a mount point in this process's mount namespace."""
    points = [line.split()[4] for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    return str(path) in points


def digest(root: Path) -> dict[str, str]:
    """Every entry under `root`, links not followed: a file's SHA-256 and mode, a link's target, a folder's mode."""
    found = {}
    for folder, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(folder) / name
            info = path.lstat()
            if path.is_symlink():
                found[path.relative_to(root).as_posix()] = "link:" + os.readlink(path)
            elif path.is_dir():
                found[path.relative_to(root).as_posix()] = f"dir:{info.st_mode:o}"
            else:
                found[path.relative_to(root).as_posix()] = (
                    f"{hashlib.sha256(path.read_bytes()).hexdigest()}:{info.st_mode:o}"
                )
    return found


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


@pytest.fixture
def folder(tmp_path: Path) -> Iterator[Path]:
    """The test's folder; whatever a failed test left mounted or root-owned in it is unmounted and removed."""
    yield tmp_path
    run = as_root(tmp_path, [])
    for line in reversed(Path("/proc/self/mountinfo").read_text().splitlines()):
        point = Path(line.split()[4])
        if point.is_relative_to(tmp_path):
            run(["sudo", "-n", "umount", str(point)])
    for area in tmp_path.glob("scratch/spark-llm-scratch.*"):
        run(["sudo", "-n", "rm", "-rf", "--one-file-system", "--", str(area)])


def make_state(real: Path) -> None:
    """A stand-in state: weights, a release tarball, a venv with pip, and the run markers."""
    (real / "models" / "m").mkdir(parents=True)
    (real / "models" / "m" / "w.safetensors").write_bytes(secrets.token_bytes(1 << 20))
    (real / "velogb10").mkdir()
    (real / "velogb10" / "velogb10-v0.8.1.tar.gz").write_bytes(secrets.token_bytes(3 << 20))
    (real / ".api_key").write_text("sk-local-" + secrets.token_hex(16) + "\n")
    (real / ".api_key").chmod(0o600)
    (real / "tool").mkdir()
    # A container's own path, as ~/spark-llm holds hundreds (`/src/...`): under a top folder the host has not got.
    (real / "tool" / "app").symlink_to(f"{CONTAINER_ROOT}/app/dist")
    system_venv(real / "polystrata" / "terminal" / ".venv")  # its bin/python -> /usr/bin/python3, root's


def test_the_overlay_keeps_the_real_state_byte_identical_through_the_three_attacks(folder: Path) -> None:
    """N2 (b) and (c) on a real overlay, and a container writing through a bind mount of a merged path: the scratch
    shows every write, the lower layer none."""
    real = folder / "spark-llm"
    make_state(real)
    package = wheel(folder)
    before, fingerprint = digest(real), scratch.fingerprint(real)
    calls: list[list[str]] = []
    home = scratch.ScratchHome(real, folder / "scratch", run=as_root(folder, calls))
    name = f"spark-llm-it-overlay-{secrets.token_hex(4)}"
    cidfile = folder / "cid"

    merged = home.open()
    try:
        assert mounted(merged)
        assert home.prepared.container_prefixes == {CONTAINER_ROOT: 1}
        assert not (merged / ".api_key").exists() and (merged / "models" / "m" / "w.safetensors").is_file()

        # (b) what `curl -o DEST` does to an existing DEST, and a transfer that breaks off; and curl itself
        with open(merged / "velogb10" / "velogb10-v0.8.1.tar.gz", "wb") as handle:
            handle.write(b"partial")
        (folder / "source.bin").write_bytes(b"fetched\n")
        subprocess.run(
            ["curl", "-fsS", "-o", str(merged / "models" / "m" / "w.safetensors"), f"file://{folder}/source.bin"],
            check=True,
        )
        assert (merged / "models" / "m" / "w.safetensors").read_bytes() == b"fetched\n"

        # (c) the scratch's own pip
        venv = merged / "polystrata" / "terminal" / ".venv"
        done = subprocess.run(
            [str(venv / "bin" / "pip"), "install", "--no-index", "--no-deps", "--no-cache-dir",
             "--disable-pip-version-check", str(package)],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        assert done.returncode == 0, done.stdout + done.stderr
        assert list(venv.rglob("canary_pkg.py"))
        where = subprocess.run(
            [str(venv / "bin" / "python"), "-c", "import sys; print(sys.prefix)"],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        assert where.stdout.strip() == str(venv)

        # a container binds a merged folder (the Docker daemon resolves it in this mount namespace) and writes as root
        (merged / "models" / "m" / "probe").write_text("merged\n")
        ran = subprocess.run(
            ["docker", "run", "--rm", "--name", name, "--cidfile", str(cidfile), "--network", "none",
             "-v", f"{merged}/models/m:/m", BUSYBOX, "sh", "-c",
             "cat /m/probe && echo container > /m/w.safetensors && echo made > /m/made"],
            capture_output=True, text=True, timeout=300, check=False,
        )  # fmt: skip
        assert ran.returncode == 0, ran.stdout + ran.stderr
        assert ran.stdout == "merged\n"
        assert (merged / "models" / "m" / "w.safetensors").read_text() == "container\n"
        assert (merged / "models" / "m" / "made").read_text() == "made\n"
        assert digest(real) == before
    finally:
        cid = cidfile.read_text().strip() if cidfile.exists() else ""
        deadline = time.monotonic() + 60
        while cid and time.monotonic() < deadline:
            listed = subprocess.run(
                ["docker", "ps", "-aq", "--no-trunc", "--filter", f"id={cid}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if not listed.stdout.strip():
                break
            time.sleep(1)
        else:
            if cid:
                subprocess.run(["docker", "rm", "-f", cid], capture_output=True, check=False)  # its own, by its ID
        changes = home.close()  # after the container is gone: nothing runs from the scratch any more

    assert changes == []
    assert digest(real) == before and scratch.fingerprint(real) == fingerprint
    assert not mounted(merged) and not home.area.exists()
    assert [argv[2] for argv in calls][:2] == ["mount", "umount"]


@pytest.mark.parametrize(
    ("name", "target"),
    [
        ("models/deepseek41", "{folder}/data/deepseek41"),  # N2 (a): a folder link out of the state
        ("cache", "../../../spark-llm/models"),  # B1: broken from the state, the real models from merged/
    ],
)
def test_a_link_out_of_the_scratch_is_refused_and_nothing_stays_mounted(folder: Path, name: str, target: str) -> None:
    """The scratch is refused before anything runs on it, the link judged from its place on the mount; the overlay
    it mounted to prepare is unmounted and its area removed."""
    real = folder / "spark-llm"
    outside = folder / "data" / "deepseek41"
    outside.mkdir(parents=True)
    (outside / "shard.gguf").write_bytes(secrets.token_bytes(1 << 16))
    (real / "models").mkdir(parents=True)
    (real / "models" / "w.bin").write_bytes(b"the real weights")
    (real / name).symlink_to(target.format(folder=folder))
    before, outside_before = digest(real), digest(outside)
    calls: list[list[str]] = []
    home = scratch.ScratchHome(real, folder / "scratch", run=as_root(folder, calls))

    with pytest.raises(scratch.ScratchError, match=f"{name} -> .*: lands"):
        home.open()

    assert [argv[2] for argv in calls][:2] == ["mount", "umount"]
    assert not mounted(home.area / "merged") and not home.area.exists()
    assert digest(real) == before and digest(outside) == outside_before


def test_a_scratch_still_in_use_stays_mounted(folder: Path) -> None:
    """Re-review N7's order: the unmount fails while something runs from the scratch, and then nothing of it is
    removed; once that stops, it closes."""
    real = folder / "spark-llm"
    (real / "models").mkdir(parents=True)
    home = scratch.ScratchHome(real, folder / "scratch", run=as_root(folder, []))
    merged = home.open()
    holder = subprocess.Popen(["sleep", "300"], cwd=merged)
    try:
        with pytest.raises(scratch.ScratchError, match="could not unmount"):
            home.close()
        assert mounted(merged) and home.area.exists()
    finally:
        holder.kill()
        holder.wait()
    assert home.close() == [] and not home.area.exists()
