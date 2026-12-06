"""The scratch state the Spark tier works on by default (tests/spark/scratch.py; review of Task 29, F6): a copy of
the real state folder whose small files are copied and large files linked, so the tools' writes land in the copy and
the weights are read in place. Temporary folders only."""

import os
from pathlib import Path

import pytest

from tests.spark import scratch

SMALL = scratch.SMALL


def make_state(root: Path) -> None:
    (root / "models" / "m" / ".cache").mkdir(parents=True)
    (root / "models" / "m" / "config.json").write_text("{}")
    (root / "models" / "m" / "w.safetensors").write_bytes(b"w" * (SMALL + 1))
    (root / "models" / "m" / ".cache" / "w.metadata").write_text("rev\n")
    (root / "models" / "link").symlink_to(root / "models" / "m")
    (root / "models" / "shard").symlink_to("m/w.safetensors")
    for left_out in ("logs", "results", "speed", "verification", "cybench", "aider-bench"):
        (root / left_out).mkdir()
        (root / left_out / "x").write_text("x")
    (root / ".api_key").write_text("sk-local-x\n")
    for name in (".active", ".active.json", ".velogb10.pid", ".bench.lock"):
        (root / name).write_text("x\n")
    (root / "empty").mkdir()


@pytest.mark.parametrize("hard", [True, False])
def test_small_files_are_copied_large_ones_linked_and_the_rest_left_out(tmp_path: Path, hard: bool) -> None:
    source, target = tmp_path / "state", tmp_path / "scratch"
    source.mkdir()
    make_state(source)

    made = scratch.make(source, target, hard_links=hard)

    config, weights = target / "models" / "m" / "config.json", target / "models" / "m" / "w.safetensors"
    assert config.is_file() and not config.is_symlink()
    assert config.stat().st_ino != (source / "models" / "m" / "config.json").stat().st_ino
    assert config.stat().st_mtime_ns == (source / "models" / "m" / "config.json").stat().st_mtime_ns
    if hard:  # a container sees a hard link's file; a link to a host path is broken inside it
        assert (
            not weights.is_symlink()
            and weights.stat().st_ino == (source / "models" / "m" / "w.safetensors").stat().st_ino
        )
    else:
        assert weights.is_symlink() and weights.resolve() == (source / "models" / "m" / "w.safetensors").resolve()
    assert (target / "models" / "m" / ".cache" / "w.metadata").read_text() == "rev\n"
    assert os.readlink(target / "models" / "link") == str(target / "models" / "m")
    assert os.readlink(target / "models" / "shard") == "m/w.safetensors"
    assert (target / "empty").is_dir()
    for left_out in (".api_key", ".active", ".active.json", ".velogb10.pid", ".bench.lock", "logs", "results", "speed",
                     "verification", "cybench", "aider-bench"):  # fmt: skip
        assert not (target / left_out).exists(), left_out
    assert made.linked == ["models/m/w.safetensors"] and made.fallbacks == []


def test_writing_to_the_scratch_never_changes_the_real_state(tmp_path: Path) -> None:
    source, target = tmp_path / "state", tmp_path / "scratch"
    source.mkdir()
    make_state(source)
    scratch.make(source, target, hard_links=True)

    (target / "models" / "m" / "config.json").write_text('{"changed": 1}')
    replaced = target / "models" / "m" / "w.safetensors"
    replaced.unlink()  # how a download replaces a file: a new file under the name
    replaced.write_bytes(b"new")

    assert (source / "models" / "m" / "config.json").read_text() == "{}"
    assert (source / "models" / "m" / "w.safetensors").read_bytes() == b"w" * (SMALL + 1)


def test_only_takes_the_paths_named(tmp_path: Path) -> None:
    source, target = tmp_path / "state", tmp_path / "scratch"
    source.mkdir()
    make_state(source)

    scratch.make(source, target, hard_links=False, only=["models/m"])

    assert sorted(path.name for path in (target / "models").iterdir()) == ["m"]
    assert not (target / "empty").exists()


def test_the_target_must_be_new(tmp_path: Path) -> None:
    (tmp_path / "scratch").mkdir()
    (tmp_path / "scratch" / "x").write_text("x")

    with pytest.raises(FileExistsError):
        scratch.make(tmp_path, tmp_path / "scratch", hard_links=False)
