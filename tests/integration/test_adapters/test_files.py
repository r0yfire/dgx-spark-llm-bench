"""LocalFiles, with MemoryFiles beside it, and bash's own glob as the reference."""

import contextlib
import locale
import os
import stat
import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from spark_llm.adapters import LocalFiles
from spark_llm.ports import Files
from tests.fakes import MemoryFiles
from tests.integration.test_adapters import BASH, LINUX


@dataclass
class Tree:
    files: Files
    root: Path
    mode: Callable[[Path], int]
    new_file_mode: int


@pytest.fixture(params=["LocalFiles", "MemoryFiles"])
def tree(request: pytest.FixtureRequest, tmp_path: Path) -> Tree:
    root = tmp_path.resolve() / "root"
    if request.param == "MemoryFiles":
        memory = MemoryFiles()
        memory.mkdir(root)
        return Tree(memory, root, memory.mode, 0o644)
    root.mkdir()
    umask = os.umask(0)
    os.umask(umask)
    return Tree(LocalFiles(), root, lambda path: stat.S_IMODE(os.stat(path).st_mode), 0o666 & ~umask)


def test_files_have_shell_test_semantics(tree: Tree) -> None:
    files, root = tree.files, tree.root
    files.write_text(root / "f", "x")
    files.symlink(root / "f", root / "link")
    files.symlink(root / "missing", root / "dangling")
    files.mkdir(root / "d")

    assert [files.exists(root / name) for name in ("f", "link", "dangling", "d")] == [True, True, False, True]
    assert (files.is_symlink(root / "dangling"), files.is_symlink(root / "f")) == (True, False)
    assert (files.is_file(root / "link"), files.is_dir(root / "link"), files.is_dir(root / "d")) == (True, False, True)
    assert (files.is_executable(root / "f"), files.is_executable(root / "d")) == (False, True)
    files.chmod(root / "link", 0o755)  # follows the link
    assert files.is_executable(root / "f")
    assert (files.size(root / "link"), files.read_text(root / "link")) == (1, "x")
    assert files.mtime(root / "link") == files.mtime(root / "f")
    assert files.readlink(root / "dangling") == root / "missing"
    with pytest.raises(OSError):
        files.readlink(root / "f")
    for read in (files.read_text, files.read_bytes, files.size, files.mtime):
        with pytest.raises(FileNotFoundError):
            read(root / "dangling")


def test_files_write_text(tree: Tree) -> None:
    files, root = tree.files, tree.root
    files.write_text(root / "a", "line\r\nend\n")
    files.write_text(root / "key", "secret", mode=0o600)

    assert files.read_bytes(root / "a") == b"line\r\nend\n"  # no newline translation
    assert (tree.mode(root / "a"), tree.mode(root / "key")) == (tree.new_file_mode, 0o600)
    files.chmod(root / "a", 0o640)
    files.write_text(root / "a", "kept its mode")
    files.write_text(root / "key", "changed", mode=0o640)
    assert (tree.mode(root / "a"), tree.mode(root / "key")) == (0o640, 0o640)
    files.symlink(root / "target", root / "link")
    files.write_text(root / "link", "through")  # a dangling link: its target is created
    assert (files.read_text(root / "target"), files.is_symlink(root / "link")) == ("through", True)
    with pytest.raises(FileNotFoundError):
        files.write_text(root / "no-folder" / "x", "")
    with pytest.raises(IsADirectoryError):
        files.write_text(root, "")


def test_files_change_the_tree_as_the_shell_commands_do(tree: Tree) -> None:
    files, root = tree.files, tree.root
    files.mkdir(root / "a" / "b" / "c")
    files.mkdir(root / "a" / "b")  # mkdir -p: already there is fine
    files.write_text(root / "a" / "f", "1")
    with pytest.raises(FileExistsError):
        files.mkdir(root / "a" / "f")
    files.symlink(root / "a", root / "la")

    files.remove(root / "la")  # the link, not the folder
    files.remove(root / "missing")
    with pytest.raises(IsADirectoryError):
        files.remove(root / "a")
    assert files.is_dir(root / "a") and not files.is_symlink(root / "la")

    files.write_text(root / "g", "2")
    files.rename(root / "g", root / "a" / "f")  # replaces
    assert files.read_text(root / "a" / "f") == "2" and not files.exists(root / "g")
    files.symlink(root / "nowhere", root / "dangling")
    with pytest.raises(FileExistsError):
        files.symlink(root / "a", root / "dangling")

    files.symlink(root / "a", root / "la")
    files.remove_tree(root / "la")  # a link to a folder: only the link goes
    assert files.is_dir(root / "a" / "b" / "c")
    files.remove_tree(root / "a")
    files.remove_tree(root / "a")
    assert files.iterdir(root) == [root / "dangling"]


def test_files_resolve_and_iterdir(tree: Tree) -> None:
    files, root = tree.files, tree.root
    files.mkdir(root / "d" / "e")
    files.write_text(root / "d" / ".hidden", "")
    files.symlink(root / "d", root / "ld")

    assert files.resolve(root / "ld" / "e" / ".." / "x") == root / "d" / "x"
    assert files.resolve(root / "ld" / "missing" / ".." / "y") == root / "d" / "y"
    assert files.resolve(root / "ld" / "missing" / "z") == root / "d" / "missing" / "z"
    assert files.iterdir(root / "ld") == [root / "ld" / ".hidden", root / "ld" / "e"]
    with pytest.raises(FileNotFoundError):
        files.iterdir(root / "missing")
    with pytest.raises(NotADirectoryError):
        files.iterdir(root / "d" / ".hidden")


def build_models(files: Files, root: Path) -> Path:
    models = root / "models"
    for name in ("qwen27b-mtp", "qwen27b-base", "qwen-nvfp4", ".hidden"):
        files.mkdir(models / name)
    for path in ("qwen27b-mtp/model.safetensors", "qwen27b-mtp/config.json", "qwen27b-base/model.safetensors"):
        files.write_text(models / path, "")
    for path in (".hidden/x.json", "qwen-nvfp4/.part.json", "notes.txt", "Zeta", "a_b"):
        files.write_text(models / path, "")
    files.mkdir(root / "store" / "deepseek")
    files.write_text(root / "store" / "deepseek" / "shard-1.gguf", "")
    files.symlink(root / "store" / "deepseek", models / "deepseek41")
    files.symlink(root / "nowhere", models / "dangling.json")
    return models


GLOBS = [
    "*", "qwen27b-*", "*/model.safetensors", "*/*.json", "*.json", ".*", ".*/*", "*/.*", "deepseek41/*", "dang*",
    "qwen*/config.json", "[a-z]*", "[!q]*", "?eta", "*/missing", "missing/*", "notes.txt",
]  # fmt: skip


def test_glob_agrees_with_memory_files(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    local, memory = LocalFiles(), MemoryFiles()
    local_models, memory_models = build_models(local, root), build_models(memory, root)

    for pattern in GLOBS:
        assert local.glob(local_models, pattern) == memory.glob(memory_models, pattern), pattern
    assert local.glob(root / "missing", "*") == []


def bash_glob(directory: Path, pattern: str, collation: str) -> list[Path]:
    script = 'shopt -s nullglob; IFS=; for p in "$1"/$2; do printf "%s\\0" "$p"; done'
    env = {"PATH": os.environ["PATH"], "LC_ALL": collation}
    result = subprocess.run(
        [BASH, "-c", script, "_", str(directory), pattern], env=env, capture_output=True, check=True
    )
    return [Path(item) for item in result.stdout.decode().split("\0") if item]


@LINUX
def test_glob_matches_bash(tmp_path: Path) -> None:
    files = LocalFiles()
    models = build_models(files, tmp_path.resolve())

    for pattern in GLOBS:
        assert files.glob(models, pattern) == bash_glob(models, pattern, "C"), pattern


@pytest.fixture
def en_us_collation() -> Iterator[str]:
    before = locale.setlocale(locale.LC_COLLATE)
    for name in ("en_US.UTF-8", "en_US.utf8"):
        with contextlib.suppress(locale.Error):
            locale.setlocale(locale.LC_COLLATE, name)
            break
    else:
        pytest.skip("the en_US.UTF-8 locale is not installed here")
    yield name
    locale.setlocale(locale.LC_COLLATE, before)


@LINUX
def test_glob_sorts_as_bash_does_under_en_us(tmp_path: Path, en_us_collation: str) -> None:
    files = LocalFiles()
    root = tmp_path.resolve()
    for name in ("qwen27b-mtp", "qwen-nvfp4", "qwen27b-base", "Qwen", "qwen_x", "deepseek", "DeepSeek-V4"):
        files.mkdir(root / name)

    found = files.glob(root, "*")

    assert found == bash_glob(root, "*", en_us_collation)
    names = [path.name for path in found]
    assert names.index("qwen-nvfp4") > names.index("qwen27b-mtp")  # codepoint order puts it first
    assert files.iterdir(root) == found


ROUNDS_UP_NS = 1_700_000_000_999_999_900  # its float rounds up to the next second (review of Task 11, F1)


@pytest.mark.parametrize("kind", ["LocalFiles", "MemoryFiles"])
def test_mtime_ns_gives_the_whole_seconds_stat_prints(tmp_path: Path, kind: str) -> None:
    # `stat -L -c %Y` (spark-llm.sh 591) prints the whole seconds of the time, truncated; the float st_mtime can be a
    # second above it, so whole seconds come from the nanoseconds.
    path = tmp_path.resolve() / "shard.gguf"
    files: Files
    if kind == "LocalFiles":
        path.write_text("x")
        os.utime(path, ns=(ROUNDS_UP_NS, ROUNDS_UP_NS))
        files = LocalFiles()
        form = ["-c", "%Y"] if sys.platform == "linux" else ["-f", "%m"]  # GNU stat, or BSD stat on the Mac
        printed = subprocess.run(["stat", "-L", *form, str(path)], capture_output=True, text=True, check=True).stdout
        assert printed == "1700000000\n"
    else:
        memory = MemoryFiles()
        memory.add_file(path, b"x", mtime_ns=ROUNDS_UP_NS)
        files = memory

    assert files.mtime_ns(path) == ROUNDS_UP_NS
    assert files.mtime_ns(path) // 1_000_000_000 == 1_700_000_000
    assert int(files.mtime(path)) == 1_700_000_001  # the float rounds up: why the port has mtime_ns
