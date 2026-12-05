"""MemoryFiles: the Files port's shell semantics, in memory."""

import locale
from pathlib import Path

import pytest

from spark_llm.ports import glob_sort_key
from tests.fakes import FakeClock, MemoryFiles

UNSCRIPTED = pytest.fail.Exception  # what a strict fake raises: a test failure, never caught by `except Exception`


def test_memory_files_glob_sorted() -> None:
    files = MemoryFiles()
    for name in ("qwen27b-mtp", "qwen-nvfp4", "deepseek", "qwen27b-base", ".hidden"):
        files.add_dir(Path("/m/models") / name)
    files.add_file(Path("/m/models/qwen-notes.txt"))

    found = files.glob(Path("/m/models"), "*")

    assert found == sorted(found, key=glob_sort_key)
    assert {path.name for path in found} == {"qwen27b-mtp", "qwen-nvfp4", "deepseek", "qwen27b-base", "qwen-notes.txt"}
    assert files.glob(Path("/m/models"), "qwen27b-*") == [Path("/m/models/qwen27b-base"), Path("/m/models/qwen27b-mtp")]


def test_glob_order_follows_the_process_collation(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bash sorts a glob's expansions with strcoll; glob_sort_key is strxfrm, so a locale whose collation differs
    # from codepoint order (en_US.UTF-8 on the Spark) reorders MemoryFiles and LocalFiles alike.
    files = MemoryFiles()
    for name in ("ab", "ba", "ca"):
        files.add_dir(Path("/m") / name)

    assert files.glob(Path("/m"), "*") == [Path("/m/ab"), Path("/m/ba"), Path("/m/ca")]  # C: codepoint order

    monkeypatch.setattr(locale, "strxfrm", lambda text: text[::-1])  # a stand-in collation: by the reversed path

    assert files.glob(Path("/m"), "*") == [Path("/m/ba"), Path("/m/ca"), Path("/m/ab")]
    assert files.iterdir(Path("/m")) == [Path("/m/ba"), Path("/m/ca"), Path("/m/ab")]


def test_memory_files_glob_follows_shell_rules() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/a.safetensors"))
    files.add_file(Path("/m/b.safetensors"))
    files.add_file(Path("/m/.part.safetensors"))
    files.add_file(Path("/m/B.SAFETENSORS"))
    files.add_symlink(Path("/m/gone.safetensors"), Path("/nowhere"))  # a dangling link is still listed

    assert files.glob(Path("/m"), "*.safetensors") == [
        Path("/m/a.safetensors"),
        Path("/m/b.safetensors"),
        Path("/m/gone.safetensors"),
    ]
    assert files.glob(Path("/m"), ".*") == [Path("/m/.part.safetensors")]
    assert files.glob(Path("/m"), "[ab].safetensors") == [Path("/m/a.safetensors"), Path("/m/b.safetensors")]
    assert files.glob(Path("/m"), "?.safetensors") == [Path("/m/a.safetensors"), Path("/m/b.safetensors")]
    assert files.glob(Path("/nowhere"), "*") == []
    assert files.glob(Path("/m/a.safetensors"), "*") == []


def test_memory_files_glob_spans_levels() -> None:
    files = MemoryFiles()
    files.add_file(Path("/ps/engine/v2/strata"))
    files.add_file(Path("/ps/engine/v1/strata"))
    files.add_dir(Path("/ps/engine/v3"))
    files.add_file(Path("/ps/engine/file"))
    files.add_dir(Path("/real/v4"))
    files.add_file(Path("/real/v4/strata"))
    files.add_symlink(Path("/ps/engine/v4"), Path("/real/v4"))  # a linked folder is followed

    assert files.glob(Path("/ps"), "engine/*/strata") == [
        Path("/ps/engine/v1/strata"),
        Path("/ps/engine/v2/strata"),
        Path("/ps/engine/v4/strata"),
    ]


@pytest.mark.parametrize(
    "pattern",
    [
        "", "/abs/*", "a//b", "../*", "./*", "[^a]*", "a\\*",
        # a bash character class: fnmatch reads `[[:digit:]]` as the set `[[:digt]` followed by `]` (Checkpoint 1, F9)
        "shard-[[:digit:]].gguf", "*[[:alpha:]]", "x[![:space:]]",
        # brace expansion, which the shell does before globbing and fnmatch never does
        "model-{1,2}.gguf", "{a,b}/*", "part-{01..04}",
    ],
)  # fmt: skip
def test_memory_files_glob_refuses_patterns_the_shell_would_read_differently(pattern: str) -> None:
    with pytest.raises(ValueError, match="pattern"):
        MemoryFiles().glob(Path("/m"), pattern)


@pytest.mark.parametrize("pattern", ["{literal}", "a{b", "c}d", "a:b", "x[:"])
def test_memory_files_glob_takes_braces_and_colons_that_expand_nothing(pattern: str) -> None:
    files = MemoryFiles()
    files.add_file(Path("/m") / pattern)

    assert files.glob(Path("/m"), pattern) == [Path("/m") / pattern]


def test_memory_files_symlinks_have_shell_test_semantics() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/real/model.gguf"), b"12345", mtime=1700000000.0)
    files.add_symlink(Path("/m/link.gguf"), Path("real/model.gguf"))  # relative: from the link's folder
    files.add_symlink(Path("/m/dangling"), Path("/m/real/gone"))
    files.add_symlink(Path("/m/dirlink"), Path("/m/real"))

    assert files.exists(Path("/m/link.gguf")) and files.is_file(Path("/m/link.gguf"))
    assert files.is_symlink(Path("/m/link.gguf"))
    assert not files.is_symlink(Path("/m/real/model.gguf"))
    assert files.size(Path("/m/link.gguf")) == 5
    assert files.mtime(Path("/m/link.gguf")) == 1700000000.0
    assert files.read_bytes(Path("/m/link.gguf")) == b"12345"
    assert files.readlink(Path("/m/link.gguf")) == Path("real/model.gguf")
    assert files.resolve(Path("/m/link.gguf")) == Path("/m/real/model.gguf")
    assert files.resolve(Path("/m/dirlink/model.gguf")) == Path("/m/real/model.gguf")
    assert files.resolve(Path("/m/dirlink/../real/./x")) == Path("/m/real/x")  # missing tail kept, like readlink -f

    assert not files.exists(Path("/m/dangling"))  # [ -e ] follows the link
    assert files.is_symlink(Path("/m/dangling"))  # [ -L ] does not
    assert not files.is_file(Path("/m/dangling"))
    assert files.is_dir(Path("/m/dirlink"))
    assert files.is_file(Path("/m/dirlink/model.gguf"))
    with pytest.raises(FileNotFoundError):
        files.size(Path("/m/dangling"))
    with pytest.raises(OSError, match="not a symbolic link"):
        files.readlink(Path("/m/real/model.gguf"))


def test_memory_files_reports_a_symlink_loop() -> None:
    files = MemoryFiles()
    files.add_symlink(Path("/m/a"), Path("/m/b"))
    files.add_symlink(Path("/m/b"), Path("/m/a"))

    assert not files.exists(Path("/m/a"))
    with pytest.raises(OSError, match="symbolic links"):
        files.read_text(Path("/m/a"))


def test_memory_files_reads() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/run.sh"), "#!/bin/sh\n", mode=0o755)
    files.add_file(Path("/m/README"), "héllo\n")
    files.add_dir(Path("/m/sub"))

    assert files.read_text(Path("/m/README")) == "héllo\n"
    assert files.size(Path("/m/README")) == len("héllo\n".encode())
    assert files.is_executable(Path("/m/run.sh"))
    assert not files.is_executable(Path("/m/README"))
    assert not files.is_executable(Path("/m/missing"))
    assert files.iterdir(Path("/m")) == [Path("/m/README"), Path("/m/run.sh"), Path("/m/sub")]
    assert files.is_dir(Path("/")) and files.iterdir(Path("/")) == [Path("/m")]
    with pytest.raises(FileNotFoundError):
        files.read_text(Path("/m/missing"))
    with pytest.raises(IsADirectoryError):
        files.read_bytes(Path("/m/sub"))
    with pytest.raises(NotADirectoryError):
        files.iterdir(Path("/m/README"))
    with pytest.raises(FileNotFoundError):
        files.iterdir(Path("/m/missing"))


def test_memory_files_refuses_relative_paths() -> None:
    with pytest.raises(ValueError, match="absolute"):
        MemoryFiles().exists(Path("models"))


def test_memory_files_sized_placeholder_has_a_size_and_no_contents() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/model-00001-of-00009.safetensors"), size=5_000_000_000)

    assert files.size(Path("/m/model-00001-of-00009.safetensors")) == 5_000_000_000
    with pytest.raises(UNSCRIPTED, match="placeholder"):
        files.read_bytes(Path("/m/model-00001-of-00009.safetensors"))
    with pytest.raises(ValueError, match="size"):
        files.add_file(Path("/m/x"), b"data", size=10)


def test_memory_files_write_text() -> None:
    clock = FakeClock()
    files = MemoryFiles(clock=clock)
    files.add_dir(Path("/home/spark-llm"))
    clock.advance(30)

    files.write_text(Path("/home/spark-llm/.api_key"), "k\n", mode=0o600)
    files.write_text(Path("/home/spark-llm/.active"), "qwen\n")

    assert files.read_text(Path("/home/spark-llm/.api_key")) == "k\n"
    assert files.mode(Path("/home/spark-llm/.api_key")) == 0o600
    assert files.mode(Path("/home/spark-llm/.active")) == 0o644
    assert files.mtime(Path("/home/spark-llm/.active")) == clock.now().timestamp()
    files.write_text(Path("/home/spark-llm/.api_key"), "k2\n")
    assert files.mode(Path("/home/spark-llm/.api_key")) == 0o600  # rewriting keeps the mode
    with pytest.raises(FileNotFoundError):
        files.write_text(Path("/home/missing/x"), "")
    with pytest.raises(IsADirectoryError):
        files.write_text(Path("/home/spark-llm"), "")


def test_memory_files_write_through_a_symlink_writes_its_target() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/real.json"), "{}")
    files.add_symlink(Path("/m/link.json"), Path("/m/real.json"))

    files.write_text(Path("/m/link.json"), "[]")

    assert files.read_text(Path("/m/real.json")) == "[]"
    assert files.is_symlink(Path("/m/link.json"))


def test_memory_files_mkdir_is_mkdir_p() -> None:
    files = MemoryFiles()
    files.mkdir(Path("/a/b/c"))
    files.mkdir(Path("/a/b/c"))
    files.add_file(Path("/a/file"))

    assert files.is_dir(Path("/a/b/c"))
    with pytest.raises(FileExistsError):
        files.mkdir(Path("/a/file"))
    with pytest.raises(NotADirectoryError):
        files.mkdir(Path("/a/file/sub"))  # what Path.mkdir(parents=True, exist_ok=True) raises there


def test_memory_files_remove_is_rm_f() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/real"))
    files.add_symlink(Path("/m/link"), Path("/m/real"))
    files.add_dir(Path("/m/dir"))

    files.remove(Path("/m/link"))
    files.remove(Path("/m/missing"))

    assert not files.is_symlink(Path("/m/link"))
    assert files.exists(Path("/m/real"))  # the link went, not its target
    files.remove(Path("/m/real"))
    assert not files.exists(Path("/m/real"))
    with pytest.raises(IsADirectoryError):
        files.remove(Path("/m/dir"))


def test_memory_files_delete_tree_is_another_programs_rm_rf() -> None:
    files = MemoryFiles()
    files.add_file(Path("/keep/data"))
    files.add_file(Path("/m/pack/a/b"))
    files.add_symlink(Path("/m/pack/link"), Path("/keep"))
    files.add_symlink(Path("/m/linkdir"), Path("/keep"))

    files.delete_tree(Path("/m/pack"))
    files.delete_tree(Path("/m/linkdir"))  # the link, not the folder it names
    files.delete_tree(Path("/m/missing"))

    assert files.iterdir(Path("/m")) == []
    assert files.read_bytes(Path("/keep/data")) == b""
    with pytest.raises(PermissionError):
        files.delete_tree(Path("/"))


def test_memory_files_rename_replaces_like_mv() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/f.part"), b"new", mtime=5.0)
    files.add_file(Path("/m/f"), b"old")
    files.add_file(Path("/m/d/inner"))

    files.rename(Path("/m/f.part"), Path("/m/f"))
    files.rename(Path("/m/d"), Path("/m/e"))

    assert files.read_bytes(Path("/m/f")) == b"new"
    assert files.mtime(Path("/m/f")) == 5.0
    assert not files.exists(Path("/m/f.part"))
    assert files.is_file(Path("/m/e/inner")) and not files.exists(Path("/m/d"))
    with pytest.raises(FileNotFoundError):
        files.rename(Path("/m/missing"), Path("/m/x"))
    with pytest.raises(FileNotFoundError):
        files.rename(Path("/m/f"), Path("/nowhere/f"))
    with pytest.raises(IsADirectoryError):
        files.rename(Path("/m/f"), Path("/m/e"))
    with pytest.raises(OSError, match="into itself"):
        files.rename(Path("/m/e"), Path("/m/e/sub"))


def test_memory_files_symlink_is_ln_s() -> None:
    files = MemoryFiles()
    files.add_dir(Path("/m"))

    files.symlink(Path("../other/x"), Path("/m/x"))

    assert files.readlink(Path("/m/x")) == Path("../other/x")
    with pytest.raises(FileExistsError):
        files.symlink(Path("/y"), Path("/m/x"))  # even a dangling link is in the way
    with pytest.raises(FileNotFoundError):
        files.symlink(Path("/y"), Path("/missing/x"))


# A modification time whose float rounds up to the next second: CPython builds st_mtime as sec + nsec * 1e-9 in a
# double, whose step near 1.7e9 s is about 2.4e-7 s (review of Task 11, F1).
ROUNDS_UP_NS = 1_700_000_000_999_999_900


def test_memory_files_keep_the_mtime_in_whole_nanoseconds() -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/a.gguf"), b"x", mtime_ns=ROUNDS_UP_NS)
    files.add_file(Path("/m/b.gguf"), b"x", mtime=1_700_000_000.5)
    files.add_symlink(Path("/m/link.gguf"), Path("a.gguf"))

    assert files.mtime_ns(Path("/m/link.gguf")) == ROUNDS_UP_NS  # follows the link, as stat -L
    assert files.mtime_ns(Path("/m/a.gguf")) // 1_000_000_000 == 1_700_000_000  # what `stat -c %Y` prints
    assert files.mtime(Path("/m/a.gguf")) == 1_700_000_001.0  # the float, as os.stat's st_mtime rounds it
    assert files.mtime_ns(Path("/m/b.gguf")) == 1_700_000_000_500_000_000
    assert files.mtime(Path("/m/b.gguf")) == 1_700_000_000.5
    with pytest.raises(ValueError, match="mtime"):
        files.add_file(Path("/m/c.gguf"), mtime=1.0, mtime_ns=1)
    with pytest.raises(FileNotFoundError):
        files.mtime_ns(Path("/m/missing"))


def test_has_content_is_test_s() -> None:
    # `[ -s path ]`: there (through links), and not empty; a folder counts (its size is never zero to `test`)
    from spark_llm.ports import has_content

    files = MemoryFiles()
    files.add_file(Path("/m/full"), b"x")
    files.add_file(Path("/m/empty"), b"")
    files.add_dir(Path("/m/folder"))
    files.add_symlink(Path("/m/link"), Path("/m/full"))
    files.add_symlink(Path("/m/dangling"), Path("/m/gone"))

    found = {
        name: has_content(files, Path("/m") / name) for name in ("full", "empty", "folder", "link", "dangling", "none")
    }

    assert found == {"full": True, "empty": False, "folder": True, "link": True, "dangling": False, "none": False}


def test_has_content_of_a_file_removed_while_it_looks_is_false() -> None:
    # `[ -s ]` is one stat: a file another tool removes between has_content's two looks is not there, never an error
    # (LinuxProcesses read its PID files this way before it took has_content: checkpoint 3, F5).
    from spark_llm.ports import has_content

    class Removing(MemoryFiles):
        def size(self, path: Path) -> int:
            self.remove(path)
            return super().size(path)

    files = Removing()
    files.add_file(Path("/m/.velogb10.pid"), b"4242 777\n")

    assert has_content(files, Path("/m/.velogb10.pid")) is False
