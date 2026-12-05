"""The GGUF helpers llama.cpp and PolyStrata share (spark-llm.sh first_gguf, gguf_shards, missing_shards 354-362),
checked against the oracle's own functions on the same tree on disk."""

import os
from pathlib import Path

import pytest

from spark_llm.core.gguf import first_gguf, gguf_shards, missing_shards
from tests.fakes import MemoryFiles
from tests.unit.oracle_shell import call, oracle_calls

# name -> size (0: an empty file); a name ending in "/" is a folder; "@target" a link
TREE = {
    "Model-UD-Q4_K_XL-00002-of-00003.gguf": 5,
    "Model-UD-Q4_K_XL-00001-of-00003.gguf": 5,
    "Model-UD-Q4_K_XL-00003-of-00003.gguf": 0,  # empty: [ -s ] is false
    "mmproj-F16.gguf": 5,  # an image projector: never the model
    "MMPROJ-other.gguf": 5,  # -iname: any case
    "Flash-Next-MTP-Draft.gguf": 5,  # a draft model: never the model
    "notes.txt": 5,
    "sub/": 0,
    "sub/inner.gguf": 5,
}


def make(root: Path, files: MemoryFiles, base: Path) -> None:
    for name, size in TREE.items():
        if name.endswith("/"):
            (root / name).mkdir(parents=True)
            files.add_dir(base / name)
            continue
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"x" * size)
        files.add_file(base / name, b"x" * size)


def test_first_gguf_shards_and_missing_shards_match_the_oracle(tmp_path: Path) -> None:
    disk, base, files = tmp_path / "model", Path("/m/model"), MemoryFiles()
    make(disk, files, base)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "a.gguf").write_bytes(b"x")
    os.symlink(tmp_path / "elsewhere", disk / "linked")  # find -H follows only the folder it is given
    files.add_file(Path("/m/elsewhere/a.gguf"), b"x")
    files.add_symlink(base / "linked", Path("/m/elsewhere"))

    [(_, oracle_first)] = oracle_calls([call("first_gguf", str(disk))])
    first = first_gguf(files, base)

    assert oracle_first == f"{disk}/Model-UD-Q4_K_XL-00001-of-00003.gguf"
    assert first == base / "Model-UD-Q4_K_XL-00001-of-00003.gguf"
    [(_, shards), (_, missing)] = oracle_calls(
        [call("gguf_shards", oracle_first), call("missing_shards", oracle_first)]
    )
    assert [str(p).replace(str(base), str(disk)) for p in gguf_shards(first)] == shards.split("\n")
    assert missing_shards(files, first) == missing.split("\n") == ["GGUF shard Model-UD-Q4_K_XL-00003-of-00003.gguf"]


def test_first_gguf_of_a_missing_folder_or_one_without_gguf_is_none(tmp_path: Path) -> None:
    files = MemoryFiles()
    files.add_file(Path("/m/only/notes.txt"), b"x")
    files.add_file(Path("/m/drafts/x-mtp-draft.gguf"), b"x")
    (tmp_path / "drafts").mkdir()
    (tmp_path / "drafts" / "x-mtp-draft.gguf").write_bytes(b"x")

    answers = oracle_calls([call("first_gguf", str(tmp_path / "none")), call("first_gguf", str(tmp_path / "drafts"))])

    assert answers == [(0, ""), (0, "")]
    assert first_gguf(files, Path("/m/none")) is None
    assert first_gguf(files, Path("/m/only")) is None
    assert first_gguf(files, Path("/m/drafts")) is None


def test_first_gguf_through_a_link_to_the_folder(tmp_path: Path) -> None:
    # `find -H "$1"`: the folder may be a link (mdir of a model installed elsewhere); the path keeps the link's name
    files = MemoryFiles()
    files.add_file(Path("/real/w.gguf"), b"x")
    files.add_symlink(Path("/m/model"), Path("/real"))

    assert first_gguf(files, Path("/m/model")) == Path("/m/model/w.gguf")


@pytest.mark.parametrize(
    ("name", "shards"),
    [
        ("a-00001-of-00002.gguf", ["a-00001-of-00002.gguf", "a-00002-of-00002.gguf"]),
        ("a.gguf", ["a.gguf"]),
        ("a-00002-of-00002.gguf", ["a-00002-of-00002.gguf"]),  # not the first shard: itself only
        ("a-00001-of-0002.gguf", ["a-00001-of-0002.gguf"]),  # four digits: not a split name
    ],
)
def test_gguf_shards_as_the_oracle_names_them(name: str, shards: list[str]) -> None:
    [(_, oracle)] = oracle_calls([call("gguf_shards", f"/d/{name}")])

    assert [p.name for p in gguf_shards(Path("/d") / name)] == shards == [Path(s).name for s in oracle.split("\n")]
