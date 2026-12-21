"""GGUF weights as llama.cpp and PolyStrata find them (spark-llm.sh first_gguf, gguf_shards, missing_shards 354-362):
the model's first shard, never a separate draft model or image projector in the same folder, and its other shards.
Shared by the llamacpp engine (Task 13) and polystrata (Task 19)."""

import fnmatch
import re
from collections.abc import Collection
from pathlib import Path

from spark_llm.ports import Files, collation_key, has_content

_SPLIT = re.compile(r"(.*)-00001-of-([0-9]{5})\.gguf")


def _wanted(name: str) -> bool:
    """`-name '*.gguf' ! -iname '*mtp-draft*' ! -iname 'mmproj*'` (find matches a leading dot too)."""
    lower = name.lower()
    return (
        fnmatch.fnmatchcase(name, "*.gguf")
        and not fnmatch.fnmatchcase(lower, "*mtp-draft*")
        and not fnmatch.fnmatchcase(lower, "mmproj*")
    )


def _found(files: Files, folder: Path) -> list[Path]:
    """Every entry under `folder` find lists, links included, descending only into folders that are not links."""
    found = []
    for entry in files.iterdir(folder):
        if _wanted(entry.name):
            found.append(entry)
        if files.is_dir(entry) and not files.is_symlink(entry):
            found += _found(files, entry)
    return found


def first_gguf(files: Files, folder: Path, *, but: Collection[Path] = ()) -> Path | None:
    """first_gguf: `find -H <folder> -name '*.gguf' ! -iname '*mtp-draft*' ! -iname 'mmproj*' | sort | head -1`, the
    model's GGUF (its first shard); None when there is none, or no folder (it may be a link to one). The paths in `but`
    are never it (a PLE table the build names, which is no model of its own: polystrata's ple_table, Task 32)."""
    if not files.is_dir(folder):
        return None
    found = [path for path in _found(files, folder) if path not in but]
    return min(found, key=lambda path: collation_key(str(path))) if found else None


def gguf_shards(first: Path) -> list[Path]:
    """gguf_shards: the path of every shard of a split GGUF named `<stem>-00001-of-<NNNNN>.gguf`, in order; `first`
    alone when its name is not that of a first shard."""
    match = _SPLIT.fullmatch(str(first))
    if match is None:
        return [first]
    stem, count = match.group(1), match.group(2)
    return [Path(f"{stem}-{index:05d}-of-{count}.gguf") for index in range(1, int(count, 10) + 1)]


def missing_shards(files: Files, first: Path) -> list[str]:
    """missing_shards: `GGUF shard <name>` for each shard that is not there or is empty (`[ -s ]`)."""
    return [f"GGUF shard {shard.name}" for shard in gguf_shards(first) if not has_content(files, shard)]
