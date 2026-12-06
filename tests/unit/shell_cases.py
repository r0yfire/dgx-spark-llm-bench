"""The bash-comparison cases of core.shellwords and core.strata_server.printed, shared by two tiers: the unit tier runs
them against the first bash on PATH (the Mac's /bin/bash 3.2 in the gate), the integration tier against /bin/bash
on the Spark, the oracle's bash 5.2 (tests/integration/test_bash_cases.py; checkpoint 4, F3). The same texts and
checks either way, each comparing the package with what the oracle's own code gives on the same tree, the call's
stdout and stderr captured apart (oracle_calls_apart): stderr must be empty, but for bash's own warning where a
command substitution drops a NUL byte (4.4 and later; review of Task 20, N1)."""

import json
import os
from pathlib import Path

import pytest

from spark_llm.core.shellwords import shell_words
from spark_llm.core.strata_server import printed
from tests.fakes import MemoryFiles
from tests.unit.machine import Machine, machine
from tests.unit.oracle_shell import oracle_calls_apart

EXTRA = "--a 'b c'  x*  \"*\""

# The texts an unquoted ${V:-} gets split and globbed from, in the folder `mirrored` makes.
WORDS = [
    EXTRA, "", "   ", "a\tb\nc  d", "x?.txt", "nomatch*", "[x]1.txt", "x[12].txt", ".h*", "*", "sub/*", "a=b\\c",
    # the review of Task 13's table (F-b): a dot part, a trailing slash, braces, a JSON value with a bracket list
    "./x*", "x*/", "sub/./*", "./sub/../x?.txt", "{a,b}*", '{"type":"array","items":["a","b"]}', "x[^2].txt",
    "x[!2].txt", "sub//a*", "*/",
    # the re-review of the fix (N1, N4): slashes after a wildcard part fold to one; `[^` inside a bracket
    "x*//f", "x*//", "l*//*", "l*//", "x*///f", "[[^]x", "[^x]1.txt",
]  # fmt: skip
# A word that names its folder's `.` and `..` entries: bash 5.2 skips them (globskipdots, on by default), as the
# package does (Files.iterdir lists neither); bash 3.2 names them. So these run against bash 5.2 or later only.
DOT_WORDS = [".*", "sub/.*", "x*/.*", ".?", "..*", "*/.*"]
ABSOLUTE = ["//{work}/x*", "{work}/x*/", "{work}//sub/*", "{work}/sub/../x?.txt", "{work}/x*//f", "//{work}//l*//*"]
UP = "../x* ../sub/? .."
UNREADABLE = ["locked/*", "loc*/*", "locked/x*", "--a"]
WORK_FILES = ("x1.txt", "x2.txt", ".hidden", "sub/a", "sub/b", "xa/f", "1a", "^x")

PRINTED = {"plain": "0.3.1", "newlines at the end": "a b\n\n", "a NUL": "a\x00b\x00", "a lone surrogate": "a\ud800",
           "newlines inside": "a\nb", "empty": ""}  # fmt: skip
NUL_WARNING = "warning: command substitution: ignored null byte in input"  # bash 4.4 and later, on stderr


def mirrored(tmp_path: Path) -> tuple[Path, Machine]:
    """The run's folder on disk (for the oracle) and in the fakes at the same path (for the package), with a link to
    one of its folders (`l-sub` -> `sub`)."""
    work = tmp_path / "work"
    m = machine()
    for name in WORK_FILES:
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_text("")
        m.files.add_file(work / name)
    (work / "l-sub").symlink_to("sub")
    m.files.add_symlink(work / "l-sub", Path("sub"))
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"cwd": work}))
    return work, m


def bash_words(bash: str, text: str, before: str = "") -> str:
    """What the oracle's `for w in ${V:-}` gives for V=`text` (after `before`, a `cd ... &&`): each word as `<word>`.
    The loop prints nothing on stderr and ends with status 0."""
    [(status, out, err)] = oracle_calls_apart([f'{before}for w in ${{V:-}}; do printf "<%s>" "$w"; done'], {"V": text},
                                              bash=bash)  # fmt: skip
    assert (status, err) == (0, "")
    return out


def package_words(m: Machine, text: str) -> str:
    return "".join(f"<{word}>" for word in shell_words(m.ctx, text))


def check_split_and_glob(text: str, tmp_path: Path, bash: str) -> None:
    """An unquoted ${LLAMA_EXTRA:-...} in the oracle's command (spark-llm.sh 1518): split on blanks, each word with a
    wildcard globbed in the current folder, a word naming nothing kept as written. Braces are plain characters in an
    expansion's words (brace expansion comes before parameter expansion)."""
    work, m = mirrored(tmp_path)

    assert package_words(m, text) == bash_words(bash, text, f"cd {work} && ")


def check_absolute(pattern: str, tmp_path: Path, bash: str) -> None:
    """An absolute word keeps its slashes as written where bash keeps them."""
    work, m = mirrored(tmp_path)
    text = pattern.format(work=str(work).lstrip("/") if pattern.startswith("//") else work)

    assert package_words(m, text) == bash_words(bash, text)


def check_up_from_a_sub_folder(tmp_path: Path, bash: str) -> None:
    work, m = mirrored(tmp_path)
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"cwd": work / "sub"}))

    assert package_words(m, UP) == bash_words(bash, UP, f"cd {work}/sub && ")


class Unreadable(MemoryFiles):
    """MemoryFiles whose listing of one folder fails as a folder without read permission does."""

    def __init__(self, locked: Path) -> None:
        super().__init__()
        self.locked = locked

    def iterdir(self, directory: Path) -> list[Path]:
        if directory == self.locked:
            raise PermissionError(13, "Permission denied", str(directory))
        return super().iterdir(directory)


def check_unreadable(text: str, tmp_path: Path, bash: str) -> None:
    """bash's glob cannot list a folder it may not read (or one removed meanwhile): the word stays as written."""
    work = tmp_path / "work"
    (work / "locked").mkdir(parents=True)
    (work / "locked" / "x1").write_text("")
    files = Unreadable(work / "locked")
    files.add_file(work / "locked" / "x1")
    m = machine()
    object.__setattr__(m.ctx, "files", files)
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"cwd": work}))
    (work / "locked").chmod(0o000)
    try:
        oracle = bash_words(bash, text, f"cd {work} && ")
    finally:
        (work / "locked").chmod(0o755)

    if os.geteuid() != 0:  # root reads any folder: bash would list it
        assert oracle == f"<{text}>"
    assert package_words(m, text) == f"<{text}>"


def check_removed_folder(tmp_path: Path, bash: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """bash's glob cannot read a folder that is gone: the word stays as written."""
    gone = tmp_path / "gone"
    gone.mkdir()
    m = machine()
    monkeypatch.chdir(gone)
    gone.rmdir()

    oracle = bash_words(bash, "x* --a", f"mkdir {gone} && cd {gone} && rmdir {gone} && ")

    assert m.ctx.settings.cwd is None
    assert package_words(m, "x* --a") == oracle == "<x*><--a>"


def check_printed(case: str, tmp_path: Path, bash: str) -> None:
    """`$(python3 - ... <<'PY' ... print(value) ... PY 2>/dev/null || true)` (ps_engine_version 481-488, st_cfg_get
    754-760): bash drops NULs and the trailing newlines; a value UTF-8 cannot encode prints nothing (here under the C
    locale, Python's UTF-8 mode: a lone U+D800 is not one surrogateescape writes). The value is the call's stdout
    only: bash 4.4 and later also warn on stderr when the substitution drops a NUL (listed: differences.toml,
    printed-json-value-edges), which is not part of it."""
    text = PRINTED[case]
    (tmp_path / "v.json").write_text(json.dumps(text))
    script = f"import json; print(json.load(open({str(tmp_path / 'v.json')!r})))"
    [(status, said, err)] = oracle_calls_apart([f'v=$(python3 -c "{script}" 2>/dev/null || true); printf %s "$v"'],
                                               bash=bash)  # fmt: skip

    assert status == 0 and printed(text) == said
    assert err == "" or ("\x00" in text and err.endswith(NUL_WARNING) and "\n" not in err)
