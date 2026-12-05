"""Bash's word splitting and pathname expansion, as the Bash script applies them to an unquoted expansion
(`${LLAMA_EXTRA:-${TIEL_EXTRA:-}}`, `${VG_EXTRA:-}`): the words an engine (and, later, a benchmark: CYBENCH and
Aider extras) passes on from a variable's text. Shell semantics, not the engine contract (core.engine), which uses
it through Engine.words."""

import re
from pathlib import Path

from spark_llm.core.context import Ctx
from spark_llm.errors import SparkLlmError
from spark_llm.ports import collation_key, glob_match, has_magic

_IFS = re.compile(r"[ \t\n]+")
_SLASHES = re.compile(r"(/+)")
# What fnmatch cannot read as bash does in a pattern: a character class inside brackets, and a backslash (an escape in
# bash's pattern). A word holding one with a wildcard is refused rather than globbed differently.
_UNMATCHABLE = re.compile(r"\[:[A-Za-z]+:\]|\\")


def _words(text: str) -> list[str]:
    """`text` split as the default IFS splits an unquoted expansion: on runs of spaces, tabs and newlines."""
    return [word for word in _IFS.split(text) if word]


def _check(word: str) -> None:
    """Refuse a word with a wildcard and a character class or a backslash, which fnmatch cannot read as bash does."""
    if has_magic(word) and _UNMATCHABLE.search(word):
        raise SparkLlmError(f"cannot expand the word '{word}' as bash would (a *_EXTRA value)")


def check_words(text: str) -> None:
    """Refuse `text` when shell_words would (a word with a wildcard and a character class or a backslash), from the
    text alone: nothing is globbed or read. A start checks its engine's *_EXTRA text with it before anything is
    stopped (core.lifecycle), so a word that cannot be passed on never takes the serving model down."""
    for word in _words(text):
        _check(word)


def shell_words(ctx: Ctx, text: str) -> list[str]:
    """`text` as an unquoted `${VAR:-}` becomes arguments in the Bash script (`${LLAMA_EXTRA:-${TIEL_EXTRA:-}}`,
    `${VG_EXTRA:-}`): split on runs of spaces, tabs and newlines (the default IFS), and each word with a wildcard
    (`*`, `?`, `[`) replaced by the paths it names, as bash globs it (`_glob`), sorted as bash sorts them; a word that
    names nothing stays as it is. Quotes and braces in the text are plain characters, as in an expansion's words (no
    brace expansion after a parameter expansion). A word with a wildcard and a character class or a backslash is
    refused rather than globbed differently (check_words; listed: differences.toml, extra-word-class-or-backslash)."""
    words: list[str] = []
    for word in _words(text):
        if not has_magic(word):
            words.append(word)
            continue
        _check(word)
        found = _glob(ctx, word)
        words += sorted(found, key=collation_key) if found else [word]
    return words


def _glob(ctx: Ctx, word: str) -> list[str]:
    """The paths bash's pathname expansion gives for `word`: each part between slashes with a wildcard matched against
    its folder's entries (a leading dot only by a leading dot; a bracket expression opened by `[^` read as `[!`), the
    others taken as written (`.` and `..` included). The slashes after a plain part are kept as written; those after a
    wildcard part become one (glob_filename joins each match to the rest with one `/`). A part followed by a slash
    names only folders (links to them included), and the whole path must exist. A folder that cannot be listed (no
    read permission, gone meanwhile) gives nothing, as in bash. A relative word is read in the run's folder
    (Settings.folder); in one that is gone, nothing matches."""
    files = ctx.files
    pieces = _SLASHES.split(word)  # parts at the even places, the slashes between them at the odd ones
    if pieces[0] == "":
        start = Path("/")
    else:
        folder = ctx.settings.folder()
        if folder is None:
            return []
        start = folder
    found: list[tuple[str, Path]] = [("", start)]
    for index in range(0, len(pieces), 2):
        part = pieces[index]
        slashes = pieces[index + 1] if index + 1 < len(pieces) else ""
        step: list[tuple[str, Path]] = []
        for shown, path in found:
            if part == "" or not has_magic(part):  # as written: the path is checked once it is whole
                candidates, after = [(part, path / part if part else path)], slashes
            else:
                candidates, after = _matches(ctx, path, _negation_as_fnmatch(part)), "/" if slashes else ""
            for name, entry in candidates:
                if slashes and not files.is_dir(entry):
                    continue  # a part followed by a slash names a folder
                step.append((shown + name + after, entry))
        found = step
    return [shown for shown, path in found if files.exists(path) or files.is_symlink(path)]


def _matches(ctx: Ctx, folder: Path, pattern: str) -> list[tuple[str, Path]]:
    """The entries of `folder` whose name matches the pattern part; none when it is not a folder or cannot be
    listed."""
    if not ctx.files.is_dir(folder):
        return []
    try:
        entries = ctx.files.iterdir(folder)
    except OSError:
        return []
    return [(entry.name, entry) for entry in entries if glob_match(entry.name, pattern)]


def _negation_as_fnmatch(part: str) -> str:
    """`part` with each bracket expression opened by `[^` (bash's other negation, which fnmatch reads as a `^`
    member) opened by `[!` instead. A `[^` inside a bracket expression (`[[^]`) is a member and stays; a `[` with no
    `]` after it is a plain character, as both read it."""
    out: list[str] = []
    index = 0
    while index < len(part):
        if part[index] != "[":
            out.append(part[index])
            index += 1
            continue
        first = index + 1 + (part[index + 1 : index + 2] in ("!", "^"))
        close = part.find("]", first + (part[first : first + 1] == "]"))  # a `]` first is a member
        if close == -1:
            out.append("[")
            index += 1
            continue
        body = part[index + 1 : close]
        out.append("[" + ("!" + body[1:] if body.startswith("^") else body) + "]")
        index = close + 1
    return "".join(out)
