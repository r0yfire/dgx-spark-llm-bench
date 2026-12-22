"""Fail when a link in the repository's Markdown files leads nowhere inside the repository.

    uv run python tools/check_links.py [--repo PATH] [FILE ...]

With no FILE it reads every Markdown file (`*.md`) under the repository, outside folders whose name starts with a dot
(.git, .venv, .pytest_cache). For each inline link or image (`[text](target)`, `![alt](target)`, its text wrapped over
lines of one paragraph or not) and each reference definition (`[name]: target`) outside code (fenced blocks and inline
code spans):

- a target with a scheme (`https:`, `mailto:`) is a link to another site: counted, never fetched;
- any other target is a path relative to the file (an absolute path is refused) that must name a file or folder
  inside the repository, each name in the case it has there (GitHub's names are case-sensitive, a Mac's file system is
  not); with an anchor (`path#name`, or `#name` for the file itself) the file must be Markdown and hold a heading whose
  GitHub anchor is `name`, or an HTML element with `id="name"` or `name="name"` outside code.

GitHub's heading anchor: the heading's rendered text (links as their text, emphasis without its `*` and its paired
`_`; a lone `_` and inline code as they are), lower case, every character but letters, digits, `-`, `_` and space
dropped, each space made `-`; a repeated anchor gets `-1`, `-2`, ... Only ATX headings (`#` to `######`) are read.

Exit status 0 when every link inside the repository leads where it says, 1 naming each one that does not (file, line,
target, why), 2 for a FILE that is not there.
"""

import argparse
import os
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
INLINE_LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*(<[^>]*>|[^\s)]+)(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)")
DEFINITION = re.compile(r"^ {0,3}\[[^\]]+\]:\s*(<[^>]*>|\S+)")
HTML_ID = re.compile(r"""<[a-zA-Z][^>]*?\s(?:id|name)\s*=\s*["']([^"']+)["']""")
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
CODE_SPAN = re.compile(r"(`+)([\s\S]+?)(?<!`)\1(?!`)")
MARKUP_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
# Underscore emphasis: a run that opens at a word's start, closed by the same run at a word's end (`_x_`, `__x__`). A
# lone `_` (`PS_`, `VLLM_*`) or one inside a word (`snake_case`) is a character, which GitHub keeps in the anchor.
UNDERSCORE_EMPHASIS = re.compile(r"(?<![A-Za-z0-9])(_+)(?=\S)(.+?)(?<=\S)\1(?![A-Za-z0-9])")
# What interrupts a paragraph in CommonMark: a bullet; an ordered marker starting at 1 (any other only inside a list);
# a thematic break; a setext heading's underline (which ends its heading's text); a blockquote's start (up to three
# spaces, then `>`) after a paragraph that is not quoted. A quoted paragraph runs on through a line without `>` (its
# lazy continuation) to a blank line or an empty quote line (`>` alone), which is a blank line inside the quote.
BULLET = re.compile(r"^\s*[-*+]\s")
ORDERED = re.compile(r"^\s*(\d{1,9})[.)]\s")
THEMATIC_BREAK = re.compile(r"^ {0,3}([-*_])(?: *\1){2,} *$")
SETEXT_UNDERLINE = re.compile(r"^ {0,3}(?:=+|-+) *$")
QUOTE = re.compile(r"^ {0,3}>")
EMPTY_QUOTE = re.compile(r"^ {0,3}>[ \t]*$")


@dataclass(frozen=True)
class Link:
    file: Path
    line: int
    target: str


def blank_code(text: str) -> str:
    """`text` with each inline code span made spaces (its line breaks kept, so line numbers still count)."""
    return CODE_SPAN.sub(lambda span: re.sub(r"[^\n]", " ", span.group(0)), text)


def list_item(line: str) -> bool:
    return BULLET.match(line) is not None or ORDERED.match(line) is not None


def interrupts(line: str, lines: list[str]) -> bool:
    """Whether `line` ends the paragraph `lines` holds so far (CommonMark's interruptions, approximately)."""
    if not lines:
        return False
    if THEMATIC_BREAK.match(line) or SETEXT_UNDERLINE.match(line) or BULLET.match(line):
        return True
    ordered = ORDERED.match(line)
    if ordered and (ordered.group(1) == "1" or list_item(lines[0])):
        return True
    return QUOTE.match(line) is not None and QUOTE.match(lines[0]) is None


def paragraphs(text: str) -> Iterator[tuple[int, str]]:
    """Each paragraph outside fenced code blocks (its lines up to a blank one or an empty quote line, or to a line that
    interrupts it: a heading, a list item, a thematic break, a setext underline, a blockquote's start; a table row and a
    heading are each one of their own), with the number of its first line, its inline code spans blanked out. A code
    span never crosses from one to the next, as in CommonMark."""
    fence: str | None = None
    lines: list[str] = []
    first = 0
    for number, line in enumerate([*text.splitlines(), ""], start=1):
        opened = FENCE.match(line)
        if fence is not None:
            if opened and opened.group(1)[0] == fence[0] and len(opened.group(1)) >= len(fence):
                fence = None
            continue
        alone = line.lstrip().startswith("|") or HEADING.match(line) is not None
        breaks = THEMATIC_BREAK.match(line) is not None or (bool(lines) and SETEXT_UNDERLINE.match(line) is not None)
        blank = not line.strip() or EMPTY_QUOTE.match(line) is not None
        if (blank or opened is not None or alone or breaks or interrupts(line, lines)) and lines:
            yield first, blank_code("\n".join(lines))
            lines = []
        if opened:
            fence = opened.group(1)
        elif alone:
            yield number, blank_code(line)
        elif not blank and not breaks:
            first = first if lines else number
            lines.append(line)


def slug(heading: str) -> str:
    """GitHub's anchor for a heading's text (before the -1, -2 of a repeated one): its rendered text, slugged."""
    text = MARKUP_LINK.sub(r"\1", heading)
    parts = re.split(r"(`+[^`]*`+)", text)  # inline code renders as it is, its underscores too
    text = "".join(part if part.startswith("`") else UNDERSCORE_EMPHASIS.sub(r"\2", part) for part in parts)
    text = re.sub(r"[^\w\- ]", "", text.lower())
    return text.replace(" ", "-")


def anchors(text: str) -> set[str]:
    """Every anchor a Markdown file has: its headings' (repeated ones numbered) and its HTML ids and names."""
    found: set[str] = set()
    seen: dict[str, int] = {}
    fence: str | None = None
    for line in text.splitlines():
        opened = FENCE.match(line)
        if fence is not None:
            if opened and opened.group(1)[0] == fence[0] and len(opened.group(1)) >= len(fence):
                fence = None
            continue
        if opened:
            fence = opened.group(1)
            continue
        heading = HEADING.match(line)
        if heading:
            base = slug(heading.group(2))
            count = seen.get(base, 0)
            seen[base] = count + 1
            found.add(base if count == 0 else f"{base}-{count}")
        found.update(HTML_ID.findall(blank_code(line)))
    return found


def links(path: Path, text: str) -> Iterator[Link]:
    for first, paragraph in paragraphs(text):
        for offset, line in enumerate(paragraph.split("\n")):
            definition = DEFINITION.match(line)
            if definition:
                yield Link(path, first + offset, definition.group(1).strip("<>"))
        for found in INLINE_LINK.finditer(paragraph):
            yield Link(path, first + paragraph.count("\n", 0, found.start()), found.group(1).strip("<>"))


def markdown_files(repo: Path) -> list[Path]:
    """Every *.md file under `repo`, outside folders whose name starts with a dot, in name order."""
    return sorted(
        path
        for path in repo.rglob("*.md")
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(repo).parts[:-1])
    )


def problem(repo: Path, link: Link, texts: dict[Path, str]) -> str | None:
    """Why `link` (inside the repository) leads nowhere, or None when it leads where it says."""
    path_part, _, anchor = link.target.partition("#")
    path_part = unquote(path_part)
    if path_part.startswith("/"):
        return "not a relative link"
    target = (link.file.parent / path_part).resolve() if path_part else link.file.resolve()
    if not target.is_relative_to(repo.resolve()):
        return "leads out of the repository"
    if not target.exists():
        return "no such file or folder"
    folder = repo.resolve()
    for name in target.relative_to(folder).parts:
        if name not in os.listdir(folder):
            return "no such file or folder (the case of a name differs)"
        folder = folder / name
    if not anchor:
        return None
    if target.suffix != ".md" or not target.is_file():
        return "an anchor in a file that is not Markdown cannot be checked"
    if target not in texts:
        texts[target] = target.read_text(encoding="utf-8")
    if unquote(anchor) not in anchors(texts[target]):
        return f"{target.relative_to(repo.resolve())} has no heading or id '{unquote(anchor)}'"
    return None


def plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1], help="the repository")
    parser.add_argument("files", nargs="*", help="Markdown files to read, relative to the repository (default: all)")
    args = parser.parse_args(argv)
    repo: Path = args.repo
    if args.files:
        files = [repo / name for name in args.files]
        for name, path in zip(args.files, files, strict=True):
            if not path.is_file():
                print(f"check_links: no such Markdown file: {name}", file=sys.stderr)
                return 2
    else:
        files = markdown_files(repo)

    texts: dict[Path, str] = {}
    inside = outside = 0
    problems: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        texts[path.resolve()] = text
        for link in links(path, text):
            if SCHEME.match(link.target):
                outside += 1
                continue
            inside += 1
            why = problem(repo, link, texts)
            if why is not None:
                problems.append(f"{path.relative_to(repo)}:{link.line}: {link.target}: {why}")
    for line in problems:
        print(f"check_links: {line}", file=sys.stderr)
    if problems:
        print(f"check_links: {plural(len(problems), 'broken link')} of {inside} inside the repository", file=sys.stderr)
        return 1
    print(
        f"check_links: {plural(len(files), 'Markdown file')}, {plural(inside, 'link')} inside the repository, all "
        f"found; {outside} to other sites, not fetched"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
