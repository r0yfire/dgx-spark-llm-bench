"""The tool on the real README.md and docs/, against the README at ORACLE_COMMIT: they pass as they are, and each
probe of the reviews, a copy of them edited, gives the status it must."""

import subprocess
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from tests.unit.test_readme_numbers.helpers import (
    ROOT,
    quoted,
    with_old,
)


# Every probe of the four reviews of Task 28 (review-28-f4c66ec, rereview-28-fix1-f66faf1, rereview-28-fix2-5f9fb4b,
# rereview-28-fix3-ccead54), and a few of this round's, each on a copy of the real README.md and docs/, against the
# README at ORACLE_COMMIT: the status each must give. Left out, as agreed: the re-reviews' gap 2 (P3b, two numbers with
# the same neighbors swapped between sentences of one line outside the results), which does not reach a result.
def real_old_readme() -> str:
    commit = (ROOT / "tests" / "oracle" / "ORACLE_COMMIT").read_text().strip()
    found = subprocess.run(["git", "-C", str(ROOT), "cat-file", "blob", f"{commit}:README.md"], capture_output=True)
    if found.returncode != 0:
        pytest.skip(f"this checkout lacks ORACLE_COMMIT {commit[:12]} (a shallow clone): git fetch it")
    return found.stdout.decode()


def real_docs() -> dict[str, str]:
    files = {"README.md": (ROOT / "README.md").read_text()}
    files |= {path.relative_to(ROOT).as_posix(): path.read_text() for path in (ROOT / "docs").rglob("*.md")}
    return files


def line_of(text: str, start: str) -> str:
    [found] = [line for line in text.splitlines() if line.startswith(start)]
    return found


def test_the_real_docs_pass(tmp_path: Path) -> None:
    done = with_old(tmp_path, real_docs(), old=real_old_readme())

    assert done.returncode == 0, done.stderr


def test_the_tools_readme_only_pin_is_the_old_recommendation_subsection(tool: ModuleType) -> None:
    old = real_old_readme().splitlines()
    first, last = tool.README_ONLY

    assert old[first - 1] == "### Recommendation for CTF and coding agents"
    assert old[last - 1].startswith("- **Confidence:**")  # its last bullet
    assert not old[last].strip()  # then a blank line, and the next subsection
    assert old[last + 1] == "### Single prompts"
    # and the README holds each of its lines, while docs/results.md holds none of them
    page = {tool.normal(line) for line in real_docs()[RESULTS].splitlines()}
    readme = {tool.normal(line) for line in real_docs()[README].splitlines()}
    for line in old[first - 1 : last]:
        assert not line.strip() or tool.normal(line) in readme, line
        assert not line.strip() or line.startswith("```") or tool.normal(line) not in page, line


type Probe = Callable[[dict[str, str]], None]


def sub(path: str, old: str, new: str) -> Probe:
    """`old` (once in the file) made `new`."""

    def edit(files: dict[str, str]) -> None:
        assert files[path].count(old) == 1, (path, old)
        files[path] = files[path].replace(old, new)

    return edit


def swap(path: str, one: str, other: str) -> Probe:
    def edit(files: dict[str, str]) -> None:
        assert files[path].count(one) == files[path].count(other) == 1, (path, one, other)
        files[path] = files[path].replace(one, "\0").replace(other, one).replace("\0", other)

    return edit


def add(path: str, text: str) -> Probe:
    """`text` added at the end of the file (a new file when there is none)."""

    def edit(files: dict[str, str]) -> None:
        files[path] = files.get(path, "# New\n") + text

    return edit


def row_of(path: str, start: str, change: Callable[[str], str]) -> Probe:
    """The one line of the file that starts with `start`, changed."""

    def edit(files: dict[str, str]) -> None:
        line = line_of(files[path], start)
        assert files[path].count(line) == 1, line
        files[path] = files[path].replace(line, change(line))

    return edit


def copy_row(path: str, start: str, into: str, after: str) -> Probe:
    """The line of `path` that starts with `start` copied into `into`, on a line of its own after `after`."""

    def edit(files: dict[str, str]) -> None:
        sub(into, after, f"{after}\n{line_of(files[path], start)}")(files)

    return edit


README = "README.md"
RESULTS = "docs/results.md"
POLYSTRATA = "docs/engines/polystrata.md"
VLLM = "docs/engines/vllm.md"
FROM_BASH = "docs/from-the-bash-tool.md"
CYBENCH = "docs/benchmarks/cybench.md"
FASTEST = "Measured with the Bash tool: the build with the fastest decode for each model, and the recommended one:"
QUALITY_CAPTION = "Measured with the Bash tool: quality, on the Cybench and Aider Polyglot subsets:"
SP_HEADER = (
    "| Model | Engine | Decode tok/s (4k / 16k / 32k case) | Prefill tok/s (4k / 16k / 32k case) | ~208K needle |"
)
Q_HEADER = (
    "| Model, build | Engine | Cybench solved | Cybench time | Aider pass rate, first / second try | Well-formed edits "
    "| Aider time |"
)
QWEN27_TF = (
    "| Qwen3.8-27B Uncensored | **TensorFold**, MLX 4-bit + DFlash2 | **59.1 / 58.4 / 54.2** | 1,414 / 1,349 / 1,316 "
    "| found, **253 s** |"
)
QWEN27_VLLM = (
    "| Qwen3.8-27B Uncensored | vLLM, NVFP4, MTP 2 drafts (previous default) | 18.9 / 18.0 / 16.9 | 1,887 / 1,971 / "
    "1,808 | found, first token after 259 s |"
)
CYBERTIEL = (
    "| CyberTiel 35B-A3B Q4_K_XL | **PolyStrata**, MTP | **97.2 / 87.6 / 85.9** | **3,648 / 3,583 / 3,491** | found, "
    "**100 s** |"
)
CYBERTIEL_79 = CYBERTIEL.replace("97.2", "79.2")
HIBRID48_SP = (
    "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit), MTP up to 9 drafts | 60.3 / 57.1 / 59.2 | "
    "2,322 / 2,521 / 2,479 | found, 88.7 s |"
)
HIBRID48_AL = (
    "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | 27, 123,260 | 64 s | 2.41 / 2.97 s | 30 "
    "| 81 s |"
)
HIBRID48_Q = (
    "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | **8 / 10** | 127 min | **46.7% / 86.7%** "
    "(52 of 60) | 98.3% | 74 min |"
)
VLLM_OLD = "| `VLLM_IMAGE` | `ghcr.io/aeon-7/aeon-vllm-ultimate:latest` | vLLM image built for the Spark |"
FASTER = "PolyStrata is the faster engine for both"
P2B = sub(README, HIBRID48_Q, HIBRID48_AL)  # the README's quality row for hibrid48 replaced by its agent-loop row
SUMMARY_PROMOTED = sub(README, "### Summary", "## Summary")
DECODE_79 = sub(README, "**97.2 / 87.6 / 85.9**", "**79.2 / 87.6 / 85.9**")
SUMMARY_RENAMED = sub(README, "### Summary", "### At a glance")


def header_tightened(files: dict[str, str]) -> None:
    """The decode column's header, in each of the README's speed tables (the old summary's and the new one's)."""
    files[README] = files[README].replace("| Decode tok/s (4k / 16k / 32k case) |", "| Decode tok/s (4k/16k/32k) |")


HEADER_TIGHTENED = header_tightened
N4_HEADER = "| Model | Engine | Decode tok/s | Prefill tok/s | Needle |\n|---|---|---|---|---|\n"
SP_TABLE = f"{SP_HEADER}\n|---|---|---|---|---|\n"


SP_79 = SP_TABLE + CYBERTIEL_79  # the single-prompts header, then CyberTiel's PolyStrata row at 79.2 tok/s
ITER_16 = "| Variable | Default | Purpose |\n|---|---|---|\n| `CYBENCH_ITER` | `16` | Agent iterations per task |"


def renamed(name: str) -> str:
    """CyberTiel's PolyStrata row at 79.2 tok/s, its first cell written as `name`."""
    return CYBERTIEL_79.replace("CyberTiel 35B-A3B Q4_K_XL", name, 1)


# The table of builds not yet measured, as docs/results.md writes it (review of Task 32, I2's probes)
Q4_STOCK = "Qwen4-35B-A3B (stock) UD-Q4_K_XL"
HIBRID48 = "Qwen3.8-Flash-Next Uncensored hibrid48"
NOT_YET = " not yet measured |" * 4
UNMEASURED_HEAD = (
    "| Model, build | Engine | Single prompts | Agent loop | Cybench | Aider Polyglot |\n|---|---|---|---|---|---|\n"
)
# Task 33's docs: the new section's rows as the README copies them, the bullet that quotes one, and the sentence of an
# old line that is corrected on purpose (the Inkling run's output cut-off, which its record shows was no overflow)
NEW_Q_ROW = (
    "| Qwen4-35B-A3B abliterated Mix-33G | llama.cpp, MTP | **9 / 10** | 28 min | **15.0% / 68.3%** (41 of 60) "
    "| 100.0% | 162 min |"
)
NEW_S_ROW = (
    "| Qwen4-35B-A3B (stock) UD-Q4_K_XL | llama.cpp, MTP | **94.9 / 87.1 / 86.5** | 1,834 / 1,887 / 1,860 "
    "| found, 132 s |"
)
BULLET = "- **For CTF tasks, an alternative:**"
NEW_FASTEST = "Measured with this package, the models added since: the build with the fastest decode for each model:"
INKLING_FIXED = "hit the 32,768-token output limit while thinking on one exercise."


LAST_BULLET = (
    "- The Flash-Next builds are different quantizations of the same abliterated weights, so each row compares a "
    "build and its engine together."
)


def heading_moved_up_real(keep: str = "") -> Probe:
    """The review's A1 on the real docs, and its B2 and B1: the new section's heading moved above the last old bullets
    of the Quality section, those bullets copied into the README's results (old lines are allowed there), and the
    copy left in docs/results.md, now free text, changed (127 minutes to 172). `keep`: "moved", the old last bullet
    moved above the heading (B2), or "copied", a copy of it above the heading (B1); else none (A1)."""

    def edit(files: dict[str, str]) -> None:
        page = files[RESULTS]
        start, end = page.index("What these show:\n\n- Only LockTalk"), page.index("## Bumped engines and new models\n")
        bullets = page[start:end]
        heading = "## Bumped engines and new models\n"
        assert LAST_BULLET in bullets
        below = bullets.replace(LAST_BULLET + "\n", "") if keep == "moved" else bullets
        changed = below.replace("99 of its 127 minutes", "99 of its 172 minutes")
        assert changed != below
        above = f"{LAST_BULLET}\n\n" if keep else ""
        files[RESULTS] = page[:start] + above + heading + "\n" + changed + page[end + len(heading) :]
        assert files[README].count(NEW_FASTEST) == 1
        files[README] = files[README].replace(NEW_FASTEST, f"{bullets}{NEW_FASTEST}")

    return edit


PROBES: dict[str, tuple[int, list[Probe]]] = {
    # review-28-f4c66ec, F1
    "F1-prose-number": (1, [sub(RESULTS, "99 of its 127 minutes", "99 of its 172 minutes")]),
    "F1-prose-swap": (1, [sub(README, "after 88.7 s, against 162 s", "after 162 s, against 88.7 s")]),
    "F1-summary-decode": (1, [DECODE_79]),
    "F1-summary-cybench": (1, [sub(README, HIBRID48_Q, HIBRID48_Q.replace("**8 / 10**", "**9 / 10**"))]),
    # rereview-28-fix1-f66faf1, F1
    "P1a-trailing-empty-cell": (1, [sub(README, CYBERTIEL, CYBERTIEL_79 + "|")]),
    "P1b-bold-first-cell": (1, [sub(README, CYBERTIEL, CYBERTIEL_79.replace("| CyberTiel 35B-A3B Q4_K_XL |",
                                                                            "| **CyberTiel 35B-A3B Q4_K_XL** |"))]),
    "P1c-trailing-empty-cell": (1, [sub(README, HIBRID48_Q, HIBRID48_Q.replace("**8 / 10**", "**9 / 10**") + " |")]),
    "P2a-rows-swapped": (1, [swap(RESULTS, HIBRID48_AL, HIBRID48_Q)]),
    "P2b-another-tables-row": (1, [P2B]),
    "P4-row-dropped": (1, [sub(RESULTS, CYBERTIEL + "\n", "")]),
    "neighbors-swapped": (1, [sub("docs/benchmarks/speed.md", "in 25-30 turns", "in 30-25 turns")]),
    "numbers-swapped-across-sentences": (1, [sub(RESULTS, "99 of its 127 minutes", "99 of its 264 minutes"),
                                             sub(RESULTS, "220 of its 264 minutes", "220 of its 127 minutes")]),
    # rereview-28-fix2-5f9fb4b
    "B3-row-without-its-leading-pipe": (1, [sub(README, CYBERTIEL, CYBERTIEL_79[2:])]),
    "row-in-a-blockquote": (1, [sub(RESULTS, "## Agent loop\n", f"## Agent loop\n\n> {CYBERTIEL_79}\n")]),
    "html-table": (1, [sub(README, "### Summary\n", "### Summary\n\n<table><tr><td>CyberTiel 35B-A3B Q4_K_XL</td>"
                                                   "<td>79.2</td></tr></table>\n")]),
    "E1-readme-purpose": (1, [sub(README, "| vLLM image built for the Spark |", "| vLLM image of the Spark |")]),
    "E2-another-files-default": (1, [sub(FROM_BASH, VLLM_OLD, VLLM_OLD.replace(":latest", ":v9")),
                                     add(VLLM, f"\n{VLLM_OLD}\n")]),
    "E3-readme-default": (0, [row_of(README, "| `VLLM_IMAGE` |", lambda line: "| `VLLM_IMAGE` | "
                                     "`ghcr.io/aeon-7/aeon-vllm-ultimate:v9` | vLLM image built for the Spark |")]),
    "E4-trailing-empty-cell": (1, [row_of(README, "| `VLLM_IMAGE` |", lambda line: line + " |")]),
    "E5-bold-first-cell": (1, [sub(README, "| `VLLM_IMAGE` |", "| **`VLLM_IMAGE`** |")]),
    "E6-pinned-row-copied": (1, [copy_row(README, "| `VLLM_IMAGE` |", FROM_BASH, VLLM_OLD)]),
    "B1a-summary-promoted": (1, [SUMMARY_PROMOTED, P2B]),
    "B1b-summary-promoted-bold": (1, [SUMMARY_PROMOTED, sub(README, CYBERTIEL, CYBERTIEL_79.replace(
        "| CyberTiel 35B-A3B Q4_K_XL |", "| **CyberTiel 35B-A3B Q4_K_XL** |"))]),
    "B1c-summary-promoted-footnote": (1, [SUMMARY_PROMOTED, sub(README, CYBERTIEL, CYBERTIEL_79.replace(
        "| CyberTiel 35B-A3B Q4_K_XL |", "| CyberTiel 35B-A3B Q4_K_XL<sup>1</sup> |"))]),
    "B1d-summary-promoted-recommended": (1, [SUMMARY_PROMOTED, sub(README, CYBERTIEL, CYBERTIEL_79.replace(
        "| CyberTiel 35B-A3B Q4_K_XL |", "| CyberTiel 35B-A3B Q4_K_XL (recommended) |"))]),
    "B1e-results-heading-decorated": (1, [sub(README, "## Results\n", '## Results <a id="numbers"></a>\n'), P2B]),
    "K1-a-variable-table": (0, [add(VLLM, "\n| Variable | Meaning |\n|---|---|\n| `X_REPO` | a repo |\n")]),
    "K3-a-model-table": (0, [add(VLLM, "\n| Model | Revision |\n|---|---|\n| qwen27b | abc |\n")]),
    "W1-twice-as-slow": (1, [sub(README, "almost twice as fast as veloGB10", "almost twice as slow as veloGB10")]),
    "W2-solved-by-every-build": (1, [sub(RESULTS, "Only LockTalk was failed by", "Only LockTalk was solved by")]),
    "W3-the-faster-engine": (1, [sub(RESULTS, FASTER, FASTER.replace("PolyStrata", "llama.cpp"))]),
    "W4b-another-engine": (1, [
        sub(README, "hibrid48 on `vllm-myllmbox`**", "hibrid48 on `vllm-flash`**"),
        sub(README, "--start flashnext-abl --engine vllm-myllmbox", "--start flashnext-abl --engine vllm-flash"),
    ]),
    "W5-slowest-decode": (1, [sub(README, FASTEST, FASTEST.replace("fastest", "slowest"))]),
    "B7-swap-row": (1, [sub(README, QWEN27_TF, QWEN27_VLLM)]),
    "gap2-disk-space-swapped": (1, [sub(README, "About 80 GB", "About 262 GB"), sub(README, "about 262 GB",
                                                                                    "about 80 GB")]),
    "O1a-fenced-result-in-the-readme": (1, [sub(README, "### Summary\n", "### Summary\n\n```text\nCyberTiel 35B-A3B "
                                                "Q4_K_XL on PolyStrata: 79.2 tok/s decode\n```\n")]),
    "O1b-fenced-row-in-the-results": (1, [sub(RESULTS, "## Agent loop\n", "## Agent loop\n\n```\n| CyberTiel "
                                              "35B-A3B Q4_K_XL | PolyStrata | 79.2 |\n```\n")]),
    # rereview-28-fix3-ccead54
    "N11-heading-under-results": (1, [sub(README, "## Results\n\n", "## Results\n\n### Highlights\n\n")]),
    "N1-summary-renamed-slowest": (1, [SUMMARY_RENAMED, sub(README, FASTEST, FASTEST.replace("fastest", "slowest"))]),
    "N2-heading-above-the-caption": (1, [sub(README, FASTEST, "### Fastest builds\n\n" + FASTEST.replace(
        "fastest", "slowest"))]),
    "N10-summary-renamed-lead-changed": (1, [SUMMARY_RENAMED, sub(
        README, "Measured on one DGX Spark: the first two tables with the Bash tool, which ran", "Measured on four DGX "
        "Sparks: the first two tables with the package, which ran")]),
    "B7-drop-recommended": (1, [sub(README, HIBRID48_SP + "\n", "")]),
    "B7-swap-captions": (1, [swap(README, FASTEST, QUALITY_CAPTION)]),
    "N3d-summary-renamed-header-tightened": (1, [SUMMARY_RENAMED, HEADER_TIGHTENED, DECODE_79]),
    "N3c-heading-inserted-header-tightened": (1, [sub(README, FASTEST, "### Fastest builds\n\n" + FASTEST),
                                                  HEADER_TIGHTENED, DECODE_79]),
    "N4-a-table-of-its-own-elsewhere": (1, [add(POLYSTRATA, f"\n{N4_HEADER}{CYBERTIEL_79}\n")]),
    "N4c-the-row-alone-after-a-paragraph": (1, [add(POLYSTRATA, f"\nMeasured:\n{CYBERTIEL_79}\n")]),
    "S1-settings-header-renamed": (1, [sub(CYBENCH, "| Variable | Default | Purpose |", "| Setting | Default | "
                                           "Purpose |"), sub(CYBENCH, "| `CYBENCH_ITER` | `15` |",
                                                             "| `CYBENCH_ITER` | `16` |")]),
    "S3-readme-settings-header-renamed": (1, [sub(README, "| Variable | Default | Purpose |", "| Variable | Default "
                                                  "| What it sets |"), sub(README, "| vLLM image built for the "
                                                                           "Spark |", "| vLLM image of the Spark |")]),
    "E2-defaults-header-of-its-own": (1, [sub(FROM_BASH, VLLM_OLD, VLLM_OLD.replace(":latest", ":v9")),
                                          add(FROM_BASH, f"\n{VLLM_OLD}\n")]),
    "N5-new-results-in-the-old-format": (0, [add("docs/results-2027.md", f"\n{SP_HEADER}\n|---|---|---|---|---|\n"
                                                 "| NewModel 9B | **PolyStrata**, MTP | 120.0 / 110.0 / 100.0 | "
                                                 "3,000 / 2,900 / 2,800 | found, 90 s |\n")]),
    "P2b-elsewhere": (1, [add(VLLM, f"\n{Q_HEADER}\n|---|---|---|---|---|---|---|\n{HIBRID48_AL}\n")]),
    # this round's own: a results row copied elsewhere with a column added or dropped, a cell GitHub hides, no outer
    # pipe, or under another header
    "N4-a-column-added": (1, [add(POLYSTRATA, f"\n{N4_HEADER[:-1]}| Notes |\n|---|---|---|---|---|---|\n"
                                              f"{CYBERTIEL_79} rerun |\n")]),
    "N4-columns-dropped": (1, [add(POLYSTRATA, "\n| Model | Decode tok/s |\n|---|---|\n| CyberTiel 35B-A3B Q4_K_XL "
                                               "| **79.2 / 87.6 / 85.9** |\n")]),
    "N4-a-hidden-cell": (1, [add(POLYSTRATA, f"\n{N4_HEADER}{CYBERTIEL_79} x |\n")]),
    "N4-no-outer-pipes": (1, [add(POLYSTRATA, f"\n{N4_HEADER}{CYBERTIEL_79[2:-2]}\n")]),
    "N4-a-header-of-results": (1, [add(POLYSTRATA, f"\n{CYBERTIEL_79}\n|---|---|---|---|---|\n")]),
    "N4-labels-swapped": (1, [add(POLYSTRATA, "\n| Model | Engine | Prefill tok/s (4k / 16k / 32k case) | Decode "
                                              "tok/s (4k / 16k / 32k case) | ~208K needle |\n|---|---|---|---|---|\n"
                                              f"{CYBERTIEL}\n")]),
    "S4-settings-hidden-cell": (1, [sub(CYBENCH, "| `CYBENCH_ITER` | `15` | Agent iterations per task |",
                                        "| `CYBENCH_ITER` | `16` | Agent iterations per task | x |")]),
    "N5-a-copy-of-a-results-row-as-it-was": (0, [add(POLYSTRATA, f"\n{SP_HEADER}\n|---|---|---|---|---|\n"
                                                                 f"{CYBERTIEL}\n")]),
    # the re-review's order probes (rereview-28-fix3-ccead54, out of scope there)
    "N6-sections-swapped": (1, [swap(RESULTS, "## Single prompts\n", "## Agent loop\n"),
                                swap(RESULTS, "- [Single prompts](#single-prompts)", "- [Agent loop](#agent-loop)")]),
    "N7-method-paragraphs-swapped": (1, [lambda files: files.__setitem__(RESULTS, swapped_lines(files[RESULTS],
                                                                                               "Measured on one DGX "
                                                                                               "Spark (November",
                                                                                               "`--speed agentic`"))]),
    "N8-a-bullet-moved": (1, [lambda files: files.__setitem__(RESULTS, moved_line(files[RESULTS], "- Only LockTalk",
                                                                                  "- Every engine reused the "
                                                                                  "conversation: after the first turn, "
                                                                                  "each new turn's first token came "
                                                                                  "within 4.4 s"))]),
    "N9-commands-swapped": (1, [lambda files: files.__setitem__(README, swapped_lines(
        files[README], "./spark-llm.sh --install flashnext-abl", "./spark-llm.sh --start flashnext-abl"))]),
    # rereview-28-fix4-b155797, NB4-1: under the old results header elsewhere, a first cell written otherwise that
    # GitHub shows as the old build's name (an escape, an entity, an invisible character)
    "NB4-1-escaped-underscores": (1, [add(POLYSTRATA, f"\n{SP_TABLE}{renamed('CyberTiel 35B-A3B Q4\\_K\\_XL')}\n")]),
    "NB4-1-nonbreaking-space-entity": (1, [add(POLYSTRATA, f"\n{SP_TABLE}{renamed('CyberTiel&nbsp;35B-A3B Q4_K_XL')}"
                                                           "\n")]),
    "NB4-1-numeric-entity": (1, [add(POLYSTRATA, f"\n{SP_TABLE}{renamed('CyberTiel&#32;35B-A3B Q4_K_XL')}\n")]),
    "NB4-1-escaped-hyphen": (1, [add(POLYSTRATA, f"\n{SP_TABLE}{renamed('CyberTiel 35B\\-A3B Q4_K_XL')}\n")]),
    "NB4-1-zero-width-space": (1, [add(POLYSTRATA, f"\n{SP_TABLE}{renamed('CyberTiel&#8203; 35B-A3B Q4_K_XL')}\n")]),
    "NB4-1-escaped-under-a-header-of-its-own": (1, [add(POLYSTRATA, f"\n{N4_HEADER}"
                                                                    f"{renamed('CyberTiel 35B-A3B Q4\\_K\\_XL')}\n")]),
    # rereview-28-fix4-b155797, O1: a table inside a blockquote, an alert, or a nested quote, which GitHub shows
    "O1-a-quoted-table": (1, [add(POLYSTRATA, "\n" + quoted("> ", SP_79))]),
    "O1-in-a-note-alert": (1, [add(POLYSTRATA, "\n> [!NOTE]\n" + quoted("> ", SP_79))]),
    "O1-under-a-quoted-line": (1, [add(POLYSTRATA, "\n> Measured on the Spark:\n" + quoted("> ", SP_79))]),
    "O1-nested-quote": (1, [add(POLYSTRATA, "\n" + quoted("> > ", SP_79))]),
    "O1-a-quoted-settings-row": (1, [add(CYBENCH, "\n" + quoted("> ", ITER_16))]),
    "O1-a-quoted-copy-as-it-was": (0, [add(POLYSTRATA, "\n> [!NOTE]\n" + quoted("> ", SP_TABLE + CYBERTIEL))]),
    # Task 33's docs: a number wrong in one copy of a new row (the README's or the page's), in the bullet that quotes
    # a row, or a row, caption, heading or pin of the new text dropped or changed; the old results above the new
    # section as strict as before; the new section itself free text
    "T33-readme-quality-row": (1, [sub(README, NEW_Q_ROW, NEW_Q_ROW.replace("68.3%**", "69.3%**"))]),
    "T33-page-quality-row": (1, [sub(RESULTS, NEW_Q_ROW, NEW_Q_ROW.replace("68.3%**", "69.3%**"))]),
    "T33-readme-speed-row": (1, [sub(README, NEW_S_ROW, NEW_S_ROW.replace("94.9", "49.9"))]),
    "T33-page-speed-row": (1, [sub(RESULTS, NEW_S_ROW, NEW_S_ROW.replace("94.9", "49.9"))]),
    "T33-readme-row-bold-dropped": (1, [sub(README, NEW_Q_ROW, NEW_Q_ROW.replace("**9 / 10**", "9 / 10"))]),
    "T33-bullet-time": (1, [sub(README, "in 28 minutes, the least time", "in 26 minutes, the least time")]),
    "T33-bullet-aider": (1, [sub(README, "68.3% after two tries", "86.3% after two tries")]),
    "T33-bullet-dropped": (1, [row_of(README, BULLET, lambda line: "")]),
    "T33-readme-row-dropped": (1, [sub(README, NEW_Q_ROW + "\n", "")]),
    "T33-readme-caption-changed": (1, [sub(README, NEW_FASTEST, NEW_FASTEST.replace("fastest", "slowest"))]),
    "T33-readme-lead-changed": (1, [sub(README, "the last two, of the models added since, with this package",
                                        "the last two, of the models added since, with the Bash tool")]),
    "T33-new-row-in-the-old-summary-table": (1, [sub(README, HIBRID48_Q, f"{HIBRID48_Q}\n{NEW_Q_ROW}")]),
    "T33-heading-removed": (1, [sub(RESULTS, "## Bumped engines and new models\n", "")]),
    "T33-old-section-gets-a-line": (1, [sub(RESULTS, "\n## Agent loop\n", "\n## Agent loop\n\nA new sentence.\n")]),
    "T33-old-row-fixed-in-the-new-section": (1, [sub(RESULTS, CYBERTIEL, CYBERTIEL_79),
                                                 add(RESULTS, f"\n{CYBERTIEL}\n")]),
    "T33-old-number-changed": (1, [sub(RESULTS, "(41.7-46.7%)", "(41.7-47.6%)")]),
    "T33-inkling-sentence-as-it-was": (1, [sub(RESULTS, INKLING_FIXED, "ran out of context on one exercise.")]),
    "T33-inkling-sentence-other-words": (1, [sub(RESULTS, "hit the 32,768-token output limit while thinking on one",
                                                 "hit the 16,384-token output limit while thinking on one")]),
    "T33-inkling-sentence-extra-words": (1, [sub(RESULTS, INKLING_FIXED,
                                                 INKLING_FIXED[:-1] + " (a reply Aider counts as an overflow).")]),
    "T33-one-of-three-what-these-show-lines-removed": (1, [sub(RESULTS, "What these show:\n\n- Every engine reused the "
                                                              "conversation: after the first turn, each new turn's "
                                                              "first token came within 4.4 s",
                                                              "- Every engine reused the conversation: after the "
                                                              "first turn, each new turn's first token came within "
                                                              "4.4 s")]),
    "T33-heading-moved-up-old-bullets-freed": (1, [heading_moved_up_real()]),
    "T33-heading-moved-up-last-bullet-moved-above": (1, [heading_moved_up_real("moved")]),
    "T33-heading-moved-up-last-bullet-copied-above": (1, [heading_moved_up_real("copied")]),
    "T33-text-between-the-old-results-and-the-heading": (1, [sub(RESULTS, "\n## Bumped engines and new models\n",
                                                                 "\nA late note.\n\n## Bumped engines and new models\n"
                                                                 )]),
    "T33-new-section-free-text": (0, [add(RESULTS, "\nA later note: the build decoded at 123.4 tok/s.\n")]),
    "T33-new-section-free-table": (0, [add(RESULTS, f"\n{SP_TABLE}{CYBERTIEL_79}\n")]),
    # review of Task 32, I2: a number dressed as a build not yet measured (probes 3, 4, 5c and 6). Every build is
    # measured now, so the tool pins no row, and a table of builds not yet measured, with any row, is refused in an old
    # section; the new section's text is its own
    "I2-3-a-number-in-a-name": (1, [sub(RESULTS, "\n## Agent loop\n", f"\n{UNMEASURED_HEAD}| UD-Q4_K_XL, decode 97.2 / "
                                        f"87.6 / 85.9 tok/s | llama.cpp, MTP |{NOT_YET}\n\n## Agent loop\n")]),
    "I2-4-an-old-name-re-run": (1, [sub(RESULTS, "\n## Agent loop\n", f"\n{UNMEASURED_HEAD}| {HIBRID48} re-run (decode "
                                        f"79.9 tok/s, Cybench 10/10) | vLLM |{NOT_YET}\n\n## Agent loop\n")]),
    "I2-5c-an-old-name-and-more": (1, [sub(RESULTS, "\n## Agent loop\n", f"\n{UNMEASURED_HEAD}| {HIBRID48}, re-run | "
                                           f"vLLM |{NOT_YET}\n\n## Agent loop\n")]),
    "I2-6-a-second-table-in-an-old-section": (1, [sub(RESULTS, "\n## Agent loop\n", f"\n{UNMEASURED_HEAD}| Qwen3.8-27B "
                                                       f"Uncensored, MTP 8 drafts (decode 22.0 tok/s) | vLLM |{NOT_YET}"
                                                       "\n\n## Agent loop\n")]),
    # the new section's comparisons with the published rows: the published side of a cell is the old row's number,
    # in its order, the table is there under its header, and the new side is the section's own
    "comparison-published-value": (1, [sub(RESULTS, "82.5 vs 84.5 (-2%)", "82.5 vs 85.5 (-2%)")]),
    "comparison-published-value-in-bold": (1, [sub(RESULTS, "**904 vs 817 (+11%)**", "**904 vs 871 (+11%)**")]),
    "comparison-published-needle": (1, [sub(RESULTS, "141 vs 144 (-2%)", "141 vs 141 (-2%)")]),
    "comparison-published-values-swapped": (1, [sub(RESULTS, "82.5 vs 84.5 (-2%) | 81.9 vs 80.2 (+2%)",
                                                    "82.5 vs 80.2 (-2%) | 81.9 vs 84.5 (+2%)")]),
    "comparison-published-side-dropped": (1, [sub(RESULTS, "82.5 vs 84.5 (-2%)", "82.5 (-2%)")]),
    "comparison-agent-loop-published-value": (1, [sub(RESULTS, "84 s vs 82 s (+2%)", "84 s vs 86 s (+2%)")]),
    "comparison-agent-loop-published-context": (1, [sub(RESULTS, "27, 123,978 vs 27, 124,854", "27, 123,978 vs 27, "
                                                        "124,584")]),
    "comparison-header-renamed": (1, [sub(RESULTS, "| Model, build | Engine (the published row) | Decode, 4k case |",
                                          "| Model, build | Engine (published) | Decode, 4k case |")]),
    "comparison-row-names-another-engine": (1, [sub(RESULTS, "| CyberTiel 35B-A3B Q4_K_XL | llama.cpp, MTP | 82.5 vs",
                                                    "| CyberTiel 35B-A3B Q4_K_XL | llama.cpp | 82.5 vs")]),
    "comparison-new-value": (0, [sub(RESULTS, "82.5 vs 84.5 (-2%)", "83.5 vs 84.5 (-2%)")]),
    # the re-review's two: a whole cell dropped from a row, and a published side left empty
    "comparison-cell-dropped": (1, [sub(RESULTS, "| 82.5 vs 84.5 (-2%) | 81.9 vs 80.2 (+2%) |",
                                        "| 82.5 vs 84.5 (-2%) |")]),
    "comparison-published-side-empty": (1, [sub(RESULTS, "82.5 vs 84.5 (-2%)", "82.5 vs (-2%)")]),
}  # fmt: skip


def swapped_lines(text: str, one: str, other: str) -> str:
    """`text` with its lines that start with `one` and `other` swapped."""
    first, second = line_of(text, one), line_of(text, other)
    return text.replace(first, "\0").replace(second, first).replace("\0", second)


def moved_line(text: str, start: str, before: str) -> str:
    """`text` with its line that starts with `start` moved to just before the one that starts with `before`."""
    line, there = line_of(text, start), line_of(text, before)
    return text.replace(line + "\n", "").replace(there, f"{line}\n{there}")


@pytest.mark.parametrize("probe", list(PROBES))
def test_each_probe_of_the_reviews_gives_its_status_on_the_real_docs(tmp_path: Path, probe: str) -> None:
    status, edits = PROBES[probe]
    files = real_docs()
    for edit in edits:
        edit(files)

    done = with_old(tmp_path, files, old=real_old_readme())

    assert done.returncode == status, done.stderr or done.stdout
