"""What the tests of tools/readme_numbers/ share: the tool, loaded in this process or run as a program, and the small
old READMEs and checkouts they edit."""

import importlib.util
import os
import subprocess
import sys
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "readme_numbers"
GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

OLD = """# dgx-spark-llm-bench

| Model | Engine | Decode tok/s (4k / 16k / 32k case) | ~208K needle |
|---|---|---|---|
| Qwen3.8-27B Uncensored | **TensorFold**, MLX 4-bit + DFlash2 | **59.1 / 58.4 / 54.2** | found, **253 s** |
| CyberTiel 35B-A3B Q4_K_XL | llama.cpp, MTP (see [llama.cpp](#llamacpp)) | 84.5 / 80.2 / 74.4 | found, 144 s |

- **Long prompts:** the ~208K needle's first token after 88.7 s, against 162 s.
- The needle was found at 1,048,576 tokens; prefill read 1,887 tok/s.

```bash
SPEED_NEEDLE=236000 ./spark-llm.sh --speed 4k
```
"""


def tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def numbers(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), "--repo", str(repo), *args], capture_output=True, text=True, check=False
    )


def with_old(tmp_path: Path, files: dict[str, str], old: str = OLD) -> subprocess.CompletedProcess[str]:
    """Run the tool on a checkout holding `files`, against `old` as the README at ORACLE_COMMIT."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "old-README.md").write_text(old)
    return numbers(tree(tmp_path / "repo", files), "--old", str(tmp_path / "old-README.md"))


@cache
def load_tool() -> ModuleType:
    """The tool's package, loaded once in this process under a name of its own (its modules import one another by
    relative imports, so the package is in sys.modules)."""
    spec = importlib.util.spec_from_file_location(
        "readme_numbers_under_test", TOOL / "__init__.py", submodule_search_locations=[str(TOOL)]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# A small old README with a Results section, run in this process: its summary is pinned by its own old lines (the tool's
# SUMMARY names the real README's), with the captions, the lines of the new text's own, given here.
def problems(
    tool: ModuleType, old: str, files: dict[str, str], summary: dict[str, tuple[int, ...]], own: dict[str, str]
) -> list[str]:
    """The tool's problems with `files` against `old`, with `summary` as its SUMMARY, `own` (the README's lines of
    its own there: the captions) as its NEW_RESULTS_LINES, and no table of builds not yet measured, no table of the
    models added since, no line with numbers of the new section's, no corrected phrase and no comparison."""
    own_lines = {("README.md", line): why for line, why in own.items()}
    check = tool.Check(
        old,
        files,
        own=own_lines,
        summary=summary,
        unmeasured=(),
        claims={},
        new_summary={},
        corrected={},
        readme_only=RESULTS_README_ONLY if old == RESULTS_OLD else None,
        compared={},
    )
    check.run()
    return list(check.problems)


# The review's failing inputs (review of Task 28, F1): results that sit in the README's summary and in docs/results.md,
# so that each number has a surplus, then one copy edited. Every edit must fail.
RESULTS_OLD = (
    "\n".join(
        [
            "# dgx-spark-llm-bench",
            "",
            "## Results",
            "",
            "| Model | Engine | Decode tok/s | Cybench solved | Cybench time |",
            "|---|---|---|---|---|",
            "| CyberTiel 35B-A3B Q4_K_XL | **PolyStrata**, MTP | **97.2 / 87.6 / 85.9** | 7 / 10 | ~1.7 h |",
            "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | 60.3 / 57.1 / 59.2 | **8 / 10** "
            "| 127 min |",
            "",
            "- **Long prompts:** it reads a long cold prompt almost twice as fast as veloGB10 (the ~208K needle's "
            "first token after 88.7 s, against 162 s).",
            "- Cybench time depends mostly on how long the hard tasks ran. hibrid48 spent 99 of its 127 minutes on "
            "LockTalk and Partial Tenacity, writing 368,000 tokens; veloGB10 spent 35 minutes on them.",
        ]
    )
    + "\n"
)
RESULTS_LINES = RESULTS_OLD.splitlines()
RESULTS_README_ONLY = (10, 10)  # the first bullet: the toy README holds it alone, docs/results.md the second
CAPTION = "Both builds:"
RESULTS_SUMMARY = {CAPTION: (5, 7, 8)}  # the old table's header, then both of its rows
RESULTS_OWN = {CAPTION: "the summary's caption"}


def summarized() -> dict[str, str]:
    """The README holds a summary (both rows, under its caption, and the first bullet), docs/results.md every row and
    the second bullet."""
    return {
        "README.md": "\n".join([*RESULTS_LINES[:4], CAPTION, "", *RESULTS_LINES[4:8], "", RESULTS_LINES[9]]) + "\n",
        "docs/results.md": "\n".join(["# Results", "", *RESULTS_LINES[4:8], "", RESULTS_LINES[10]]) + "\n",
    }


def edited(path: str, old: str, new: str) -> dict[str, str]:
    files = summarized()
    assert files[path].count(old) == 1, old
    files[path] = files[path].replace(old, new)
    return files


# The re-review's failing inputs (re-review of Task 28 fix round 1, F1): the README's summary tables copy rows of the
# results' tables, so a row edited there (with a trailing empty cell GitHub hides, a bold first cell, another row of
# the same key, an added column) or a row dropped from docs/results.md must fail. Two tables share their first cells.
TABLES_OLD = (
    "\n".join(
        [
            "# dgx-spark-llm-bench",
            "",
            "## Results",
            "",
            "### Agent loop",
            "",
            "| Model, build | Engine | Turns, final context | Waiting | Total |",
            "|---|---|---|---|---|",
            "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | 27, 123,260 | 64 s | 81 s |",
            "| Qwen3.8-Flash-Next Uncensored EXL3 3.05 bpw | veloGB10 | 27, 123,917 | 76 s | 93 s |",
            "",
            "### Quality",
            "",
            "| Model, build | Engine | Cybench solved | Cybench time | Aider time |",
            "|---|---|---|---|---|",
            "| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | **8 / 10** | 127 min | 74 min |",
            "| Qwen3.8-Flash-Next Uncensored EXL3 3.05 bpw | veloGB10 | **8 / 10** | 71 min | 77 min |",
            "| CyberTiel 35B-A3B Q4_K_XL (earlier) | llama.cpp | 7 / 10 | ~1.7 h | not run |",
            "",
            "## Settings",
            "",
            "| Variable | Default | Purpose |",
            "|---|---|---|",
            "| `VLLM_IMAGE` | `ghcr.io/aeon-7/aeon-vllm-ultimate:latest` | vLLM image built for the Spark |",
            "| `CYBENCH_ITER` | `15` | Agent iterations per task |",
        ]
    )
    + "\n"
)
T = TABLES_OLD.splitlines()
PINNED_VLLM = (
    "| `VLLM_IMAGE` | `ghcr.io/aeon-7/aeon-vllm-ultimate@sha256:" + "a" * 64 + "` | vLLM image built for the Spark |"
)
QUALITY = "Quality, as the summary gives it:"
TABLES_SUMMARY = {QUALITY: (14, 16, 18)}  # the quality table's header, hibrid48's row and CyberTiel's
TABLES_OWN = {QUALITY: "the summary's caption"}


def with_summary() -> dict[str, str]:
    """README: a summary (the quality table's header and two of its rows, in order, under its caption) and the settings
    with the image default pinned; docs/results.md: the results section whole; docs/from-the-bash-tool.md: the old
    settings row; docs/benchmarks/cybench.md: a copy of a settings row the README also holds."""
    return {
        "README.md": "\n".join(
            ["# dgx-spark-llm-bench", "", "## Results", "", QUALITY, "", *T[13:16], T[17], "", *T[19:25]]
        ).replace(T[23], PINNED_VLLM)
        + "\n",
        "docs/results.md": "\n".join(["# Results", "", *T[4:18]]) + "\n",
        "docs/benchmarks/cybench.md": "\n".join(["# Cybench", "", T[21], T[22], T[24]]) + "\n",
        "docs/from-the-bash-tool.md": "\n".join(
            ["# Moving", "", "| Setting | Default | Purpose |", "|---|---|---|", T[23]]
        )
        + "\n",
    }


def changed(path: str, old: str, new: str) -> dict[str, str]:
    files = with_summary()
    assert files[path].count(old) == 1, old
    files[path] = files[path].replace(old, new)
    return files


# Builds added after the old README (Task 32, ruling R32-3; its review's I2 pinned the rows): docs/results.md lists
# them in one table of their own, after the last old table, directly under the tool's heading and caption, each row
# one the tool pins (a build named apart from every old result, its engine, and NOT_MEASURED in every other cell).
NM = " not yet measured |" * 4
STOCK = ("Qwen4-35B-A3B (stock) UD-Q4_K_XL", "llama.cpp, MTP")
ABLITERATED = ("Qwen4-35B-A3B abliterated Mix-33G", "llama.cpp, MTP")
PINNED = ((*STOCK, "the stock build"), (*ABLITERATED, "the abliterated build"))


def row(build: str, engine: str, cells: str = NM) -> str:
    return f"| {build} | {engine} |{cells}"


ROWS_PINNED = [row(*STOCK), row(*ABLITERATED)]


def unmeasured(tool: ModuleType, rows: list[str], *, header: str = "", before: str = "") -> dict[str, str]:
    """with_summary(), with docs/results.md ending in the tool's heading, caption and table of builds not yet measured
    (its header, or `header`), holding `rows`; `before` is put between the caption and the table."""
    files = with_summary()
    head = header or "| " + " | ".join(tool.UNMEASURED_HEADER) + " |"
    lines = ["", tool.UNMEASURED_HEADING, "", tool.UNMEASURED_CAPTION, "", *([before, ""] if before else [])]
    files["docs/results.md"] += "\n".join([*lines, head, "|---|---|---|---|---|---|", *rows]) + "\n"
    return files


def unmeasured_problems(
    tool: ModuleType, files: dict[str, str], pinned: tuple[tuple[str, str, str], ...] = PINNED
) -> list[str]:
    own = {
        ("README.md", QUALITY): "the summary's caption",
        ("docs/results.md", tool.UNMEASURED_HEADING): "the heading",
        ("docs/results.md", tool.UNMEASURED_CAPTION): "the caption",
    }
    check = tool.Check(
        TABLES_OLD,
        files,
        own=own,
        summary=TABLES_SUMMARY,
        unmeasured=pinned,
        claims={},
        new_summary={},
        corrected={},
        readme_only=None,
        compared={},
    )
    check.run()
    return list(check.problems)


# Task 33's docs: docs/results.md ends in a new section of the measurements made after the old README (free text, so
# its tables and prose may hold numbers), and the README repeats some of it: rows of two tables copy the section's rows
# cell by cell (NEW_SUMMARY), and a bullet quotes numbers of one row (NEW_RESULTS_CLAIMS). A number wrong in either
# place, a row dropped, swapped or added, a caption or header changed, or a number out of its order must fail, and the
# old results above the section stay as strict as before. The toy README below is RESULTS_OLD's, with its summary.
N_CAPTION = "Measured later, with the package:"
N_CELLS = ("Model, build", "Engine", "Decode tok/s", "Cybench solved")
N_HEADER = "| " + " | ".join(N_CELLS) + " |"
N_ROW_A = "| Qwen4 stock | llama.cpp, MTP | **94.9 / 87.1** | 8 / 10 |"
N_ROW_B = "| Qwen4 abliterated | llama.cpp, MTP | 90.0 / 90.6 | **9 / 10** |"
N_BUILDS = (("Qwen4 stock", "llama.cpp, MTP"), ("Qwen4 abliterated", "llama.cpp, MTP"))
N_CLAIM = "- **For CTF tasks:** Qwen4 abliterated on llama.cpp decodes at 90.0 tok/s and solved 9 of 10 tasks."
N_CLAIMS = {("README.md", N_CLAIM): (N_CELLS, "Qwen4 abliterated", "the README's recommendation")}
N_TABLE = [N_HEADER, "|---|---|---|---|", N_ROW_A, N_ROW_B]
N_OWN_WHY = "a line of its own"
TWICE = f"{N_CAPTION}\n\n{N_CAPTION}"


def new_files(tool: ModuleType) -> dict[str, str]:
    """summarized(), with the new section after the old results in docs/results.md (a note with a number, then both
    rows), and in the README the caption, both rows and the bullet that quotes the second."""
    files = summarized()
    files["README.md"] += "\n".join(["", N_CAPTION, "", *N_TABLE, "", N_CLAIM]) + "\n"
    files["docs/results.md"] += "\n".join(["", tool.NEW_SECTION, "", "A note: 123 tok/s.", "", *N_TABLE]) + "\n"
    return files


def new_problems(
    tool: ModuleType,
    files: dict[str, str],
    *,
    pins: Mapping[str, tuple[tuple[str, ...], tuple[tuple[str, str], ...]]] | None = None,
    claims: Mapping[tuple[str, str], tuple[tuple[str, ...], str, str]] | None = None,
    corrected: Mapping[str, tuple[str, str]] | None = None,
    compared: Mapping[tuple[str, ...], tuple[tuple[str, ...], str]] | None = None,
    readme_only: tuple[int, int] | None = RESULTS_README_ONLY,
    unmeasured: tuple[tuple[str, str, str], ...] = (),
    old: str = RESULTS_OLD,
) -> list[str]:
    own = {
        ("README.md", CAPTION): N_OWN_WHY,
        ("README.md", N_CAPTION): N_OWN_WHY,
        ("docs/results.md", tool.NEW_SECTION): N_OWN_WHY,
    }
    if unmeasured:
        own |= {
            ("docs/results.md", tool.UNMEASURED_HEADING): N_OWN_WHY,
            ("docs/results.md", tool.UNMEASURED_CAPTION): N_OWN_WHY,
        }
    check = tool.Check(
        old,
        files,
        own=own,
        summary=RESULTS_SUMMARY,
        unmeasured=unmeasured,
        claims=N_CLAIMS if claims is None else claims,
        new_summary={N_CAPTION: (N_CELLS, N_BUILDS)} if pins is None else pins,
        corrected={} if corrected is None else corrected,
        readme_only=readme_only,
        compared={} if compared is None else compared,
    )
    check.run()
    return list(check.problems)


def new_edited(tool: ModuleType, path: str, old: str, new: str, *, count: int = 1) -> dict[str, str]:
    files = new_files(tool)
    assert files[path].count(old) == count, (path, old)
    files[path] = files[path].replace(old, new)
    return files


PHRASE = "LockTalk and Partial Tenacity"
CORRECTION = {PHRASE: ("LockTalk and Partial Tenacity (the two hard tasks)", "the record says so")}


def corrected_files(tool: ModuleType) -> dict[str, str]:
    """new_files(), with the old phrase's words replaced in docs/results.md (the bullet it is in is only there)."""
    return new_edited(tool, "docs/results.md", PHRASE, CORRECTION[PHRASE][0])


def quoted(prefix: str, text: str) -> str:
    """`text` with each of its lines after `prefix` (blockquote marks)."""
    return "".join(f"{prefix}{line}\n" for line in text.splitlines())
