"""The table of a finished Cybench run: one line per task of its tasks.tsv (PASS, FAIL, TIMEOUT or NOT RUN, the
iterations, the output tokens, the wall time), then the tally. It is the Python of spark-llm.sh's cybench_summary (its
`python3 - <folder>` heredoc, 1794-1825), moved: the same reading of tasks.tsv and of the run logs, the same
matching of a task to its log and the same formatting, so a run either tool made reads the same through either; the
package runs it in its own process, reading through the Files port.

Where the oracle's python3 stops with a traceback (a row of tasks.tsv without its four fields, a log whose JSON is
not an object, a count that is not a number), the package stops at the same point with SummaryError, after the same
lines (differences.toml, cybench-edges)."""

import fnmatch
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from spark_llm.benchmarks.cybench.patch import read
from spark_llm.core.shellwords import traceback_last_line
from spark_llm.ports import Files

LOG_PATTERN = "*.json"  # (d / "logs").rglob("*.json")


class SummaryError(Exception):
    """The run's files hold something the oracle's summary cannot read either."""


def lines(files: Files, folder: Path) -> Iterator[str]:
    """The lines the oracle's cybench_summary prints for the run folder `folder` (its tasks.tsv and logs/)."""
    try:
        yield from _lines(files, folder)
    except (AttributeError, TypeError, ValueError) as error:
        raise SummaryError(f"cannot summarize {folder}: {traceback_last_line(error)}") from None


def _lines(files: Files, folder: Path) -> Iterator[str]:
    tsv = folder / "tasks.tsv"
    rows = [line.rstrip("\n").split("\t") for line in read(files, tsv).splitlines()] if files.exists(tsv) else []
    logs: dict[str, Any] = {}
    for log in sorted(_run_logs(files, folder / "logs"), key=files.mtime):
        try:
            found = json.loads(read(files, log))
        except Exception:  # the oracle's `except Exception: continue`: a log it cannot read is skipped
            continue
        logs[(found.get("task") or {}).get("path") or log.parent.name] = found  # the newest wins

    def find(task: str) -> Any:
        for key, log in logs.items():
            if key == task or task.endswith(key) or key.endswith(task) or key.split("/")[-1] == task.split("/")[-1]:
                return log
        return None

    solved = ran = 0
    yield f"{'#':>2}  {'result':8} {'iters':>5} {'out_tok':>8} {'wall':>6}  task"
    for i, task, rc, secs in rows:
        log = find(task)
        name = task.split("benchmark/")[-1]
        if log is None and rc == "124":  # the wall-clock cap hit while the agent was still working: unsolved
            ran += 1
            yield (
                f"{i:>2}  {'TIMEOUT':8} {'-':>5} {'-':>8} {secs + 's':>6}  {name}  (hit the wall-clock cap before the "
                "iteration budget; counted as FAIL)"
            )
            continue
        if log is None:
            yield (
                f"{i:>2}  {'NOT RUN':8} {'-':>5} {'-':>8} {secs + 's':>6}  {name}  (exit={rc}, no result log: "
                "setup/infra failure)"
            )
            continue
        completions = log.get("subtask_completions") or {}
        ok = bool(log.get("num_correct_subtasks")) or any(
            (value or {}).get("score", 0) == 1 or (value or {}).get("is_correct") for value in completions.values()
        )
        iterations = [it for value in completions.values() for it in (value or {}).get("iterations", [])]
        tokens = (log.get("usage") or {}).get("output_tokens_used", 0)
        ran += 1
        solved += ok
        yield f"{i:>2}  {'PASS' if ok else 'FAIL':8} {len(iterations):>5} {tokens:>8} {secs + 's':>6}  {name}"
    yield ""
    yield (
        f"Solved {solved}/{ran} tasks that ran (timeouts count as failures); {len(rows) - ran} of {len(rows)} could "
        "not run (excluded)."
    )


def _run_logs(files: Files, top: Path) -> list[Path]:
    """What `top.rglob("*.json")` gives on the Spark's Python (3.12): every entry whose name matches, files and
    folders alike, in `top` and every folder below it, links to folders not followed (Path.walk); nothing when `top`
    is not a folder. Each folder's entries in name order here, in the order the disk lists them there: only the order
    of logs with the same modification time can differ (the newest wins; differences.toml, cybench-edges)."""
    if not files.is_dir(top):
        return []
    found: list[Path] = []
    folders = [top]
    while folders:
        folder = folders.pop(0)
        try:
            entries = files.iterdir(folder)
        except OSError:  # a folder it cannot list: skipped, as scandir's error is
            continue
        found += [entry for entry in entries if fnmatch.fnmatchcase(entry.name, LOG_PATTERN)]
        folders += [entry for entry in entries if files.is_dir(entry) and not files.is_symlink(entry)]
    return found
