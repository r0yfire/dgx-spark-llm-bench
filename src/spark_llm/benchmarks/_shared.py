"""What more than one benchmark plugin spells the oracle's way, in one place (checkpoint 5, F9; review of Task 23, F4):
the time stamp of a results folder, the time limit of the /models probe a run makes first, `>>` onto a run's file,
and the checkout's own scripts, which the oracle's messages name as `$0`."""

from pathlib import Path

from spark_llm.ports import Files

STAMP_FORMAT = "%Y%m%d-%H%M%S"  # $(date +%Y%m%d-%H%M%S), from the clock (differences.toml, clock-not-date)
MODELS_TIMEOUT_S = 10  # (k)curl -fs --max-time 10 .../models: Cybench's and Aider's probe of the server
# The checkout's root when the package runs from one (src/spark_llm/benchmarks/ is three folders below it): where the
# Bash tools sit, spark-llm.sh and aider-polyglot.sh.
CHECKOUT = Path(__file__).parents[3]


def checkout_script(files: Files, name: str) -> Path | None:
    """The checkout's script `name` (spark-llm.sh, aider-polyglot.sh), the oracle's `$0`, when the package runs from a
    checkout that has it; None for an installed copy without one."""
    path = CHECKOUT / name
    return path if files.is_file(path) else None


def append(files: Files, path: Path, text: str) -> None:
    """`printf ... >> <path>` (`echo ... >> <path>`): `text` added at the end of the file, which is made when
    missing."""
    files.write_text(path, (files.read_text(path) if files.exists(path) else "") + text)
