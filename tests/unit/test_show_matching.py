"""`Commands.run(..., show_matching=)`: a program whose output goes into its log and whose matching lines also reach
the terminal as they come, as aider-polyglot.sh runs its benchmark (`bench ... 2>&1 | tee -a "$d/benchmark.log" |
grep -a -E '^(  pass_rate|...)'`, line 252). The real adapter's behavior is tested on the Spark
(tests/integration/test_adapters/test_commands.py); here the fake, the dry run and the lock's wrapper."""

import re
from pathlib import Path

import pytest

from spark_llm.adapters import DryRunCommands
from spark_llm.adapters.commands import check_output_options
from spark_llm.app import LockedRunCommands
from spark_llm.environment import Environment
from spark_llm.ports import Quiet
from tests.fakes import FakeCommands, FakeConsole, MemoryFiles

LOG = Path("/home/ada/spark-llm/results/run/benchmark.log")
SHOWN = re.compile(rb"^(  pass_rate|fnames:)")


def test_the_fake_appends_to_the_log_and_shows_the_matching_lines() -> None:
    files, console = MemoryFiles(), FakeConsole()
    files.add_file(LOG, "an earlier session\n")
    commands = FakeCommands(files=files, console=console)
    commands.run_returns(["docker", "run"], 1, stdout="fnames: a\nnoise\n  pass_rate_1: 50.0", stderr="warn\n")

    status = commands.run(["docker", "run"], log=LOG, append=True, check=False, show_matching=SHOWN)

    assert status == 1
    assert files.read_text(LOG) == "an earlier session\nfnames: a\nnoise\n  pass_rate_1: 50.0warn\n"
    assert console.texts("out") == ["fnames: a\n  pass_rate_1: 50.0warn\n"]
    assert commands.runs[0].show_matching is SHOWN


@pytest.mark.parametrize(
    ("log", "quiet", "message"), [(None, Quiet.NONE, "a log"), (LOG, Quiet.NONE, None), (LOG, Quiet.ALL, "quiet")]
)
def test_show_matching_needs_a_log(log: Path | None, quiet: Quiet, message: str | None) -> None:
    if message is None:
        check_output_options(log, False, quiet, show_matching=SHOWN)
        return
    with pytest.raises(ValueError, match=message):
        check_output_options(log, False, quiet, show_matching=SHOWN)


def test_a_dry_run_prints_the_logged_line() -> None:
    console = FakeConsole()

    DryRunCommands(FakeCommands(), console).run(["docker", "run", "x"], log=LOG, append=True, show_matching=SHOWN)

    assert console.texts("info") == [f"+ docker run x >> {LOG}"]


def test_the_locks_wrapper_passes_it_on() -> None:
    inner = FakeCommands()

    LockedRunCommands(inner, Environment({"PATH": "/usr/bin"})).run(["x"], log=LOG, show_matching=SHOWN)

    assert inner.runs[0].show_matching is SHOWN


def test_a_run_whose_lines_are_shown_takes_no_input_text_in_the_dry_run_either() -> None:
    # One check for the real adapter, the dry run and the fake (check_output_options): a caller that passes input text
    # with show_matching fails every --dry-run check too, not only a real run (review of Task 23, F5)
    console = FakeConsole()
    message = "a run whose lines are shown as they come takes no input text"

    with pytest.raises(ValueError, match=message):
        check_output_options(LOG, False, Quiet.NONE, show_matching=SHOWN, input="x")
    for commands in (DryRunCommands(FakeCommands(), console), FakeCommands()):
        with pytest.raises(ValueError, match=message):
            commands.run(["cat"], log=LOG, input="x", show_matching=SHOWN)
    assert console.lines == []  # nothing printed for the refused dry run
    check_output_options(LOG, False, Quiet.NONE, input="x")  # input text with a log alone is fine
