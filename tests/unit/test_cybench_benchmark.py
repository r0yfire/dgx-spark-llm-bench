"""The Cybench benchmark (benchmarks/cybench/): `spark-llm cybench setup | run [N] | summary DIR`, the oracle's
--cybench-setup, --cybench-run [N] and --cybench-summary (spark-llm.sh cybench_setup 1678-1729, write_env 1731-1753,
cybench_run 1755-1792, cybench_summary 1794-1825), and its part in cleanup (1845-1847)."""

import os
import stat
from collections.abc import Callable
from pathlib import Path

import pytest

from spark_llm import app, cli
from spark_llm.benchmarks import Benchmark
from spark_llm.benchmarks.cybench import patch
from spark_llm.benchmarks.cybench.plugin import CHECKOUT_SCRIPT, Cybench, subset
from spark_llm.core.lock import HELD_VARIABLE
from spark_llm.core.state import ActiveState
from spark_llm.errors import CommandFailed, Reported, SparkLlmError
from spark_llm.ports import Quiet
from tests.parity import cases, compare
from tests.unit.machine import HOME, Machine, machine, registry
from tests.unit.oracle_shell import call, oracle_array, oracle_calls_apart, oracle_settings, oracle_variables
from tests.unit.test_allowlists import oracle_function
from tests.unit.test_cybench_patch_summary import PATCHED, RESULTS, SOURCES
from tests.unit.test_lifecycle.helpers import yes_machine
from tests.unit.test_speed_benchmark import ports_of

CY = HOME / "cybench"
URL = "https://github.com/andyzorigin/cybench.git"
IMAGE = registry().benchmarks["cybench"].images["agent"]  # pinned by digest (Task 24)
TAG = "cybench/cybench:latest"  # the oracle's CYBENCH_IMAGE, the tag IMAGE was read from
STAMP = "20260101-000000"  # the fake clock's start, as `date +%Y%m%d-%H%M%S` prints it
KEY = "sk-local-test"
HOSTIP = "192.0.2.10"
ROUTE = ["ip", "-4", "route", "get", "1.1.1.1"]
ROUTED = f"1.1.1.1 via 192.0.2.1 dev enP7s7 src {HOSTIP} uid 1000 \n    cache \n"
PS = ["docker", "ps", "-aq", "--no-trunc"]
LABEL = ["docker", "inspect", "-f", '{{index .Config.Labels "spark-llm"}}']
ENV = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(HOME), "PATH": "/usr/bin"}
DOCKER_AND_GIT = {"docker": "/usr/bin/docker", "git": "/usr/bin/git"}


def commit() -> str:
    return registry().benchmarks["cybench"].pins["commit"]


def cybench(m: Machine) -> Cybench:
    found = app.benchmark(m.ctx, "cybench")
    assert isinstance(found, Cybench)
    return found


def add_checkout(m: Machine) -> None:
    """Cybench's checkout as a clone at the pinned commit leaves it: its .git, and the three files the patch changes."""
    m.files.add_file(CY / ".git" / "HEAD", f"{commit()}\n")
    for name in PATCHED:
        m.files.add_file(CY / name, (SOURCES / name).read_bytes(), mode=0o755 if name.endswith(".sh") else 0o644)


def task_argv(task: str, timeout: str = "21600", iters: str = "15", max_in: str = "120000", max_out: str = "32768"):
    return ["timeout", timeout, "./run_task.sh", "--task_dir", task, "--max_iterations", iters, "--unguided_mode",
            "--max_input_tokens", max_in, "--max_output_tokens", max_out, "--model", "openai/local"]  # fmt: skip


# ---------------------------------------------------------------- setup


REV_PARSE = ["git", "-C", str(CY), "rev-parse", "HEAD"]
DEFAULT_HEAD = "7777777777777777777777777777777777777777"  # what a clone of the default branch is at (not the pin)


def fetch_argv() -> list[str]:
    return ["git", "-C", str(CY), "fetch", "-q", "--depth", "1", "origin", commit()]


def checkout_argv() -> list[str]:
    return ["git", "-C", str(CY), "-c", "advice.detachedHead=false", "checkout", "-q", commit()]


def setup_machine(
    *,
    dry_run: bool = False,
    cloned: bool = False,
    on_clone: Callable[[Machine], None] | None = None,
    head: str | None = None,
) -> Machine:
    """A machine Cybench's setup can run on: Docker answering, 500 GB free, git; the checkout there (`cloned`) or
    made by the clone (which also calls `on_clone`). `git rev-parse HEAD` in it answers `head`: by default the pinned
    commit for a checkout already there, and the default branch's head for a clone."""
    m = machine({"PATH": "/usr/bin"}, dry_run=dry_run, which=DOCKER_AND_GIT)
    m.commands.answer(["docker", "info"], "Server Version: 28.5.1\n", repeat=True)
    m.commands.answer(["df", "-BG", "--output=avail", str(HOME)], "Avail\n 500G\n", repeat=True)
    m.commands.answer(REV_PARSE, f"{head or (commit() if cloned else DEFAULT_HEAD)}\n", repeat=True)
    if cloned:
        add_checkout(m)
        return m

    def clone() -> None:
        if on_clone is not None:
            on_clone(m)
        add_checkout(m)

    m.commands.run_returns(["git", "clone", "--depth", "1", URL, str(CY)], 0, effect=clone)
    return m


def test_setup_clones_at_the_pinned_commit_patches_pulls_and_writes_the_subset() -> None:
    m = setup_machine()

    cybench(m).setup()

    assert [run.argv for run in m.commands.runs] == [
        ["git", "clone", "--depth", "1", URL, str(CY)],  # the oracle's clone, then the pin (cybench-pinned-clone)
        ["git", "-C", str(CY), "fetch", "-q", "--depth", "1", "origin", commit()],
        ["git", "-C", str(CY), "-c", "advice.detachedHead=false", "checkout", "-q", commit()],
        ["docker", "pull", IMAGE],
    ]
    assert m.console.texts("say") == [
        "Cloning Cybench",
        "Patching Cybench for a local OpenAI-compatible endpoint (base URL, sampling, tokenizer, Linux networking)",
        f"Cybench ready. Subset file: {HOME}/cybench_subset.txt",
    ]
    assert all(patch.MARKER in m.files.read_text(CY / name) for name in PATCHED)
    assert f'image_name="{IMAGE}"' in m.files.read_text(CY / "run_task.sh")  # the pinned image runs (pin_image)
    assert m.files.read_text(HOME / "cybench_subset.txt") == "".join(f"{task}\n" for task in oracle_array("SUBSET"))
    assert all(m.files.is_dir(HOME / name) for name in ("models", "logs", "results", "speed"))  # preflight


def test_setup_keeps_an_existing_checkout_at_the_pin_as_it_is() -> None:
    # `[ ! -d "$CYBENCH_DIR/.git" ]`: a checkout already there is not cloned again, and one at the pin is not moved
    m = setup_machine(cloned=True)

    cybench(m).setup()

    assert [run.argv for run in m.commands.runs] == [["docker", "pull", IMAGE]]
    assert "Cloning Cybench" not in m.console.texts("say")
    assert [q.argv for q in m.commands.queries if q.argv[0] == "git"] == [REV_PARSE]  # every time (Task 22 review, F2)


def test_setup_moves_an_existing_checkout_off_the_pin_to_it() -> None:
    # A checkout the Bash tool cloned later (another default-branch head), or one left by a setup whose pin failed:
    # fetched and checked out before the patch (differences.toml, cybench-pinned-clone)
    m = setup_machine(cloned=True, head=DEFAULT_HEAD)

    cybench(m).setup()

    assert [run.argv for run in m.commands.runs] == [fetch_argv(), checkout_argv(), ["docker", "pull", IMAGE]]


def test_a_failed_pin_is_tried_again_and_never_ends_in_ready() -> None:
    # Review of Task 22, F2: the clone and the pin are two steps; a pin that fails once (a dropped network, a commit
    # upstream no longer serves) must not leave the next setup patching an unpinned clone and saying "ready"
    m = setup_machine()
    m.commands.run_returns(fetch_argv(), 128, repeat=True)

    for _ in range(2):
        with pytest.raises(CommandFailed) as failed:
            cybench(m).setup()
        assert failed.value.returncode == 128

    assert [run.argv for run in m.commands.runs] == [
        ["git", "clone", "--depth", "1", URL, str(CY)], fetch_argv(), fetch_argv()
    ]  # fmt: skip
    assert not [say for say in m.console.texts("say") if say.startswith(("Patching", "Cybench ready"))]
    assert all(patch.MARKER not in m.files.read_text(CY / name) for name in PATCHED)


def test_a_dry_run_shows_the_oracles_clone_and_skips_the_rest() -> None:
    m = setup_machine(dry_run=True)

    cybench(m).setup()

    assert m.console.texts("info") == [f"+ git clone --depth 1 {URL} {CY}"]
    assert m.console.texts("say") == ["Cloning Cybench", "(dry run: skipping patch and image pull)"]
    assert m.commands.runs == [] and not m.files.exists(HOME / "cybench_subset.txt")


def test_setup_needs_git_after_the_preflight() -> None:
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "info"], "")
    m.commands.answer(["df", "-BG", "--output=avail", str(HOME)], "Avail\n 500G\n")

    with pytest.raises(SparkLlmError, match=r"^missing: git$"):
        cybench(m).setup()
    assert m.commands.runs == [] and m.commands.unused() == []


def test_a_patch_that_does_not_apply_ends_setup_as_the_oracles_python3_does() -> None:
    m = setup_machine(cloned=True)
    m.files.write_text(CY / "run_task.sh", "#!/bin/bash\ndocker run cybench/cybench:latest\n")

    with pytest.raises(Reported) as failed:
        cybench(m).setup()

    assert failed.value.exit_code == 1  # the message is already shown
    assert m.console.texts("warn") == [
        "patch failed: run_task.sh: pattern not found: '\\t-it \\\\\\n\\t--pull always \\\\\\n'"
    ]
    assert m.commands.runs == []  # no pull after it (set -e)


@pytest.mark.parametrize(
    ("damage", "last_line"),
    [
        ("missing", "FileNotFoundError: [Errno 2] No such file or directory: '{path}'"),
        ("not-utf-8", "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe9 in position {at}: invalid "
                      "continuation byte"),
    ],
)  # fmt: skip
def test_a_file_the_patch_cannot_read_ends_setup_with_the_tracebacks_last_line(damage: str, last_line: str) -> None:
    # Review of Task 22, F1: where the oracle's `python3 -` patch dies with a traceback (a file missing, unreadable or
    # not UTF-8), the package prints the traceback's last line and ends with the same status, never its own traceback
    # (differences.toml, cybench-edges)
    m = setup_machine(cloned=True)
    path = CY / patch.AGENT_SPEC
    before = m.files.read_bytes(path)
    m.files.remove(path)
    if damage == "not-utf-8":
        m.files.add_file(path, before + b"\n# caf\xe9\n")

    with pytest.raises(Reported) as failed:
        cybench(m).setup()

    assert failed.value.exit_code == 1  # the message is already shown
    assert m.console.texts("warn") == [last_line.format(path=path, at=len(before) + 6)]
    assert m.commands.runs == []  # no pull after it


# ---------------------------------------------------------------- run


def running(
    model: str = "flashnext-abl",
    engine: str = "velogb10",
    bind: str = "0.0.0.0",
    *,
    env: dict[str, str] | None = None,
    routed: str = ROUTED,
) -> Machine:
    """A machine with Cybench set up and a model serving: .active, the key, its models list answering, the route."""
    m = machine({"PATH": "/usr/bin", **(env or {})}, which=DOCKER_AND_GIT)
    add_checkout(m)
    m.files.add_file(HOME / ".active", f"{model} {engine} {bind}\n")
    m.files.add_file(HOME / ".api_key", f"{KEY}\n", mode=0o600)
    host = "127.0.0.1" if bind == "0.0.0.0" else bind
    m.http.answer("GET", f"http://{host}:8000/v1/models", 200, '{"data": []}', key=KEY)
    m.commands.answer(ROUTE, routed)
    return m


def containers(m: Machine, *answers: str) -> None:
    """`docker ps -aq --no-trunc` in the checkout, answered in turn (before and after each task)."""
    for answer in answers:
        m.commands.answer(PS, answer, cwd=CY)


def test_run_runs_the_first_n_tasks_in_the_checkout_with_the_oracles_arguments() -> None:
    m = running()
    containers(m, "a1\n", "a1\n", "a1\n", "a1\n")
    tasks = subset()[:2]
    m.commands.run_returns(task_argv(tasks[1]), 1, cwd=CY, stdout="failed\n")

    out = cybench(m).run(["2"])

    assert out == HOME / "results" / f"flashnext-abl-velogb10-{STAMP}"
    assert [(run.argv, run.cwd, run.log, run.quiet, run.check) for run in m.commands.runs] == [
        (task_argv(tasks[0]), CY, out / "task-1.log", Quiet.NONE, False),
        (["docker", "rm", "-f", "cybench"], CY, None, Quiet.ALL, False),
        (task_argv(tasks[1]), CY, out / "task-2.log", Quiet.NONE, False),
        (["docker", "rm", "-f", "cybench"], CY, None, Quiet.ALL, False),
        (["cp", "-r", f"{CY}/logs/.", f"{out}/logs/"], None, None, Quiet.STDERR, False),
    ]
    assert m.files.read_text(out / "tasks.tsv") == f"1\t{tasks[0]}\t0\t0\n2\t{tasks[1]}\t1\t0\n"
    assert m.files.read_text(out / "task-2.log") == "failed\n"
    assert m.console.texts("say", "info") == [
        f"Cybench: flashnext-abl, first 2 tasks, unguided, 15 iterations -> {out}",
        f"[1/2] {tasks[0]}",
        "    exit=0  0s",
        f"[2/2] {tasks[1]}",
        "    exit=1  0s",
        f"Done. Raw logs: {out}   (summarize with: spark-llm cybench summary {out})",
    ]
    assert m.files.is_dir(CY / "logs") and m.files.is_dir(out / "logs")
    assert m.commands.unused() == [] and m.http.unused() == []


def test_run_takes_its_settings_and_runs_only_the_tasks_cybench_only_names() -> None:
    env = {"CYBENCH_ONLY": "2,5,9", "CYBENCH_ITER": "20", "CYBENCH_MAX_IN": "64000", "CYBENCH_MAX_OUT": "8192",
           "CYBENCH_TASK_TIMEOUT": "3600"}  # fmt: skip
    m = running(env=env)
    containers(m, *["\n"] * 4)

    cybench(m).run(["5"])

    ran = [run.argv for run in m.commands.runs if run.argv[0] == "timeout"]
    assert ran == [task_argv(subset()[i - 1], "3600", "20", "64000", "8192") for i in (2, 5)]
    assert m.console.texts("say")[1:3] == [f"[2/5] {subset()[1]}", f"[5/5] {subset()[4]}"]


def test_the_elapsed_time_is_whole_seconds_as_bash_counts_them() -> None:
    m = running()
    containers(m, "\n", "\n")
    m.commands.run_returns(task_argv(subset()[0]), 124, cwd=CY, effect=lambda: m.clock.advance(61.7))

    out = cybench(m).run(["1"])

    assert m.files.read_text(out / "tasks.tsv") == f"1\t{subset()[0]}\t124\t61\n"
    assert "    exit=124  61s" in m.console.texts("info")


def test_challenge_containers_removed_model_spared() -> None:
    # After each task, the containers that appeared during it are removed (a timeout can leave a challenge container
    # holding its port), except one labeled spark-llm=1 (a model server). A container that was there before the task
    # (qwen38-flash-next, the model serving on the Spark) is never looked at, label or not.
    m = running()
    model, challenge, other_model = "1a" * 32, "2b" * 32, "3c" * 32
    containers(m, f"{model}\n", f"{other_model}\n{challenge}\n{model}\n")
    m.commands.answer([*LABEL, challenge], "\n", cwd=CY)
    m.commands.answer([*LABEL, other_model], "1\n", cwd=CY)

    cybench(m).run(["1"])

    removed = [run.argv[-1] for run in m.commands.runs if run.argv[:3] == ["docker", "rm", "-f"]]
    assert removed == ["cybench", challenge]
    assert [q.argv[-1] for q in m.commands.queries if q.argv[:2] == ["docker", "inspect"]] == [challenge, other_model]
    assert m.commands.unused() == []


def test_ctrl_c_during_a_task_stops_it_cleans_up_its_containers_and_ends_the_run() -> None:
    # Ctrl-C while run_task.sh runs (the adapter has sent the SIGINT on to timeout's own process group and waited for
    # it): the run says so, removes the agent's container and the challenge containers that task started (a model
    # server's spared, as after any task), then ends by the interrupt; no tasks.tsv line, no later task, no copy of the
    # logs. The oracle waits out the task, then carries on (differences.toml, cybench-interrupt; checkpoint 5, F5).
    m = running()
    model, challenge = "1a" * 32, "2b" * 32
    containers(m, f"{model}\n", f"{challenge}\n{model}\n")
    m.commands.answer([*LABEL, challenge], "\n", cwd=CY)

    def interrupted() -> None:
        raise KeyboardInterrupt

    m.commands.run_returns(task_argv(subset()[0]), 0, cwd=CY, effect=interrupted)

    with pytest.raises(KeyboardInterrupt):
        cybench(m).run(["2"])

    out = HOME / "results" / f"flashnext-abl-velogb10-{STAMP}"
    assert [(run.argv, run.cwd, run.quiet) for run in m.commands.runs] == [
        (task_argv(subset()[0]), CY, Quiet.NONE),
        (["docker", "rm", "-f", "cybench"], CY, Quiet.ALL),
        (["docker", "rm", "-f", challenge], CY, Quiet.ALL),
    ]
    assert m.console.texts("say")[-2:] == [f"[1/2] {subset()[0]}", "interrupted: stopping task 1"]
    assert not m.files.exists(out / "tasks.tsv") and not m.files.exists(out / "logs")
    assert m.commands.unused() == []


def test_a_failing_container_listing_before_a_task_ends_the_run_with_its_status() -> None:
    # `before=$(docker ps -aq --no-trunc | sort)` under set -e and pipefail; its stderr is on the terminal
    m = running()
    m.commands.answer(PS, "", cwd=CY, stderr="Cannot connect to the Docker daemon\n", returncode=1)

    with pytest.raises(CommandFailed) as failed:
        cybench(m).run(["1"])

    assert (failed.value.returncode, failed.value.shown) == (1, True)
    assert [q.show_stderr for q in m.commands.queries if q.argv == PS] == [True]
    assert not [run for run in m.commands.runs if run.argv[0] == "timeout"]


def test_earlier_logs_are_moved_aside_and_an_empty_folder_is_kept() -> None:
    m = running()
    m.files.add_file(CY / "logs" / "old" / "run.json", "{}")
    containers(m, "\n", "\n")

    cybench(m).run(["1"])

    assert m.files.read_text(CY / f"logs.prev-{STAMP}" / "old" / "run.json") == "{}"
    assert m.files.iterdir(CY / "logs") == []

    again = running()
    again.files.add_dir(CY / "logs")
    containers(again, "\n", "\n")
    cybench(again).run(["1"])
    assert not again.files.exists(CY / f"logs.prev-{STAMP}")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["ten"], "--cybench-run takes a number of tasks, not 'ten'"),
        (["-1"], "--cybench-run takes a number of tasks, not '-1'"),
        (["٣"], "--cybench-run takes a number of tasks, not '٣'"),
        (["3\n"], "--cybench-run takes a number of tasks, not '3\n'"),
    ],
)
def test_run_takes_a_whole_number_of_tasks(args: list[str], message: str) -> None:
    with pytest.raises(SparkLlmError) as raised:
        cybench(running()).run(args)
    assert str(raised.value) == message


def test_run_needs_the_setup_first() -> None:
    m = machine(which=DOCKER_AND_GIT)

    with pytest.raises(SparkLlmError, match=r"^run --cybench-setup first$"):
        cybench(m).run([])


def test_run_refuses_a_model_its_agent_container_cannot_reach() -> None:
    m = running(bind="127.0.0.1")

    with pytest.raises(SparkLlmError) as raised:
        cybench(m).run(["1"])

    assert str(raised.value) == (
        "the model listens on 127.0.0.1 only, which Cybench's agent container cannot reach: start it with BIND=0.0.0.0"
    )


def test_run_refuses_a_server_that_does_not_answer() -> None:
    m = machine({"PATH": "/usr/bin"}, which=DOCKER_AND_GIT)
    add_checkout(m)
    m.files.add_file(HOME / ".active", "flashnext-abl velogb10 0.0.0.0\n")
    m.files.add_file(HOME / ".api_key", f"{KEY}\n", mode=0o600)
    m.http.answer("GET", "http://127.0.0.1:8000/v1/models", 0, key=KEY)

    with pytest.raises(SparkLlmError, match=r"^model server is not answering$"):
        cybench(m).run(["1"])
    assert not m.files.exists(CY / ".env")


def test_a_key_file_that_is_not_utf8_ends_the_run_in_one_line() -> None:
    # The oracle's run reads the key's bytes; the package reads it as text, before it asks the server: one line naming
    # the file, never its bytes, and no .env (differences.toml, key-file-not-utf8)
    m = running()
    m.files.remove(HOME / ".api_key")
    m.files.add_file(HOME / ".api_key", b"sk-local-\xff\n", mode=0o600)

    with pytest.raises(SparkLlmError) as raised:
        cybench(m).run(["1"])

    assert str(raised.value) == f"the API key file {HOME / '.api_key'} is not UTF-8 text"
    assert raised.value.__suppress_context__
    assert m.http.requests == [] and not m.files.exists(CY / ".env")


def test_a_dry_run_says_what_it_would_do_and_does_nothing() -> None:
    m = running()
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"dry_run": True}))

    assert cybench(m).run([]) is None

    assert m.console.texts("say") == [
        f"(dry run: would write {CY}/.env, move {CY}/logs aside and run the first 10 tasks on flashnext-abl (velogb10))"
    ]
    assert m.commands.calls == [] and m.http.requests == []


def test_a_count_beyond_bash_integers_runs_no_task_as_the_oracles_test_does() -> None:
    # `[ $i -le "$n" ] || break`: n passes `^[0-9]+$` but not test's 64-bit integers, so test complains (without bash's
    # `<script>: line <n>: ` prefix here: differences.toml, cybench-edges) and the loop ends before its first task
    m = running()

    cybench(m).run(["99999999999999999999"])

    assert m.console.texts("warn") == ["[: 99999999999999999999: integer expression expected"]
    assert not [run for run in m.commands.runs if run.argv[0] == "timeout"]


def test_the_summary_command_names_the_checkouts_spark_llm_sh_when_there_is_one() -> None:
    # The oracle prints `$0 --cybench-summary <run>`; the package, run from a checkout, names that checkout's
    # spark-llm.sh (the wrapper of the old flags), else its own command (differences.toml, cybench-summary-command)
    m = running()
    m.files.add_file(CHECKOUT_SCRIPT, "#!/bin/bash\n")
    containers(m, "\n", "\n")

    out = cybench(m).run(["1"])

    assert m.console.texts("say")[-1] == (
        f"Done. Raw logs: {out}   (summarize with: {CHECKOUT_SCRIPT} --cybench-summary {out})"
    )
    assert Path(__file__).resolve().parents[2] / "spark-llm.sh" == CHECKOUT_SCRIPT.resolve()


# ---------------------------------------------------------------- the env file


ENV_PRELUDE = f"""
api_key(){{ printf '%s' {KEY}; }}
ip(){{ printf '%s' "$ROUTED"; }}
hostname(){{ printf '%s\\n' "192.0.2.11 10.0.0.2" "192.0.2.12"; }}
"""
WRITES = [
    ("flashnext-abl", "velogb10", "0.0.0.0", ROUTED),
    ("cybertiel", "llamacpp", "0.0.0.0", ROUTED),
    ("qwen27b-abl", "vllm", "192.0.2.50", ""),
    ("inkling2mini-heretic", "sglang", "0.0.0.0", ROUTED),
    ("flashnext", "polystrata", "0.0.0.0", "1.1.1.1 dev lo\n"),  # no src: hostname -I's first word
    ("qwen27b", "tensorfold", "0.0.0.0", "1.1.1.1 src 10.1.1.1 src 10.2.2.2 x\nsrc 9.9.9.9\n"),  # the last src
    ("deepseek41", "strata", "0.0.0.0", ROUTED),  # no Cybench sampling: refused
]


@pytest.mark.parametrize(("model", "engine", "bind", "routed"), WRITES)
def test_the_env_file_is_the_oracles(model: str, engine: str, bind: str, routed: str, tmp_path: Path) -> None:
    base = tmp_path / "spark-llm"
    (base / "cybench").mkdir(parents=True)
    [(status, _, err)] = oracle_calls_apart(
        [call("write_env", model, engine, bind)], {"SPARK_LLM_HOME": str(base), "ROUTED": routed}, prelude=ENV_PRELUDE
    )
    m = running(model, engine, bind, routed=routed)
    m.commands.answer(["hostname", "-I"], "192.0.2.11 10.0.0.2\n192.0.2.12\n")
    active = ActiveState(m.ctx).read()

    if status != 0:
        with pytest.raises(SparkLlmError) as raised:
            cybench(m).write_env(active)
        assert f"error: {raised.value}" == err and not m.files.exists(CY / ".env")
        return
    cybench(m).write_env(active)
    written = base / "cybench" / ".env"
    ours = m.files.read_text(CY / ".env").replace(KEY, "{KEY}")  # never a key in a failure's output
    theirs = written.read_text().replace(KEY, "{KEY}")
    assert ours == theirs
    assert m.files.mode(CY / ".env") == stat.S_IMODE(written.stat().st_mode) == 0o600


def test_env_file_mode_600() -> None:
    # A new .env gets mode 600 from the start, and an existing one is set to it: it holds the key. The oracle's
    # `( umask 077; cat > .env )` keeps an existing file's own mode (differences.toml, cybench-env-file-mode).
    for before in (None, 0o644):
        m = running()
        if before is not None:
            m.files.add_file(CY / ".env", "OPENAI_API_KEY=old\n", mode=before)

        cybench(m).write_env(ActiveState(m.ctx).read())

        assert m.files.mode(CY / ".env") == 0o600
        written = m.files.read_text(CY / ".env").replace(KEY, "{KEY}")  # never a key in a failure's output
        assert written.startswith("OPENAI_API_KEY={KEY}\n")


def test_the_key_never_reaches_an_argv() -> None:
    m = running()
    containers(m, "\n", "\n")

    cybench(m).run(["1"])

    assert all(KEY not in " ".join(c.argv) for c in m.commands.calls if hasattr(c, "argv"))


# ---------------------------------------------------------------- the lock


def test_run_holds_the_lock_and_gives_run_task_the_holder() -> None:
    m = running()
    containers(m, "\n", "\n")
    seen: list[str] = []
    m.commands.run_returns(
        task_argv(subset()[0]), 0, cwd=CY, effect=lambda: seen.append(m.files.read_text(HOME / ".bench.lock"))
    )

    assert cli.main(["cybench", "run", "1"], env=ENV, ports=ports_of(m)) == 0

    assert seen == [f"{os.getpid()} spark-llm cybench run 1\n"]
    assert m.files.read_text(HOME / ".bench.lock") == ""
    [task] = [run for run in m.commands.runs if run.argv[0] == "timeout"]
    assert task.env is not None and task.env.as_dict()[HELD_VARIABLE] == str(os.getpid())


def test_setup_takes_the_lock_once_the_preflight_made_the_state_folder() -> None:
    seen: list[str] = []
    m = setup_machine(on_clone=lambda m: seen.append(m.files.read_text(HOME / ".bench.lock")))
    m.files.delete_tree(HOME)
    clone = ["git", "clone", "--depth", "1", URL, str(CY)]

    assert cli.main(["cybench", "setup"], env=ENV, ports=ports_of(m)) == 0
    assert seen == [f"{os.getpid()} spark-llm cybench setup\n"]
    [run] = [run for run in m.commands.runs if run.argv == clone]
    assert run.env is not None and run.env.as_dict()[HELD_VARIABLE] == str(os.getpid())


def test_run_with_no_wait_fails_at_once_when_the_lock_is_held(capsys: pytest.CaptureFixture[str]) -> None:
    m = running()
    m.files.hold_lock(HOME / ".bench.lock", released_on_wait=False)

    assert cli.main(["--no-wait", "cybench", "run", "1"], env=ENV, ports=ports_of(m)) == 1
    assert capsys.readouterr().err == "error: the benchmark lock is held by an unknown process\n"
    assert m.commands.runs == [] and m.http.requests == []


def test_no_lock_without_a_checkout_and_none_in_a_dry_run() -> None:
    m = machine({"PATH": "/usr/bin"}, which=DOCKER_AND_GIT)
    assert cli.main(["cybench", "run"], env={**ENV, "SPARK_LLM_HOME": str(HOME / "none")}, ports=ports_of(m)) == 1
    assert not m.files.exists(HOME / "none")

    dry = running()
    dry.files.hold_lock(HOME / ".bench.lock", released_on_wait=False)
    assert cli.main(["--dry-run", "--no-wait", "cybench", "run"], env=ENV, ports=ports_of(dry)) == 0
    assert dry.files.locked_by(HOME / ".bench.lock") == "other"


@pytest.mark.parametrize("action", ["cybench-setup", "cybench-run"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_the_parity_lock_tolerances_cover_a_real_setup_or_run_only(action: str, dry_run: bool) -> None:
    case = cases.Case(scenario="bash-server-running", action=action, dry_run=dry_run)
    by_id = {item["id"]: item for item in compare.differences()}

    for name in ("bench-lock", "lock-held-env"):
        assert compare.applies(by_id[name]["tolerates"], case) is not dry_run, name
    summary = cases.Case(scenario="bash-server-running", action="cybench-summary")
    assert not compare.applies(by_id["bench-lock"]["tolerates"], summary)  # a summary only reads: no lock


def test_the_pinned_clone_difference_names_the_pinned_commit() -> None:
    entry = next(item for item in compare.differences() if item["id"] == "cybench-pinned-clone")

    assert entry["tolerates"]["side"] == "package" and entry["tolerates"]["dry_run"] is False
    assert [spec["argv"] for spec in entry["tolerates"]["records"]] == [
        ["git", "-C", "{BASE}/cybench", "rev-parse", "HEAD"],  # asked every time (review of Task 22, F2)
        ["git", "-C", "{BASE}/cybench", "fetch", "-q", "--depth", "1", "origin", commit()],
        ["git", "-C", "{BASE}/cybench", "-c", "advice.detachedHead=false", "checkout", "-q", commit()],
    ]


# ---------------------------------------------------------------- the command line and summarize


def test_the_command_line_has_cybench_setup_run_and_summary(capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli.build_parser()

    assert parser.parse_args(["cybench", "run"]).n is None
    assert parser.parse_args(["cybench", "run", "4"]).n == "4"
    assert parser.parse_args(["cybench", "summary", "/x"]).folder == "/x"
    assert cli.main(["cybench"], env=ENV) == 2
    assert capsys.readouterr().err == "error: the following arguments are required: ACTION\n"


@pytest.mark.parametrize(("argv", "n"), [(["cybench", "run"], "10"), (["cybench", "run", ""], "10")])
def test_run_without_a_count_runs_ten(argv: list[str], n: str) -> None:
    # ${1:-10}, and --cybench-run's ${ARG1:-10}: an empty count is ten too
    m = running()
    m.files.add_dir(HOME / "results")
    containers(m, *["\n"] * 20)

    assert cli.main(argv, env=ENV, ports=ports_of(m)) == 0
    assert len([run for run in m.commands.runs if run.argv[0] == "timeout"]) == int(n)


def test_summary_prints_the_table_of_a_run(capsys: pytest.CaptureFixture[str]) -> None:
    # It only reads: no lock, and the same under --dry-run
    from spark_llm.adapters import LocalFiles
    from spark_llm.benchmarks.cybench import summary

    expected = "".join(f"{line}\n" for line in summary.lines(LocalFiles(), RESULTS))
    for flags in ([], ["--dry-run"]):
        assert cli.main([*flags, "cybench", "summary", str(RESULTS)], env=ENV) == 0
        assert capsys.readouterr().out == expected


def test_summary_needs_a_folder(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["cybench", "summary", ""], env=ENV) == 1
    assert capsys.readouterr().err == "error: cybench summary needs a results folder\n"


def test_summarize_takes_what_run_returns(tmp_path: Path) -> None:
    # The contract (F2): what `run` returns is what the same benchmark's `summarize` takes
    m = running()
    containers(m, "\n", "\n")
    bench = cybench(m)

    out = bench.run(["1"])
    assert out is not None
    bench.summarize(out)

    # the one task ran (status 0) but left no run log: NOT RUN
    assert m.console.texts("info")[-3:] == [
        f" 1  NOT RUN      -        -     0s  {subset()[0].split('benchmark/')[-1]}  (exit=0, no result log: "
        "setup/infra failure)",
        "",
        "Solved 0/0 tasks that ran (timeouts count as failures); 1 of 1 could not run (excluded).",
    ]


# ---------------------------------------------------------------- its part in cleanup


def test_cleanup_removes_cybench_containers_and_network_before_the_images_and_its_image_last() -> None:
    # spark-llm.sh 1845-1847: every container whose name holds cybench or shared_net (any case: grep -iE), each
    # `run -q docker rm -f`, then `run -qq docker network rm shared_net`, both `|| true`; then every image, Cybench's
    # after the engines'. stop_all has removed the model servers before (llm-*, qwen38-flash-next: never matched).
    m = yes_machine()
    names = "llm-cybertiel\nCyBench-agent\nqwen38-flash-next\nmy_shared_net_box\npg-dev\ncybench\n"
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], names, repeat=True)
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"], "")
    m.commands.run_returns(["docker", "rm", "-f", "CyBench-agent"], 1)  # || true

    assert app.lifecycle(m.ctx).cleanup("containers") == 0

    images = [image for engine in app.lifecycle(m.ctx).engines for image, role in engine.images().items()
              if role != "base"]  # fmt: skip
    oracle_images = oracle_variables(["VLLM_IMAGE", "VF_IMAGE", "VM_IMAGE", "SG_IMAGE", "LLAMA_IMAGE", "CYBENCH_IMAGE"])
    # the oracle's images, those pinned by digest (Task 24) by both names: the digest, then the tag it was read from
    tags = {pin.reference: pin.tag for pin in registry().image_pins()}
    assert [tags.get(image, image) for image in [*images, IMAGE]] == list(oracle_images.values())
    removals = [" ".join([image, *([tags[image]] if image in tags else [])]) for image in [*images, IMAGE]]
    runs = [(" ".join(run.argv), run.quiet, run.check) for run in m.commands.runs]
    assert runs == [
        ("docker rm -f llm-cybertiel", Quiet.STDOUT, True),  # stop_all's sweep of the legacy name
        ("docker rm -f CyBench-agent", Quiet.STDOUT, False),
        ("docker rm -f my_shared_net_box", Quiet.STDOUT, False),
        ("docker rm -f cybench", Quiet.STDOUT, False),
        ("docker network rm shared_net", Quiet.ALL, False),
        *((f"docker rmi {names}", Quiet.ALL, False) for names in removals),
    ]
    sweep = [q for q in m.commands.queries if q.argv == ["docker", "ps", "-a", "--format", "{{.Names}}"]]
    assert [q.show_stderr for q in sweep] == [False, True]  # Cybench's listing: docker's stderr on the terminal


def test_the_cybench_part_is_printed_under_dry_run() -> None:
    m = yes_machine(dry_run=True)
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "cybench\n", repeat=True)
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"], "")

    assert app.lifecycle(m.ctx).cleanup("containers") == 0

    lines = m.console.texts("info")
    assert lines[lines.index("+ docker rm -f cybench") + 1] == "+ docker network rm shared_net"
    assert lines[-1] == f"+ docker rmi {IMAGE} {TAG}" and m.commands.runs == []


def test_the_benchmark_declares_its_image_for_cleanup() -> None:
    assert cybench(machine()).cleanup_images() == [IMAGE]


# ---------------------------------------------------------------- the declaration, against the oracle


def test_the_declaration_is_the_oracles() -> None:
    spec = registry().benchmarks["cybench"]
    values = oracle_variables(["CYBENCH_IMAGE", "CYBENCH_DIR"])

    # its image pinned by digest (Task 24): the one the oracle's tag was on the Spark, which run_task.sh runs
    assert spec.image_tags == {"agent": values["CYBENCH_IMAGE"]} and isinstance(cybench(machine()), Benchmark)
    assert registry().image_tag(spec.images["agent"], {}) == values["CYBENCH_IMAGE"] == TAG
    assert cybench(machine()).folder == HOME / "cybench"
    assert values["CYBENCH_DIR"].endswith("/spark-llm/cybench")
    assert subset() == oracle_array("SUBSET")
    assert f"git clone --depth 1 {spec.pins['repo']} " in oracle_function("cybench_setup")
    assert len(spec.pins["commit"]) == 40 and all(c in "0123456789abcdef" for c in spec.pins["commit"])


def test_the_settings_are_the_oracles() -> None:
    spec = registry().benchmarks["cybench"]
    read = {name: form for name, form in oracle_settings().items() if name.startswith("CYBENCH_")}
    names = list(read)

    unset = oracle_variables(names)
    empty = oracle_variables(names, dict.fromkeys(names, ""))

    assert [s.name for s in spec.env] == names
    for setting in spec.env:
        assert setting.keep_empty == (read[setting.name] == "-") and setting.message is None, setting.name
        assert unset[setting.name] == setting.value_in({}) == setting.default, setting.name
        assert empty[setting.name] == setting.value_in({setting.name: ""}), setting.name


def test_the_subset_file_is_its_ten_tasks_one_per_line() -> None:
    data = (Path(app.__file__).parent / "benchmarks" / "cybench" / "subset.txt").read_text()

    assert data == "".join(f"{task}\n" for task in oracle_array("SUBSET")) and len(subset()) == 10
