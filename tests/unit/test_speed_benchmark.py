"""The speed benchmark (benchmarks/speed/plugin.py): `spark-llm speed [CASES]` and `spark-llm parity`, the oracle's
`--speed [cases]` and `--parity` (spark-llm.sh thinking_off 1651, speed 1653-1675), checked against the oracle's own
speed function on the same state folder. speedtest.py runs as `python3 <file> ...`, the first python3 on PATH outside
the package's own environment (design, Anti-goals; core.pythons), under the benchmark lock."""

import json
import os
import re
import shlex
from pathlib import Path

import pytest

from spark_llm import app, cli
from spark_llm.benchmarks import Benchmark
from spark_llm.benchmarks.speed.plugin import PLUGIN, SCRIPT, Speed
from spark_llm.core.lock import HELD_VARIABLE, BenchLock
from spark_llm.core.pythons import PACKAGE_BIN, system_python3
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.settings import Settings
from tests.parity import cases, compare
from tests.unit.machine import HOME, Machine, machine, registry
from tests.unit.oracle_shell import ORACLE, call, oracle_calls_apart
from tests.unit.test_engine_contract import names_in

STAMP = "20260101-000000"  # the fake clock's start, as `date +%Y%m%d-%H%M%S` prints it
KEY_FILE = HOME / ".api_key"
META = {
    "bind": "0.0.0.0",
    "ctx": "262144",
    "engine": "velogb10",
    "model": "flashnext-abl",
    "served": "Qwen3.8-Flash-Next-Uncensored",
    "started": "2026-12-03T22:00:00+0000",
}


def meta_text(model: str, engine: str, bind: str = "0.0.0.0") -> str:
    """.active.json as write_active leaves it for `model` on `engine` (json.dump, indent 1, no newline at the end)."""
    served = registry().resolve(model, engine).served
    meta = META | {"bind": bind, "engine": engine, "model": model, "served": served}
    return json.dumps(meta, indent=1, sort_keys=True)


def serving(
    m: Machine, model: str = "flashnext-abl", engine: str = "velogb10", bind: str = "0.0.0.0", meta: str | None = None
) -> None:
    """The state folder of a running server: .active and .active.json, the key file, and the package's speedtest.py."""
    home = m.ctx.paths.home
    m.files.add_file(home / ".active", f"{model} {engine} {bind}\n")
    m.files.add_file(home / ".active.json", meta_text(model, engine, bind) if meta is None else meta)
    m.files.add_file(home / ".api_key", "sk-local-test\n", mode=0o600)
    m.files.add_file(SCRIPT, (ORACLE / "speedtest.py").read_bytes())


def speed(m: Machine, *, lock: BenchLock | None = None) -> Speed:
    found = app.benchmark(m.ctx, "speed", lock=lock)
    assert isinstance(found, Speed)
    return found


def common(model: str = "flashnext-abl", engine: str = "velogb10", url: str = "http://127.0.0.1:8000/v1") -> list[str]:
    served = registry().resolve(model, engine).served
    thinking = '{"chat_template_kwargs":{"enable_thinking":false}}'
    return [
        "python3", str(SCRIPT), "--base-url", url, "--key-file", str(KEY_FILE), "--model", served,
        "--label", f"{model}-{engine}", "--extra-body", thinking, "--meta", meta_text(model, engine),
    ]  # fmt: skip


# ---------------------------------------------------------------- what runs


def test_speed_runs_speedtest_on_the_running_model_as_the_oracle_does() -> None:
    m = machine({"PATH": "/usr/bin:/bin"})
    serving(m)

    out = speed(m).run(["speed"])

    assert out == HOME / "speed" / f"flashnext-abl-velogb10-{STAMP}"
    assert [run.argv for run in m.commands.runs] == [
        [*common(), "--cases", "short,4k,16k,32k", "--runs", "3", "--out", f"{out}.json"]
    ]
    assert m.console.texts("say") == [f"Results: {out}*.json"]
    assert all(m.files.is_dir(HOME / name) for name in ("models", "logs", "results", "speed"))  # make_dirs


def test_parity_runs_the_fixed_prompts() -> None:
    m = machine()
    serving(m)

    out = speed(m).run(["parity"])

    assert [run.argv for run in m.commands.runs] == [[*common(), "--parity", "--out", f"{out}-parity.json"]]
    assert m.console.texts("say") == [f"Results: {out}*.json"]


def test_cases_runs_and_the_needle_come_from_the_command_and_settings() -> None:
    m = machine({"SPEED_RUNS": "5", "SPEED_NEEDLE": "65536"})
    serving(m)

    out = speed(m).run(["speed", "4k,agentic"])

    assert [run.argv for run in m.commands.runs] == [
        [*common(), "--cases", "4k,agentic", "--runs", "5", "--out", f"{out}.json"],
        [*common(), "--needle", "65536", "--out", f"{out}-needle.json"],
    ]


def test_speed_interpreter_excludes_own_venv() -> None:
    # `uv run` puts the package's own .venv/bin first on PATH: speedtest.py builds its prompts from the standard library
    # of the interpreter that runs it, which must be the Bash script's, the first python3 on PATH outside it (design,
    # Anti-goals; core.pythons, ruling R9-1)
    if PACKAGE_BIN is None:
        pytest.skip("the tests run outside a virtual environment")
    m = machine({"PATH": f"{PACKAGE_BIN}:/usr/bin:/bin", "LANG": "C.UTF-8"})
    serving(m)
    for folder in (PACKAGE_BIN, Path("/usr/bin")):
        m.files.add_file(folder / "python3", "#!", mode=0o755)

    speed(m).run(["speed"])

    [run] = m.commands.runs
    assert run.argv[:2] == ["python3", str(SCRIPT)]
    assert run.env is not None
    env = run.env.as_dict()
    assert env["PATH"] == "/usr/bin:/bin"
    assert env["LANG"] == "C.UTF-8" and env["SPARK_LLM_HOME"] == str(HOME)  # the rest of the run's environment
    assert system_python3(m.ctx) == "/usr/bin/python3"  # what `python3` is through the run's PATH less the venv


def test_dry_run_prints_the_runs_and_no_results() -> None:
    m = machine({"SPEED_NEEDLE": "1000"}, dry_run=True)
    serving(m)

    assert speed(m).run(["speed"]) is None  # no results under --dry-run

    out = f"{HOME}/speed/flashnext-abl-velogb10-{STAMP}"
    assert m.console.texts("info") == [
        "+ " + " ".join([*common(), "--cases", "short,4k,16k,32k", "--runs", "3", "--out", f"{out}.json"]),
        "+ " + " ".join([*common(), "--needle", "1000", "--out", f"{out}-needle.json"]),
    ]
    assert m.console.texts("say") == [] and m.commands.runs == []
    assert not m.files.exists(HOME / "speed")  # make_dirs does nothing under --dry-run


def test_a_failing_speedtest_ends_the_run_with_its_status() -> None:
    m = machine()
    serving(m)
    argv = [
        *common(),
        "--cases",
        "short,4k,16k,32k",
        "--runs",
        "3",
        "--out",
        f"{HOME}/speed/flashnext-abl-velogb10-{STAMP}.json",
    ]
    m.commands.run_returns(argv, 2)

    with pytest.raises(CommandFailed) as failed:
        speed(m).run(["speed"])

    assert failed.value.returncode == 2
    assert m.console.texts("say") == []  # set -e: no Results line after a failed run


@pytest.mark.parametrize(
    ("active", "message"),
    [
        (None, "no model is running (use --start)"),
        ("", "no model is running (use --start)"),
        ("nope velogb10 0.0.0.0\n", "says 'nope velogb10 0.0.0.0', which this version cannot read"),
    ],
)
def test_speed_needs_a_running_model(active: str | None, message: str) -> None:
    m = machine()
    if active is not None:
        m.files.add_file(HOME / ".active", active)

    with pytest.raises(SparkLlmError, match=re.escape(message)):
        speed(m).run(["speed"])

    assert m.commands.runs == []


def test_a_missing_speedtest_is_refused_as_the_oracle_refuses_it() -> None:
    # [ -f "$st" ] || die "speedtest.py is missing beside $0": the file it must sit beside is the plugin
    m = machine()
    serving(m)
    m.files.remove(SCRIPT)

    with pytest.raises(SparkLlmError, match=rf"^speedtest\.py is missing beside {re.escape(str(PLUGIN))}$"):
        speed(m).run(["speed"])

    assert m.commands.runs == [] and not m.files.exists(HOME / "speed")


@pytest.mark.parametrize("args", [[], ["nope"], ["parity", "4k"], ["speed", "4k", "16k"]])
def test_run_takes_a_mode_and_for_speed_its_cases(args: list[str]) -> None:
    with pytest.raises(SparkLlmError, match=r"^internal: "):
        speed(machine()).run(args)


# ---------------------------------------------------------------- what the oracle's speed does on the same tree

# The oracle's speed function on a state folder on disk: `run` records each argv (the elements apart) instead of
# running it, unless under --dry-run, where it prints as the oracle's does; date is the fake clock's instant; the
# script folder is the oracle's own, which holds speedtest.py.
PRELUDE = rf"""
SCRIPT_DIR={shlex.quote(str(ORACLE))}
date(){{ echo {STAMP}; }}
make_dirs(){{ :; }}
run(){{
  if [ "$DRY" = 1 ]; then printf '+ %s\n' "$*"; return 0; fi
  printf 'RUN'; printf '\037%s' "$@"; printf '\035'
}}
"""
RUN = re.compile(r"RUN((?:\x1f[^\x1f\x1d]*)*)\x1d")
BASH_PREFIX = re.compile(r"^.*?: line [0-9]+: ", re.MULTILINE)  # bash's own `<script>: line <n>: ` before its message


def oracle_speed(
    base: Path, env: dict[str, str], *args: str, dry_run: bool = False
) -> tuple[int, list[list[str]], str, str]:
    """The oracle's speed (`speed <args>`: its mode, then its cases): its status, the argv of each run (speedtest.py
    named as the package's copy), its stdout without the runs, and its stderr without bash's own prefix."""
    command = ("DRY=1; " if dry_run else "") + call("speed", *args)
    [(status, out, err)] = oracle_calls_apart([command], {"SPARK_LLM_HOME": str(base), **env}, prelude=PRELUDE)
    runs = [match.group(1).split("\x1f")[1:] for match in RUN.finditer(out)]
    for argv in runs:
        assert argv[1] == f"{ORACLE}/speedtest.py"
        argv[1] = str(SCRIPT)
    return status, runs, RUN.sub("", out).replace(f"{ORACLE}/speedtest.py", str(SCRIPT)), BASH_PREFIX.sub("", err)


def package_speed(m: Machine, *args: str) -> tuple[int, list[list[str]], str, str]:
    """The package's speed, as oracle_speed gives the oracle's."""
    status = 0
    try:
        speed(m).run(list(args))
    except SparkLlmError as error:
        m.console.warn(f"error: {error}")
        status = 1
    out = "".join(
        f"\x1b[1m{line.text}\x1b[0m\n" if line.kind == "say" else f"{line.text}\n"
        for line in m.console.lines
        if line.kind in ("say", "info")
    )
    err = "".join(f"{line.text}\n" for line in m.console.lines if line.kind == "warn")
    return status, [run.argv for run in m.commands.runs], out.rstrip("\n"), err.rstrip("\n")


VG = ("flashnext-abl", "velogb10", "0.0.0.0")  # .active of the scenario bash-server-running
ON_DISK = [
    pytest.param({}, ("speed",), VG, id="default"),
    pytest.param({}, ("speed", "4k"), VG, id="cases"),
    pytest.param({}, ("speed", ""), VG, id="empty-cases"),
    pytest.param({}, ("parity",), VG, id="parity"),
    pytest.param({}, ("speed",), ("inkling2mini-heretic", "sglang", "0.0.0.0"), id="inkling"),
    pytest.param({}, ("parity",), ("inkling2mini-heretic", "sglang", "0.0.0.0"), id="inkling-parity"),
    pytest.param({}, ("speed",), ("cybertiel", "llamacpp", "127.0.0.1"), id="bind-loopback"),
    pytest.param({}, ("speed",), ("deepseek41", "strata", ""), id="no-bind"),
    pytest.param({"PORT": "8100"}, ("speed",), ("qwen27b-abl", "vllm", "0.0.0.0"), id="port"),
    pytest.param({"SPEED_RUNS": "5", "SPEED_NEEDLE": "65536"}, ("speed",), ("flashnext", "polystrata", "0.0.0.0"),
                 id="settings"),
    pytest.param({"SPEED_RUNS": "", "SPEED_NEEDLE": ""}, ("speed",), VG, id="empty-settings"),
    pytest.param({"SPEED_RUNS": "two"}, ("speed",), VG, id="runs-as-given"),
    pytest.param({"SPEED_NEEDLE": "65536"}, ("parity",), VG, id="parity-no-needle"),
]  # fmt: skip
# SPEED_NEEDLE as `[ "${SPEED_NEEDLE:-0}" -gt 0 ]` reads it: bash's integers (white space around, a sign, no overflow);
# anything else is bash's complaint on stderr and no needle run
NEEDLES = [" 7", "+7", "7 ", "7\t", "\n7", "007", "0", "-3", "abc", "7x", "0x10", "7\n", " ", "9223372036854775807",
           "9223372036854775808", "-9223372036854775809", "٣"]  # fmt: skip


def on_disk(tmp_path: Path, env: dict[str, str], active: tuple[str, str, str], *, dry_run: bool = False) -> Machine:
    """A machine whose state folder is `tmp_path`/spark-llm, with the same .active and .active.json on disk for the
    oracle and in the fakes for the package."""
    base = tmp_path / "spark-llm"
    m = machine({"SPARK_LLM_HOME": str(base), **env}, dry_run=dry_run)
    model, engine, bind = active
    files = {
        ".active": f"{model} {engine} {bind}".rstrip(" ") + "\n",
        ".active.json": meta_text(model, engine, bind or "0.0.0.0"),
    }
    base.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (base / name).write_text(text)
        m.files.add_file(base / name, text)
    m.files.add_file(SCRIPT, b"#!")
    return m


@pytest.mark.parametrize(("env", "args", "active"), ON_DISK)
@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_speed_is_the_oracles_speed(
    env: dict[str, str], args: tuple[str, ...], active: tuple[str, str, str], dry_run: bool, tmp_path: Path
) -> None:
    m = on_disk(tmp_path, env, active, dry_run=dry_run)

    assert package_speed(m, *args) == oracle_speed(tmp_path / "spark-llm", env, *args, dry_run=dry_run)


@pytest.mark.parametrize("needle", NEEDLES)
def test_the_needle_runs_when_the_oracles_test_says_it_is_above_zero(needle: str, tmp_path: Path) -> None:
    env = {"SPEED_NEEDLE": needle}
    m = on_disk(tmp_path, env, VG)

    assert package_speed(m, "speed") == oracle_speed(tmp_path / "spark-llm", env, "speed")


@pytest.mark.parametrize(
    "meta",
    ["", "\n\n", '{"x": 1}\n\n\n', '{"x":\n 1}', "not json at all", '{"a": "b"}\x00\n'],
    ids=["empty", "newlines", "trailing-newlines", "inner-newline", "not-json", "nul"],
)
def test_meta_is_the_active_json_text_as_bash_reads_it(meta: str, tmp_path: Path) -> None:
    # `if [ -s "$ACTIVE_META" ]; then meta=$(<"$ACTIVE_META"); fi`: the file's text with its trailing newlines dropped
    # (and a NUL byte, which bash drops with a warning), else {}
    m = on_disk(tmp_path, {}, VG)
    base = tmp_path / "spark-llm"
    (base / ".active.json").write_bytes(meta.encode())
    m.files.remove(base / ".active.json")
    m.files.add_file(base / ".active.json", meta.encode())

    status, runs, out, _ = oracle_speed(base, {}, "speed")
    found = package_speed(m, "speed")

    assert (found[0], found[1], found[2]) == (status, runs, out)  # bash 4.4+ warns of the NUL on stderr
    [argv] = runs
    assert argv[argv.index("--meta") + 1] == ("{}" if not meta else meta.replace("\x00", "").rstrip("\n"))


def test_meta_is_the_active_json_a_real_start_wrote(tmp_path: Path) -> None:
    # Carry-forward (Task 12): what ActiveState.write records from a real engine's run_config at the end of a start is
    # what speedtest.py gets as --meta, the engine config the result records
    from tests.unit.test_engine_llamacpp import real_start_machine

    m, _, _ = real_start_machine(tmp_path)
    app.lifecycle(m.ctx).start("cybertiel", "llamacpp")
    written = m.files.read_text(tmp_path / "spark-llm" / ".active.json")
    m.files.add_file(SCRIPT, b"#!")

    speed(m).run(["speed"])

    [argv] = [run.argv for run in m.commands.runs if run.argv[0] == "python3"]
    assert argv[argv.index("--meta") + 1] == written
    assert json.loads(written)["engine"] == "llamacpp" and json.loads(written)["image_id"] == "sha256:feed"
    assert argv[argv.index("--base-url") + 1] == "http://127.0.0.1:8000/v1"  # BIND=127.0.0.1, as .active says


# ---------------------------------------------------------------- the lock


def ports_of(m: Machine) -> cli.PortsFactory:
    def ports(settings: Settings) -> cli.Ports:
        return cli.Ports(m.commands, m.files, m.http, m.clock, m.console, m.processes)

    return ports


@pytest.mark.parametrize(("argv", "mode"), [(["speed", "4k"], ["--cases", "4k"]), (["parity"], ["--parity"])])
def test_speed_holds_the_lock_and_gives_speedtest_the_holder(argv: list[str], mode: list[str]) -> None:
    # A benchmark holds the lock (design, DRY building blocks) with its command line in it, and a program it runs with
    # the run's own environment gets SPARK_LLM_LOCK_HELD=<pid> (core.lock), so a spark-llm it starts does not wait
    m = machine()
    serving(m)
    lock = HOME / ".bench.lock"
    seen: list[str] = []

    def record() -> None:
        seen.append(m.files.read_text(lock))

    out = f"{HOME}/speed/flashnext-abl-velogb10-{STAMP}"
    tail = ["--runs", "3", "--out", f"{out}.json"] if argv[0] == "speed" else ["--out", f"{out}-parity.json"]
    m.commands.run_returns([*common(), *mode, *tail], 0, effect=record)
    env = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(HOME), "PATH": "/usr/bin"}

    assert cli.main(argv, env=env, ports=ports_of(m)) == 0
    assert seen == [f"{os.getpid()} spark-llm {' '.join(argv)}\n"]
    assert m.files.read_text(lock) == ""  # emptied before it was let go
    [run] = m.commands.runs
    assert run.env is not None and run.env.as_dict()[HELD_VARIABLE] == str(os.getpid())
    assert m.commands.unused() == []


def test_speed_with_no_wait_fails_at_once_when_the_lock_is_held(capsys: pytest.CaptureFixture[str]) -> None:
    m = machine()
    serving(m)
    m.files.hold_lock(HOME / ".bench.lock", released_on_wait=False)
    env = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(HOME), "PATH": "/usr/bin"}

    assert cli.main(["--no-wait", "speed"], env=env, ports=ports_of(m)) == 1
    assert capsys.readouterr().err == "error: the benchmark lock is held by an unknown process\n"
    assert m.commands.runs == []


def test_no_lock_is_taken_without_a_state_folder() -> None:
    # The lock is taken once the state folder is there (it is never made by the lock: the oracle makes nothing when
    # no model runs)
    m = machine()
    env = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(HOME / "none"), "PATH": "/usr/bin"}

    assert cli.main(["speed"], env=env, ports=ports_of(m)) == 1
    assert not m.files.exists(HOME / "none")


def test_the_lock_is_taken_on_the_state_folder_before_active_is_read(capsys: pytest.CaptureFixture[str]) -> None:
    # Review of Task 21, F4: the decision to lock is made on the state folder (the lock never makes it), not on a first
    # look at .active, so the one read of .active is under the lock and a start cannot write it between two looks: with
    # the folder there and no model running, a held lock is met first
    m = machine()
    m.files.hold_lock(HOME / ".bench.lock", released_on_wait=False)
    env = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(HOME), "PATH": "/usr/bin"}

    assert cli.main(["--no-wait", "speed"], env=env, ports=ports_of(m)) == 1
    assert capsys.readouterr().err == "error: the benchmark lock is held by an unknown process\n"


def test_a_dry_run_takes_no_lock() -> None:
    m = machine(dry_run=True)
    serving(m)
    m.files.hold_lock(HOME / ".bench.lock", released_on_wait=False)
    env = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(HOME), "PATH": "/usr/bin"}

    assert cli.main(["--dry-run", "--no-wait", "speed"], env=env, ports=ports_of(m)) == 0
    assert m.files.locked_by(HOME / ".bench.lock") == "other"


@pytest.mark.parametrize("action", ["speed", "parity"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_the_parity_lock_tolerances_cover_a_real_speed_or_parity_run_only(action: str, dry_run: bool) -> None:
    # bench-lock (the lock file) and lock-held-env (SPARK_LLM_LOCK_HELD in speedtest.py's environment): a real run
    # takes the lock, a dry run does not (Tasks 21-23 add each benchmark's actions)
    case = cases.Case(scenario="bash-server-running", action=action, dry_run=dry_run)
    by_id = {item["id"]: item for item in compare.differences()}

    for name in ("bench-lock", "lock-held-env"):
        assert compare.applies(by_id[name]["tolerates"], case) is not dry_run, name


# ---------------------------------------------------------------- the command line


def test_the_command_line_has_speed_and_parity() -> None:
    parser = cli.build_parser()

    assert parser.parse_args(["speed"]).cases is None
    assert parser.parse_args(["speed", "4k,16k"]).cases == "4k,16k"
    assert parser.parse_args(["parity"]).command == "parity"


def test_parity_takes_no_cases(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["parity", "4k"], env={"HOME": "/home/ada"}) == 2
    assert capsys.readouterr().err == "error: unrecognized arguments: 4k\n"


# ---------------------------------------------------------------- summarize, and the plugin


def test_summarize_tables_the_results_folder() -> None:
    # speedtest.py --table: the markdown table of a folder's result files, which only reads (in a dry run too)
    if PACKAGE_BIN is None:
        pytest.skip("the tests run outside a virtual environment")
    m = machine({"PATH": f"{PACKAGE_BIN}:/usr/bin"}, dry_run=True)
    folder = HOME / "speed"
    for name in ("b-vllm-1.json", "a-vllm-1.json", "a-vllm-1-needle.json", "notes.txt"):
        m.files.add_file(folder / name, "{}")
    table = [
        *(["python3", str(SCRIPT), "--table"]),
        *(str(folder / n) for n in ("a-vllm-1-needle.json", "a-vllm-1.json", "b-vllm-1.json")),
    ]
    m.commands.answer(table, "| label |\n")

    speed(m).summarize(folder)

    [query] = m.commands.queries
    assert (query.argv, query.show_stdout, query.show_stderr) == (table, True, True)
    assert query.env is not None and query.env.as_dict()["PATH"] == "/usr/bin"
    assert m.console.lines[-1].text == "| label |\n"


def test_summarize_needs_results() -> None:
    with pytest.raises(SparkLlmError, match=r"^no speed results \(\*\.json\) in /home/ada/spark-llm/speed$"):
        speed(machine()).summarize(HOME / "speed")


def test_the_speed_plugin_is_a_benchmark_without_setup_or_cleanup() -> None:
    m = machine()
    found = speed(m)

    assert isinstance(found, Benchmark) and found.name == "speed"
    found.setup()
    found.cleanup_containers()
    assert found.cleanup_images() == []
    assert m.commands.calls == [] and m.console.lines == []


def test_speeds_settings_are_the_oracles_defaults() -> None:
    spec = registry().benchmarks["speed"]

    assert [(s.name, s.default, s.keep_empty) for s in spec.env] == [
        ("SPEED_RUNS", "3", False),
        ("SPEED_NEEDLE", "0", False),
    ]


def test_no_model_names_in_benchmark_code() -> None:
    # The thinking switch of a model (thinking_off, 1651) and Cybench's sampling (write_env, 1735-1743) are the model
    # files' (Model.thinking_off, cybench_temperature, cybench_extra), not a plugin's. speedtest.py is the oracle's
    # measuring code, byte for byte; Cybench's patch.py holds the oracle's patch text, which names a model in the
    # comment it writes into Cybench: a name there must be the oracle patch's own.
    from tests.unit.test_cybench_patch_summary import oracle_patch_program

    for path in sorted(PLUGIN.parents[1].rglob("*.py")):
        if path.name == "speedtest.py":
            continue
        found = names_in(path.read_text())
        if path.name == "patch.py" and path.parent.name == "cybench":
            assert found == names_in(oracle_patch_program()) == ["qwen"], path
            continue
        assert found == [], path
