"""The Aider Polyglot benchmark (benchmarks/aider/): `spark-llm aider setup | run [N] | toolchains | stats [DIR]`,
every function of aider-polyglot.sh (checkout, setup, meta, model_settings, load_subset, host_ip, run_dir, bench,
count_results, run, report, toolchains and its argument parser)."""

import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from spark_llm import app, cli
from spark_llm.benchmarks.aider import plugin
from spark_llm.benchmarks.aider.plugin import ERROR, SAY, SCRIPT, SUBSET, Aider
from spark_llm.core.lock import HELD_VARIABLE
from spark_llm.errors import Reported
from spark_llm.ports import Quiet
from tests.fakes.http import HiddenKey
from tests.parity import cases, compare
from tests.unit.machine import HOME, Machine, machine, registry
from tests.unit.test_speed_benchmark import ports_of

ORACLE_DIR = Path(__file__).resolve().parents[1] / "oracle"
WORK = HOME / "aider-bench"
AIDER_DIR = WORK / "aider"
EXERCISES = WORK / "polyglot-benchmark"
AIDER_REPO = "https://github.com/Aider-AI/aider.git"
AIDER_REF = "5dc9490bb35f9729ef2c95d00a19ccd30c26339c"
POLYGLOT_REPO = "https://github.com/Aider-AI/polyglot-benchmark.git"
POLYGLOT_REF = "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f"
IMAGE = "spark-llm-aider-benchmark:5dc9490bb35f"
STAMP = "20260101-000000"  # the fake clock's start, as `date +%Y%m%d-%H%M%S` prints it
KEY = "sk-local-test"
HOSTIP = "192.0.2.10"
ROUTE = ["ip", "-4", "route", "get", "1.1.1.1"]
ROUTED = f"1.1.1.1 via 192.0.2.1 dev enP7s7 src {HOSTIP} uid 1000 \n    cache \n"
ENV = {"HOME": "/home/ada", "SPARK_LLM_HOME": str(HOME), "PATH": "/usr/bin"}
TOOLS = {"docker": "/usr/bin/docker", "git": "/usr/bin/git"}
SERVED = "Qwen3.8-Flash-Next-Uncensored"
STATS = "- dirname: polyglot\n  test_cases: 2\n  model: openai/x\n  pass_rate_1: 50.0\n  versions: 0.86\n"
SUBSET_SHA = "237d52a2c0e199a0d1b408a1a9f251c9f69af8d59d54c703158f9599ce0cd2a6"  # every run.json the Spark holds
AWK_SUM = "{s += $1} END {print s + 0}"


def aider(m: Machine) -> Aider:
    found = app.benchmark(m.ctx, "aider")
    assert isinstance(found, Aider)
    return found


def oracle_subset() -> list[str]:
    names = [line.split("#")[0].strip() for line in (ORACLE_DIR / "aider-subset-60.txt").read_text().splitlines()]
    return [name for name in names if name]


def add_exercises(m: Machine) -> None:
    m.files.add_file(EXERCISES / ".git" / "HEAD", f"{POLYGLOT_REF}\n")
    for name in [*oracle_subset(), "cpp/exercises/practice/clock", "rust/exercises/practice/acronym"]:
        if not m.files.exists(EXERCISES / name):
            m.files.add_file(EXERCISES / name / ".docs" / "instructions.md", "#\n")


def active_json(model: str, engine: str, served: str, bind: str = "0.0.0.0") -> str:
    meta = {"bind": bind, "ctx": "262144", "engine": engine, "model": model, "served": served,
            "started": "2026-12-03T22:00:00+0000"}  # fmt: skip
    return json.dumps(meta, indent=1, sort_keys=True)


def serving(
    model: str = "flashnext-abl",
    engine: str = "velogb10",
    served: str = SERVED,
    bind: str = "0.0.0.0",
    *,
    env: dict[str, str] | None = None,
    meta: str | None = None,
    image: bool = True,
    routed: str = ROUTED,
    up: bool = True,
) -> Machine:
    """A machine with Aider set up (the exercises' checkout, the image unless not `image`) and a model serving:
    .active, .active.json, the key, the route (`routed`; hostname -I answers a blank line), its models list answering
    (unless not `up`), id -u and id -g."""
    m = machine({"PATH": "/usr/bin", **(env or {})}, which=TOOLS)
    add_exercises(m)
    m.commands.answer(["docker", "image", "inspect", IMAGE], "[]\n" if image else "", returncode=0 if image else 1,
                      repeat=True)  # fmt: skip
    m.files.add_file(HOME / ".active", f"{model} {engine} {bind}\n")
    m.files.add_file(HOME / ".active.json", meta if meta is not None else active_json(model, engine, served, bind))
    m.files.add_file(HOME / ".api_key", f"{KEY}\n", mode=0o600)
    m.commands.answer(ROUTE, routed, repeat=True)
    if " src " not in routed:
        m.commands.answer(["hostname", "-I"], "\n", repeat=True)
    m.http.answer("GET", f"http://{HOSTIP}:8000/v1/models", 200 if up else 0, '{"data": []}', key=KEY)
    for flag in ("-u", "-g"):
        m.commands.answer(["id", flag], "1000\n", repeat=True)
    return m


def run_folder(model: str = "flashnext-abl", engine: str = "velogb10", stamp: str = STAMP) -> Path:
    return HOME / "results" / f"aider-{model}-{engine}-{stamp}"


def bench_argv(out: Path, args: list[str], base: str = f"http://{HOSTIP}:8000/v1", *, home: Path = HOME) -> list[str]:
    aider_dir, exercises = home / "aider-bench" / "aider", home / "aider-bench" / "polyglot-benchmark"
    return [
        "docker", "run", "--rm", "--memory=12g", "--memory-swap=12g",
        "-v", f"{aider_dir}:/aider", "-v", f"{exercises}:/benchmarks/polyglot-benchmark:ro", "-v", f"{out}:/out",
        "-e", "OPENAI_API_KEY", "-e", f"OPENAI_API_BASE={base}", "-e", "AIDER_DOCKER=1",
        "-e", "AIDER_BENCHMARK_DIR=/benchmarks", "-e", "HOST_UID=1000", "-e", "HOST_GID=1000",
        IMAGE, "bash", "-c",
        'rc=0; ./benchmark/benchmark.py "$@" || rc=$?; chown -R "$HOST_UID:$HOST_GID" /out; exit $rc',
        "bench", "/out/polyglot", *args,
    ]  # fmt: skip


def run_args(served: str = SERVED, *selection: str, fmt: str = "diff", threads: str = "1", tries: str = "2"):
    return ["--model", f"openai/{served}", "--edit-format", fmt, "--threads", threads, "--tries", tries,
            "--read-model-settings", "/out/model-settings.yml", "--exercises-dir", "polyglot-benchmark",
            *selection]  # fmt: skip


def stats_argv(out: Path, *, home: Path = HOME) -> list[str]:
    return ["docker", "run", "--rm", "-v", f"{home}/aider-bench/aider:/aider", "-v", f"{out}:/out:ro", "-e",
            "AIDER_DOCKER=1", "-e", "AIDER_BENCHMARK_DIR=/out", IMAGE, "./benchmark/benchmark.py", "--stats",
            "/out/polyglot"]  # fmt: skip


def results(m: Machine, out: Path, *names: str) -> None:
    for name in names:
        m.files.add_file(
            out / "polyglot" / name / ".aider.results.json", json.dumps({"testcase": name.rsplit("/")[-1]})
        )


def script_report(m: Machine, out: Path, *, total: str = "0\n", matched: str = "  test_cases: 2\n") -> None:
    """What report asks once the run folder has its polyglot folder: the stats container, grep, awk."""
    m.commands.run_returns(stats_argv(out), 0, stdout=STATS)
    m.commands.answer(["grep", "-a", "-E", plugin.STATS_LINES, f"{out}/stats.txt"], matched,
                      returncode=0 if matched else 1)  # fmt: skip
    m.commands.answer(["awk", AWK_SUM, f"{out}/elapsed_s"], total)


def script_count(m: Machine, out: Path, found: int) -> None:
    m.commands.answer(["find", f"{out}/polyglot", "-name", ".aider.results.json"], "x\n" * found)


def script_run(m: Machine, out: Path, args: list[str], *, status: int = 0, count: int | None = None) -> None:
    """A run of the benchmark container that leaves two results, then its report, then (`count`) what count_results
    finds for the done check of a run of every exercise."""
    names = ["cpp/exercises/practice/clock", "rust/exercises/practice/acronym"]
    m.commands.run_returns(bench_argv(out, args), status, stdout="fnames: x\n  pass_rate_1: 50.0\nnoise\n",
                           effect=lambda: results(m, out, *names))  # fmt: skip
    script_report(m, out)
    if count is not None:
        script_count(m, out, count)


# ---------------------------------------------------------------- setup


def setup_machine(*, cloned: bool = False, image: bool = False) -> Machine:
    m = machine({"PATH": "/usr/bin"}, which=TOOLS)
    for repo, folder, ref in ((AIDER_REPO, AIDER_DIR, AIDER_REF), (POLYGLOT_REPO, EXERCISES, POLYGLOT_REF)):
        head = ["git", "-C", str(folder), "rev-parse", "HEAD"]
        if cloned:
            m.files.add_file(folder / ".git" / "HEAD", f"{ref}\n")
            m.commands.answer(head, f"{ref}\n", repeat=True)
        else:
            m.commands.answer(head, "1111111111111111111111111111111111111111\n")
            m.commands.answer(head, f"{ref}\n")
            m.commands.run_returns(["git", "clone", "-q", repo, str(folder)], 0,
                                   effect=lambda f=folder: m.files.add_dir(f / ".git"))  # fmt: skip
        m.commands.answer(["git", "-C", str(folder), "status", "--porcelain"], "")
    inspect = ["docker", "image", "inspect", IMAGE]
    m.commands.answer(inspect, "[]\n" if image else "", returncode=0 if image else 1)
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:" + "ab" * 32 + "\n")
    return m


def test_setup_clones_both_at_their_pins_and_builds_the_image() -> None:
    m = setup_machine()

    aider(m).setup()

    build = ["docker", "build", "--file", "benchmark/Dockerfile", "-t", IMAGE, "."]
    assert [(run.argv, run.cwd, run.log, run.quiet) for run in m.commands.runs] == [
        (["git", "clone", "-q", AIDER_REPO, str(AIDER_DIR)], None, None, Quiet.NONE),
        (["git", "-C", str(AIDER_DIR), "fetch", "-q", "origin", AIDER_REF], None, None, Quiet.STDERR),
        (["git", "-C", str(AIDER_DIR), "-c", "advice.detachedHead=false", "checkout", "-q", "--force", AIDER_REF],
         None, None, Quiet.NONE),
        (["git", "clone", "-q", POLYGLOT_REPO, str(EXERCISES)], None, None, Quiet.NONE),
        (["git", "-C", str(EXERCISES), "fetch", "-q", "origin", POLYGLOT_REF], None, None, Quiet.STDERR),
        (["git", "-C", str(EXERCISES), "-c", "advice.detachedHead=false", "checkout", "-q", "--force", POLYGLOT_REF],
         None, None, Quiet.NONE),
        (build, AIDER_DIR, HOME / "logs" / "aider-image-build.log", Quiet.NONE),
    ]  # fmt: skip
    assert m.console.texts("info") == [
        f"{SAY}Aider at {AIDER_REF}",
        f"{SAY}Polyglot exercises at {POLYGLOT_REF}",
        f"{SAY}Building {IMAGE} from Aider's benchmark/Dockerfile (10-20 minutes)",
        f"{SAY}Image built (sha256:abababababab)",
    ]
    # rev-parse and status leave their stderr on the terminal (no 2>/dev/null)
    assert all(q.show_stderr for q in m.commands.queries if q.argv[0] == "git")


def test_setup_keeps_checkouts_at_their_pins_and_a_built_image() -> None:
    m = setup_machine(cloned=True, image=True)

    aider(m).setup()

    assert m.commands.runs == []
    assert m.console.texts("info")[-1] == f"{SAY}Image {IMAGE} already built"


def test_setup_fetches_everything_when_the_commit_alone_cannot_be_fetched() -> None:
    # `git fetch -q origin <ref> 2>/dev/null || git fetch -q origin`
    m = setup_machine()
    m.commands.run_returns(["git", "-C", str(AIDER_DIR), "fetch", "-q", "origin", AIDER_REF], 1)

    aider(m).setup()

    assert ["git", "-C", str(AIDER_DIR), "fetch", "-q", "origin"] in [run.argv for run in m.commands.runs]


@pytest.mark.parametrize("problem", ["off-pin", "changes"])
def test_setup_refuses_a_checkout_that_is_not_the_pinned_code(problem: str) -> None:
    m = machine({"PATH": "/usr/bin"}, which=TOOLS)
    m.files.add_dir(AIDER_DIR / ".git")
    head = ["git", "-C", str(AIDER_DIR), "rev-parse", "HEAD"]
    m.commands.answer(head, f"{'2' * 40 if problem == 'off-pin' else AIDER_REF}\n", repeat=True)
    m.commands.answer(["git", "-C", str(AIDER_DIR), "status", "--porcelain"], " M benchmark/benchmark.py\n")

    with pytest.raises(Reported) as failed:
        aider(m).setup()

    assert failed.value.exit_code == 1  # the message is already shown
    expected = f"{AIDER_DIR} is not at {AIDER_REF}" if problem == "off-pin" else (
        f"{AIDER_DIR} has local changes; the pinned code must run as is"
    )  # fmt: skip
    assert m.console.texts("warn") == [f"{ERROR}{expected}"]


def test_a_failed_build_shows_the_end_of_its_log() -> None:
    m = setup_machine(cloned=True)
    log = HOME / "logs" / "aider-image-build.log"
    build = ["docker", "build", "--file", "benchmark/Dockerfile", "-t", IMAGE, "."]
    m.commands.run_returns(build, 1, cwd=AIDER_DIR, stdout="step 1\nfailed\n")
    m.commands.answer(["tail", "-25", str(log)], "")

    with pytest.raises(Reported):
        aider(m).setup()

    [tail] = [q for q in m.commands.queries if q.argv[0] == "tail"]
    assert (tail.show_stdout, tail.show_stderr) == (True, True)
    assert m.console.texts("warn") == [f"{ERROR}image build failed: see {log}"]


def test_setup_needs_docker() -> None:
    m = machine({"PATH": "/usr/bin"}, which={"git": "/usr/bin/git"})

    with pytest.raises(Reported):
        aider(m).setup()

    assert m.console.texts("warn") == [f"{ERROR}docker is not installed"]
    assert not m.files.exists(WORK)


def test_setup_holds_the_lock_once_the_state_folder_is_there() -> None:
    # `mkdir -p "$WORK"` makes the state folder; the lock is taken after it, and the build gets its holder
    m = setup_machine(cloned=True)
    m.files.delete_tree(HOME)
    m.files.add_file(AIDER_DIR / ".git" / "HEAD", f"{AIDER_REF}\n")
    m.files.add_file(EXERCISES / ".git" / "HEAD", f"{POLYGLOT_REF}\n")
    seen: list[str] = []
    build = ["docker", "build", "--file", "benchmark/Dockerfile", "-t", IMAGE, "."]
    m.commands.run_returns(build, 0, cwd=AIDER_DIR, effect=lambda: seen.append(m.files.read_text(HOME / ".bench.lock")))

    assert cli.main(["aider", "setup"], env=ENV, ports=ports_of(m)) == 0

    assert seen == [f"{os.getpid()} spark-llm aider setup\n"]
    assert m.files.read_text(HOME / ".bench.lock") == ""
    [run] = m.commands.runs
    assert run.env is not None and run.env.as_dict()[HELD_VARIABLE] == str(os.getpid())


# ---------------------------------------------------------------- run


def test_run_runs_the_benchmark_container_with_the_oracles_arguments() -> None:
    m = serving()
    out = run_folder()
    script_run(m, out, run_args(SERVED, "--num-tests", "2"))

    assert aider(m).run(["2"]) == out

    [bench] = [run for run in m.commands.runs if run.argv[:3] == ["docker", "run", "--rm"] and "bench" in run.argv]
    assert (bench.log, bench.append, bench.check, bench.cwd) == (out / "benchmark.log", True, False, None)
    assert bench.show_matching is plugin.PROGRESS
    assert bench.env is not None
    env = bench.env.as_dict()
    keyed = env["OPENAI_API_KEY"] == KEY  # a bool first: never a key in a failure's output
    assert keyed and env["API_BASE"] == f"http://{HOSTIP}:8000/v1"  # as the oracle's
    assert m.files.read_text(out / "elapsed_s") == "0\n"
    assert m.files.mode(out / "model-settings.yml") == 0o600  # mktemp's mode, which mv keeps
    assert m.files.read_text(out / "model-settings.yml").startswith(f"- name: openai/{SERVED}\n  edit_format: diff\n")
    record = json.loads(m.files.read_text(out / "run.json"))
    assert list(record) == ["model", "engine", "served", "aider_ref", "polyglot_ref", "settings", "started", "server"]
    assert record["settings"] == {
        "edit_format": "diff", "keywords": None, "languages": None, "max_tokens": 32768, "num_tests": 2,
        "reasoning_effort": None, "subset": None, "subset_sha256": None, "thinking": "on", "tries": 2,
    }  # fmt: skip
    assert record["server"] == json.loads(m.files.read_text(HOME / ".active.json"))
    assert m.console.texts("info") == [
        f"{SAY}Aider Polyglot: flashnext-abl (velogb10) as openai/{SERVED}, edit format diff, thinking on, 2 tries, "
        f"1 thread(s) -> {out} (0 exercises already done)",
        "  total_wall_time: 0h 00m (0 s over all sessions)",
    ]
    assert m.console.texts("out")[:1] == ["fnames: x\n  pass_rate_1: 50.0\n"]  # the progress lines
    assert m.files.read_text(out / "total_time.txt") == "  total_wall_time: 0h 00m (0 s over all sessions)\n"
    assert not m.files.exists(out / ".done")  # N exercises: never done
    assert m.commands.unused() == [] and m.http.unused() == []


def test_run_reads_the_active_json_a_real_start_wrote(tmp_path: Path) -> None:
    # Carry-forward (Task 21's part done): .active.json as ActiveState.write writes it from a real engine's run_config,
    # at the end of a real start, is what the Aider runner reads: the model, engine and served name, the bind (this
    # start's is 127.0.0.1, which the benchmark container cannot reach), and the whole of it into run.json
    from tests.unit.test_engine_llamacpp import real_start_machine

    m, key, _ = real_start_machine(tmp_path)
    app.lifecycle(m.ctx).start("cybertiel", "llamacpp")
    base = tmp_path / "spark-llm"
    written = m.files.read_text(base / ".active.json")
    m.files.add_file(base / "aider-bench" / "polyglot-benchmark" / ".git" / "HEAD", f"{POLYGLOT_REF}\n")
    m.commands.answer(["docker", "image", "inspect", IMAGE], "[]\n", repeat=True)

    with pytest.raises(Reported):
        aider(m).run(["1"])
    assert m.console.texts("warn")[-1] == (
        f"{ERROR}the model listens on 127.0.0.1 only, which the benchmark container cannot reach: start it with "
        "BIND=0.0.0.0"
    )

    # the same file, served on every interface
    m.files.write_text(base / ".active.json", written.replace('"bind": "127.0.0.1"', '"bind": "0.0.0.0"'))
    m.commands.answer(ROUTE, ROUTED)
    m.http.answer("GET", f"http://{HOSTIP}:8000/v1/models", 200, "{}", key=key)
    for flag in ("-u", "-g"):
        m.commands.answer(["id", flag], "1000\n")
    out = base / "results" / f"aider-cybertiel-llamacpp-{STAMP}"
    argv = bench_argv(out, run_args("CyberTiel", "--num-tests", "1"), home=base)
    m.commands.run_returns(argv, 0, effect=lambda: results(m, out, "a/b"))
    m.commands.run_returns(stats_argv(out, home=base), 0)
    m.commands.answer(["grep", "-a", "-E", plugin.STATS_LINES, f"{out}/stats.txt"], "", returncode=1)
    m.commands.answer(["tail", "-20", f"{out}/stats.txt"], "")
    m.commands.answer(["awk", AWK_SUM, f"{out}/elapsed_s"], "0\n")

    assert aider(m).run(["1"]) == out

    record = json.loads(m.files.read_text(out / "run.json"))
    assert (record["model"], record["engine"], record["served"]) == ("cybertiel", "llamacpp", "CyberTiel")
    assert record["server"] == json.loads(m.files.read_text(base / ".active.json"))
    assert record["server"]["image_id"] == "sha256:feed"  # a key only the engine's run config writes
    assert "top_k: 40" in m.files.read_text(out / "model-settings.yml")  # its own model's sampling


def test_subset_bare_name_resolves(tmp_path: Path) -> None:
    # AIDER_SUBSET resolves as given (here, the run's folder), then beside the wrapper (the checkout's
    # aider-polyglot.sh), then by its bare name in the package; the run records the same subset and subset_sha256
    for where in ("given", "beside", "package"):
        m = serving(env={"AIDER_SUBSET": "aider-subset-60.txt", "AIDER_EFFORT": "medium"})
        text = (ORACLE_DIR / "aider-subset-60.txt").read_text()
        if where == "given":
            m.files.add_file(Path(m.ctx.settings.folder() or "/") / "aider-subset-60.txt", text)
        elif where == "beside":
            m.files.add_file(SCRIPT, "#!/bin/bash\n")
            m.files.add_file(SCRIPT.parent / "aider-subset-60.txt", text)
        else:
            m.files.add_file(SUBSET, SUBSET.read_bytes())

        found = aider(m).load_subset("aider-subset-60.txt")

        assert (found.name, found.sha256, found.exercises) == ("aider-subset-60.txt", SUBSET_SHA, oracle_subset())


def test_a_subset_that_names_no_exercise_or_one_twice_is_refused() -> None:
    m = serving()
    m.files.add_file(SUBSET, b"# header\npython/exercises/practice/bowling  # ok\nbowling\n  \nnope\nbowling\n")

    with pytest.raises(Reported):
        aider(m).load_subset("aider-subset-60.txt")

    assert m.console.texts("info") == [
        "  bowling: matches ['python/exercises/practice/bowling']",
        "  nope: matches no exercise",
        "  bowling: matches ['python/exercises/practice/bowling']",
        "  bowling: listed twice",
    ]
    assert m.console.texts("warn") == [f"{ERROR}AIDER_SUBSET: {SUBSET} does not match the pinned exercises (see above)"]


def test_a_subset_that_is_nowhere_is_refused() -> None:
    m = serving()

    with pytest.raises(Reported):
        aider(m).load_subset("nowhere.txt")

    assert m.console.texts("warn") == [f"{ERROR}AIDER_SUBSET: no file 'nowhere.txt' (here or in {SUBSET.parent})"]


def settings_of(**changed: object) -> dict[str, object]:
    base: dict[str, object] = {
        "edit_format": "diff", "keywords": None, "languages": None, "max_tokens": 32768, "num_tests": None,
        "reasoning_effort": None, "subset": None, "subset_sha256": None, "thinking": "on", "tries": 2,
    }  # fmt: skip
    return {**base, **changed}


def oracle_heredoc(lines: list[str], first: str, last: str) -> list[str]:
    """The oracle's lines from the one that starts with `first` to the next that is `last`."""
    start = next(i for i, line in enumerate(lines) if line.startswith(first))
    return lines[start : lines.index(last, start) + 1]


def bash_run_json(tmp_path: Path, model: str, engine: str, served: str, env: dict[str, str] | None = None) -> str:
    """run.json as the oracle itself writes it (review of Task 23, F6): its run's two python3 heredocs, run by bash on
    its own definitions, SETTINGS (aider-polyglot.sh 224-231) from the run's settings in `env` (AIDER_* as the oracle
    reads them; SF, SS and N for the SUBSET_FILE and SUBSET_SHA load_subset sets and the run's argument), then run.json
    (236-242), its `server` the .active.json of `active_json`."""
    import subprocess

    text = (ORACLE_DIR / "aider-polyglot.sh").read_text()
    lines = text.splitlines()
    settings = oracle_heredoc(lines, '  SETTINGS=$(python3 - "$THINKING"', ")")
    record = oracle_heredoc(lines, '    python3 - "$d/run.json" "$ACTIVE_META"', "PY")
    home, out = tmp_path / "oracle-home", tmp_path / "oracle-run"
    out.mkdir(parents=True)
    (home).mkdir()
    (home / ".active.json").write_text(active_json(model, engine, served))
    body = ["n=$N; m=$M; e=$E; served=$S; d=$D; SUBSET_FILE=$SF; SUBSET_SHA=$SS", *settings, *record]
    script = tmp_path / "aider-polyglot.sh"
    script.write_text(text[: text.rindex('\ncase "${1:-}" in\n')] + "\n" + "\n".join(body) + "\n")
    given = {"N": "", "SF": "", "SS": "", **(env or {})}
    subprocess.run(["bash", str(script)], env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "SPARK_LLM_HOME":
                   str(home), "M": model, "E": engine, "S": served, "D": str(out), **given}, check=True,
                   capture_output=True, timeout=30)  # fmt: skip
    return (out / "run.json").read_text()


def test_resume_picks_latest_unfinished_run(tmp_path: Path) -> None:
    # run_dir: the latest run folder of the model and engine (timestamped names: glob order is age order) that is not
    # done, has a run.json, and was made with the same served name and settings; each run.json the oracle's own
    m = serving()
    ours = settings_of()
    written = bash_run_json(tmp_path / "ours", "flashnext-abl", "velogb10", SERVED)
    other = bash_run_json(tmp_path / "other", "flashnext-abl", "velogb10", SERVED, {"AIDER_TRIES": "1"})
    folders = {
        "20251201-000000": (written, False),  # older, unfinished, same settings
        "20251202-000000": (written, False),  # the one to continue
        "20251203-000000": (written, True),  # done
        "20251204-000000": (other, False),  # other settings
    }
    for stamp, (record, done) in folders.items():
        folder = run_folder(stamp=stamp)
        m.files.add_file(folder / "run.json", record)
        if done:
            m.files.add_file(folder / ".done", "")
    m.files.add_file(run_folder(stamp="20251205-000000") / "run.json", "")  # empty: skipped
    m.files.add_file(run_folder(engine="velogb10-x", stamp="20251206-000000") / "run.json", "{}")  # another glob

    assert aider(m).run_dir("flashnext-abl", "velogb10", SERVED, ours) == run_folder(stamp="20251202-000000")
    assert aider(m).run_dir("flashnext-abl", "velogb10", "Other", ours) == run_folder()  # other served name: new

    fresh = serving(env={"AIDER_NEW": "1"})
    fresh.files.add_file(run_folder(stamp="20251202-000000") / "run.json", written)
    assert aider(fresh).run_dir("flashnext-abl", "velogb10", SERVED, ours) == run_folder()
    assert json.loads(other)["settings"] == settings_of(tries=1)  # the oracle's SETTINGS for AIDER_TRIES=1


def test_resumes_unfinished_bash_run_folder(tmp_path: Path) -> None:
    # A copy of a run the Bash script started and did not finish: the package continues it (design, Verification:
    # "it continues a copy of an unfinished Bash run folder") with the same settings, keeps its run.json, replaces its
    # model settings, appends to its log and its elapsed time, and counts what is already done
    env = {"AIDER_SUBSET": "aider-subset-60.txt", "AIDER_EFFORT": "medium"}
    m = serving(env=env)
    m.files.add_file(SCRIPT, "#!/bin/bash\n")
    m.files.add_file(SCRIPT.parent / "aider-subset-60.txt", (ORACLE_DIR / "aider-subset-60.txt").read_text())
    folder = run_folder(stamp="20261128-192050")
    # run.json as the oracle wrote it for this run: its SETTINGS from the same environment, with load_subset's name
    # and SHA-256 of the same file
    written = bash_run_json(tmp_path, "flashnext-abl", "velogb10", SERVED,
                            {**env, "SF": "aider-subset-60.txt", "SS": SUBSET_SHA})  # fmt: skip
    assert json.loads(written)["settings"] == settings_of(
        subset="aider-subset-60.txt", subset_sha256=SUBSET_SHA, reasoning_effort="medium"
    )
    m.files.add_file(folder / "run.json", written)
    m.files.add_file(folder / "model-settings.yml", "- name: old\n", mode=0o664)
    m.files.add_file(folder / "elapsed_s", "1880\n")
    m.files.add_file(folder / "benchmark.log", "the first session\n")
    results(m, folder, "java/exercises/practice/house")
    keywords = ",".join(oracle_subset())
    m.commands.run_returns(bench_argv(folder, run_args(SERVED, "--keywords", keywords)), 0, stdout="fnames: y\n",
                           effect=lambda: results(m, folder, "python/exercises/practice/wordy"))  # fmt: skip
    script_report(m, folder, total="1880\n")
    m.commands.answer(["find", f"{folder}/polyglot", "-name", ".aider.results.json"], "a\n")
    script_count(m, folder, 2)

    assert aider(m).run([]) == folder

    assert m.files.read_text(folder / "run.json") == written
    assert m.files.mode(folder / "model-settings.yml") == 0o600
    assert 'reasoning_effort: "medium"' in m.files.read_text(folder / "model-settings.yml")
    assert m.files.read_text(folder / "elapsed_s") == "1880\n0\n"
    assert m.files.read_text(folder / "benchmark.log") == "the first session\nfnames: y\n"
    assert f"-> {folder} (1 exercises already done)" in m.console.texts("info")[0]
    assert "subset aider-subset-60.txt (60 exercises), " in m.console.texts("info")[0]
    assert not m.files.exists(folder / ".done")  # 2 of 60


def test_a_whole_run_is_marked_done() -> None:
    m = serving()
    out = run_folder()
    m.commands.run_returns(bench_argv(out, run_args()), 0, effect=lambda: results(m, out, "a/b"))
    script_report(m, out)
    script_count(m, out, 225)

    aider(m).run([])

    assert m.files.read_text(out / ".done") == ""


def test_effort_requires_thinking_on() -> None:
    m = serving(env={"AIDER_THINKING": "off", "AIDER_EFFORT": "medium"})

    with pytest.raises(Reported) as failed:
        aider(m).run(["2"])

    assert failed.value.exit_code == 1  # the message is already shown
    assert m.console.texts("warn") == [f"{ERROR}AIDER_EFFORT sets the effort of thinking: it needs AIDER_THINKING=on"]
    assert not m.files.exists(HOME / "results") and m.commands.runs == []


def test_a_failing_benchmark_ends_with_its_status_after_the_report() -> None:
    m = serving()
    out = run_folder()
    script_run(m, out, run_args(SERVED, "--num-tests", "2"), status=3)

    with pytest.raises(Reported) as failed:
        aider(m).run(["2"])

    assert failed.value.exit_code == 1
    assert m.console.texts("warn") == [
        f"{ERROR}benchmark.py exited with 3 (see {out}/benchmark.log); run --run again to continue"
    ]
    assert m.console.texts("info")[-1].startswith("  total_wall_time:")  # the report came first


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("no-active", "no model is running: start one with spark-llm.sh --start"),
        ("no-image", f"run {SCRIPT} --setup first"),
        ("bad-n", "--run takes a number of exercises, not '0'"),
        ("no-served", f"{HOME}/.active.json does not name the model, engine and served name"),
        ("loopback", "the model listens on 127.0.0.1 only, which the benchmark container cannot reach: start it with "
                     "BIND=0.0.0.0"),
        ("no-address", "cannot tell this host's LAN address"),
        ("down", f"the model server does not answer at http://{HOSTIP}:8000/v1"),
        ("subset-and-n", "AIDER_SUBSET already chooses the exercises: drop AIDER_KEYWORDS, AIDER_LANGUAGES and N"),
        # the checkout's aider-polyglot.sh is the wrapper, which has no model_settings: the model file's table, where
        # the settings live (differences.toml, aider-model-settings-message; review of Task 27, F2)
        ("no-settings",
         "no Aider sampling settings for 'deepseek41': add them to its model file's [models.aider] table"),
    ],
)  # fmt: skip
def test_run_refusals_are_the_oracles(change: str, message: str) -> None:
    model, engine, served, bind, env, n = "flashnext-abl", "velogb10", SERVED, "0.0.0.0", {}, "2"
    if change == "loopback":
        bind = "127.0.0.1"
    elif change == "subset-and-n":
        env = {"AIDER_SUBSET": "aider-subset-60.txt"}
    elif change == "no-settings":
        model, engine, served = "deepseek41", "strata", "DeepSeek-V4.1-Flash-1017"
    elif change == "bad-n":
        n = "0"
    meta = active_json(model, engine, "" if change == "no-served" else served, bind)
    m = serving(model, engine, served, bind, env=env, meta=meta, image=change != "no-image",
                routed="1.1.1.1 dev lo\n" if change == "no-address" else ROUTED, up=change != "down")  # fmt: skip
    m.files.add_file(SCRIPT, "#!/bin/bash\n")
    if change == "no-active":
        m.files.remove(HOME / ".active.json")

    with pytest.raises(Reported) as failed:
        aider(m).run([n])

    assert failed.value.exit_code == 1  # the message is already shown
    assert m.console.texts("warn") == [f"{ERROR}{message}"]
    assert not m.files.exists(HOME / "results")


def test_a_bad_active_json_ends_the_run_with_pythons_last_line() -> None:
    m = serving(meta="[1, 2]")

    with pytest.raises(Reported) as failed:
        aider(m).run(["2"])

    assert failed.value.exit_code == 1
    assert m.console.texts("warn") == ["AttributeError: 'list' object has no attribute 'get'"]


def test_run_holds_the_lock_and_gives_children_the_holder() -> None:
    m = serving()
    out = run_folder()
    seen: list[str] = []
    m.commands.run_returns(bench_argv(out, run_args(SERVED, "--num-tests", "1")), 0,
                           effect=lambda: (seen.append(m.files.read_text(HOME / ".bench.lock")),
                                           results(m, out, "a/b")))  # fmt: skip
    script_report(m, out)

    assert cli.main(["aider", "run", "1"], env=ENV, ports=ports_of(m)) == 0

    assert seen == [f"{os.getpid()} spark-llm aider run 1\n"]
    assert m.files.read_text(HOME / ".bench.lock") == ""
    for run in m.commands.runs:  # every child, the container's docker included
        assert run.env is not None and run.env.as_dict()[HELD_VARIABLE] == str(os.getpid()), run.argv


def test_the_lock_never_makes_the_state_folder() -> None:
    m = machine({"PATH": "/usr/bin"}, which=TOOLS)
    m.files.delete_tree(HOME)

    assert cli.main(["aider", "run"], env=ENV, ports=ports_of(m)) == 1
    assert not m.files.exists(HOME)


def test_the_key_never_reaches_an_argv() -> None:
    m = serving()
    script_run(m, run_folder(), run_args(SERVED, "--num-tests", "2"))

    aider(m).run(["2"])

    in_argv = any(KEY in " ".join(c.argv) for c in m.commands.calls if hasattr(c, "argv"))
    in_record = KEY in m.files.read_text(run_folder() / "run.json")
    assert not in_argv and not in_record


def test_a_dry_run_shows_the_container_and_writes_nothing() -> None:
    m = serving()
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"dry_run": True}))

    assert cli.main(["--dry-run", "aider", "run", "2"], env=ENV, ports=ports_of(m)) == 0

    out = run_folder()
    assert m.commands.runs == []
    assert m.console.texts("info")[-1] == "+ " + " ".join(bench_argv(out, run_args(SERVED, "--num-tests", "2"))) + (
        f" >> {out}/benchmark.log"
    )  # fmt: skip
    assert not m.files.exists(HOME / "results")


def test_a_dry_run_reads_the_key_and_sends_it_only_in_the_runs_check_of_the_model_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # As docs/security.md says: under --dry-run, the run reads the key file and sends the key, as a header, in its one
    # request, the model server's /models (as a real run does); the toolchain check reads it too and sends it nowhere.
    # Neither prints or changes it: the preview gives docker `-e OPENAI_API_KEY` with no value.
    m = serving()
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"dry_run": True}))
    reads: list[Path] = []
    read_bytes = m.files.read_bytes
    monkeypatch.setattr(m.files, "read_bytes", lambda path: reads.append(path) or read_bytes(path))
    key_reads: dict[str, int] = {}

    for command in (["aider", "run", "2"], ["aider", "toolchains"]):
        assert cli.main(["--dry-run", *command], env=ENV, ports=ports_of(m)) == 0
        key_reads[command[1]] = reads.count(HOME / ".api_key") - sum(key_reads.values())

    assert key_reads == {"run": 1, "toolchains": 1}
    sent = [(request.method, request.url, request.key) for request in m.http.requests]  # keys held as HiddenKey
    want = [("GET", f"http://{HOSTIP}:8000/v1/models", HiddenKey(KEY))]
    assert sent == want
    assert m.commands.runs == []
    printed = any(KEY in line.text for line in m.console.lines)
    unchanged = m.files.read_text(HOME / ".api_key") == f"{KEY}\n"
    assert not printed and unchanged
    assert sum("-e OPENAI_API_KEY -e" in line.text for line in m.console.lines) == 2  # the run's and the check's


# ---------------------------------------------------------------- toolchains


TOOLCHAINS = ("cpp/exercises/practice/clock,go/exercises/practice/wordy,java/exercises/practice/house,"
              "javascript/exercises/practice/triangle,python/exercises/practice/phone-number,"
              "rust/exercises/practice/acronym")  # fmt: skip


def test_toolchains_runs_every_language_once_without_a_model() -> None:
    m = serving()
    out = HOME / "results" / f"aider-toolchains-{STAMP}"
    args = ["--model", "none", "--no-aider", "--tries", "1", "--threads", "1", "--exercises-dir",
            "polyglot-benchmark", "--keywords", TOOLCHAINS]  # fmt: skip
    clock = out / "polyglot/cpp/exercises/practice/clock"
    acronym = out / "polyglot/rust/exercises/practice/acronym"

    def ran() -> None:
        m.files.add_file(clock / ".aider.results.json", '{"testcase": "clock", "tests_outcomes": [false]}')
        m.files.add_file(acronym / ".aider.results.json", '{"testcase": "acronym", "tests_outcomes": [true]}')
        m.files.add_file(acronym / ".aider.chat.history.md", "x\n```\nrunning 1 test\n\ntest a ... ok\n```\n")

    m.commands.run_returns(bench_argv(out, args, "http://127.0.0.1:8000/v1"), 1,
                           stdout="Traceback (most recent call)\n",
                           effect=ran)  # fmt: skip
    m.commands.answer(["find", f"{out}/polyglot", "-name", ".aider.results.json"],
                      f"{acronym}/.aider.results.json\n{clock}/.aider.results.json\n")  # fmt: skip
    m.commands.answer(
        ["grep", "-a", "-E", plugin.TOOLCHAIN_ERRORS, f"{out}/benchmark.log"], "Traceback (most recent call)\n"
    )

    assert aider(m).toolchains() == out

    [bench] = m.commands.runs
    assert (bench.log, bench.append, bench.check, bench.show_matching) == (out / "benchmark.log", False, False, None)
    assert bench.env is not None and "API_BASE" not in bench.env.as_dict()
    assert m.console.texts("info") == [
        f"{SAY}Toolchain check (no model; the stub solutions are expected to FAIL their tests) -> {out}",
        "  clock          tests ran, outcome [False] | ",
        "  acronym        tests ran, outcome [True] | running 1 test / test a ... ok",
        f"  2 of 6 languages produced a test result (a missing toolchain crashes the run instead: see "
        f"{out}/benchmark.log)",
        "Traceback (most recent call)",
    ]  # fmt: skip


def test_toolchains_needs_the_image() -> None:
    m = machine({"PATH": "/usr/bin"}, which=TOOLS)
    m.files.add_file(SCRIPT, "#!/bin/bash\n")
    m.commands.answer(["docker", "image", "inspect", IMAGE], "", returncode=1)

    with pytest.raises(Reported):
        aider(m).toolchains()

    assert m.console.texts("warn") == [f"{ERROR}run {SCRIPT} --setup first"]


# ---------------------------------------------------------------- stats


def test_stats_reports_the_given_run_and_its_total_time() -> None:
    m = machine({"PATH": "/usr/bin"}, which=TOOLS)
    out = run_folder(stamp="20261201-120000")
    results(m, out, "python/exercises/practice/bowling")
    script_report(m, out, total="5400\n")

    aider(m).stats(str(out))

    assert [run.log for run in m.commands.runs] == [out / "stats.txt"]
    assert m.console.texts("info") == ["  total_wall_time: 1h 30m (5400 s over all sessions)"]
    assert m.files.read_text(out / "total_time.txt") == "  total_wall_time: 1h 30m (5400 s over all sessions)\n"
    [grep] = [q for q in m.commands.queries if q.argv[0] == "grep"]
    assert (grep.show_stdout, grep.show_stderr) == (True, True)


def test_stats_shows_the_end_of_a_report_it_cannot_read_and_a_missing_time_as_zero() -> None:
    # `grep ... "$d/stats.txt" || tail -20 "$d/stats.txt"`, and `$(awk ... 2>/dev/null || echo 0)`
    m = machine({"PATH": "/usr/bin"}, which=TOOLS)
    out = run_folder()
    results(m, out, "a/b")
    m.commands.run_returns(stats_argv(out), 1, stdout="Traceback\n")
    m.commands.answer(["grep", "-a", "-E", plugin.STATS_LINES, f"{out}/stats.txt"], "", returncode=1)
    m.commands.answer(["tail", "-20", f"{out}/stats.txt"], "Traceback\n")
    m.commands.answer(["awk", AWK_SUM, f"{out}/elapsed_s"], "", returncode=2)

    aider(m).stats(str(out))

    assert [q.argv[0] for q in m.commands.queries] == ["grep", "tail", "awk"]
    [tail] = [q for q in m.commands.queries if q.argv[0] == "tail"]
    assert (tail.show_stdout, tail.show_stderr) == (True, True)
    [awk] = [q for q in m.commands.queries if q.argv[0] == "awk"]
    assert (awk.show_stdout, awk.show_stderr) == (False, False)  # 2>/dev/null
    assert m.console.texts("info") == ["  total_wall_time: 0h 00m (0 s over all sessions)"]


def test_stats_without_a_folder_reports_the_latest_started_run() -> None:
    # `for r in "$BASE/results/aider-"*/run.json; do ... [ "$r" -nt "${d:-/nonexistent}/run.json" ] && d=...`: the run
    # whose run.json is newest, any model (a toolchain check has none), ties keeping the first in glob order
    m = machine({"PATH": "/usr/bin"}, which=TOOLS)
    newest = run_folder("inkling2mini-heretic", "sglang", "20251101-000000")
    for folder, mtime in ((run_folder(stamp="20261128-115909"), 100.0), (newest, 300.0),
                          (run_folder("qwen27b", "vllm", "20261129-000000"), 300.0)):  # fmt: skip
        m.files.add_file(folder / "run.json", "{}", mtime=mtime)
        results(m, folder, "a/b")
    m.files.add_dir(HOME / "results" / "aider-toolchains-20261201-000000" / "polyglot")
    script_report(m, newest)

    aider(m).stats("")

    assert [run.argv for run in m.commands.runs] == [stats_argv(newest)]


def test_stats_needs_a_run() -> None:
    m = machine({"PATH": "/usr/bin"}, which=TOOLS)

    with pytest.raises(Reported):
        aider(m).stats("")
    assert m.console.texts("warn") == [f"{ERROR}no runs yet"]

    with pytest.raises(Reported):
        aider(m).stats(str(HOME / "results" / "x"))
    assert m.console.texts("warn")[-1] == f"{ERROR}{HOME}/results/x holds no run"


# ---------------------------------------------------------------- the command line, the declaration, parity


def test_the_command_line_has_aider_setup_run_toolchains_and_stats(capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli.build_parser()

    assert parser.parse_args(["aider", "run"]).n is None
    assert parser.parse_args(["aider", "run", "4"]).n == "4"
    assert parser.parse_args(["aider", "stats"]).folder is None
    assert parser.parse_args(["aider", "stats", "/x"]).folder == "/x"
    assert parser.parse_args(["aider", "toolchains"]).action == "toolchains"
    assert cli.main(["aider"], env=ENV) == 2
    assert capsys.readouterr().err == "error: the following arguments are required: ACTION\n"


def oracle_constants() -> dict[str, str]:
    import subprocess

    text = (ORACLE_DIR / "aider-polyglot.sh").read_text()
    names = ("AIDER_REPO", "AIDER_REF", "POLYGLOT_REPO", "POLYGLOT_REF", "IMAGE", "TRIES", "THREADS", "EDIT_FORMAT",
             "THINKING", "MAX_TOKENS", "EFFORT")  # fmt: skip
    script = text[: text.rindex('\ncase "${1:-}" in\n')] + "".join(f'\nprintf "%s=%s\\n" {n} "${n}"' for n in names)
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin",
                          "HOME": "/nonexistent"}, check=True)  # fmt: skip
    return dict(line.split("=", 1) for line in done.stdout.splitlines())


def test_the_declaration_is_the_oracles() -> None:
    spec = registry().benchmarks["aider"]
    oracle = oracle_constants()

    assert spec.pins == {"aider_repo": oracle["AIDER_REPO"], "aider_ref": oracle["AIDER_REF"],
                         "polyglot_repo": oracle["POLYGLOT_REPO"], "polyglot_ref": oracle["POLYGLOT_REF"]}  # fmt: skip
    assert aider(machine()).image == oracle["IMAGE"] == IMAGE  # IMAGE="spark-llm-aider-benchmark:${AIDER_REF:0:12}"
    defaults = {s.name: s.default for s in spec.env}
    assert defaults == {
        "AIDER_SUBSET": "", "AIDER_KEYWORDS": "", "AIDER_LANGUAGES": "", "AIDER_TRIES": oracle["TRIES"],
        "AIDER_THREADS": oracle["THREADS"], "AIDER_EDIT_FORMAT": oracle["EDIT_FORMAT"], "AIDER_NEW": "0",
        "AIDER_THINKING": oracle["THINKING"], "AIDER_EFFORT": oracle["EFFORT"],
        "AIDER_MAX_TOKENS": oracle["MAX_TOKENS"],
    }  # fmt: skip


def test_the_image_tag_follows_aider_ref() -> None:
    # review of checkpoint 6, F1: the tag is the ref's first 12 characters, from the one pin (as the oracle computes
    # it), so a bumped aider_ref builds an image of its own instead of finding the old harness's image already built
    m = machine()
    spec = registry().benchmarks["aider"]
    bumped = spec.model_copy(update={"pins": {**spec.pins, "aider_ref": "0123456789ab" + "c" * 28}})

    assert Aider(m.ctx, bumped).image == "spark-llm-aider-benchmark:0123456789ab" != aider(m).image
    assert AIDER_REF[:12] not in str(spec.images)  # no second copy of the ref to forget when bumping it


def test_the_subset_file_is_the_oracles_byte_for_byte() -> None:
    # The name is kept (Aider records it, with its SHA-256, in each run's settings, and resumes only a run whose
    # settings match): the package's copy is the oracle's (the checkout's root holds no copy beside the wrapper since
    # Task 27: a bare AIDER_SUBSET=aider-subset-60.txt finds the package's)
    assert SUBSET.name == "aider-subset-60.txt"
    assert SUBSET.read_bytes() == (ORACLE_DIR / "aider-subset-60.txt").read_bytes()
    assert hashlib.sha256("".join(f"{e}\n" for e in oracle_subset()).encode()).hexdigest() == SUBSET_SHA
    assert Path(__file__).resolve().parents[2] / "aider-polyglot.sh" == SCRIPT


@pytest.mark.parametrize("action", ["aider-setup", "aider-run", "aider-toolchains"])
def test_the_parity_lock_tolerances_cover_a_locked_aider_run_only(action: str) -> None:
    by_id = {item["id"]: item for item in compare.differences()}
    for name in ("bench-lock", "lock-held-env"):
        assert compare.applies(by_id[name]["tolerates"], cases.Case(scenario="installed", action=action)), name
        stats = cases.Case(scenario="installed", action="aider-stats")
        assert not compare.applies(by_id[name]["tolerates"], stats), name  # stats takes no lock


def test_the_benchmark_has_no_cleanup_part() -> None:
    # The oracle's cleanup removes neither Aider's image nor any container of its (spark-llm.sh 1843-1847)
    m = machine()
    assert aider(m).cleanup_images() == []
    aider(m).cleanup_containers()
    assert m.commands.calls == []


def test_the_run_folder_files_get_the_oracles_modes() -> None:
    m = serving()
    out = run_folder()
    script_run(m, out, run_args(SERVED, "--num-tests", "2"))

    aider(m).run(["2"])

    for name, mode in (("run.json", 0o644), ("elapsed_s", 0o644), ("total_time.txt", 0o644)):
        assert stat.S_IMODE(m.files.mode(out / name)) == mode, name


# The parity case of a model without Aider settings (cases.py: aider-run on deepseek41): the one line the package words
# differently, as the oracle says it and as the package does.
NO_SETTINGS_ORACLE = (
    f"{ERROR}no Aider sampling settings for 'deepseek41': add them to model_settings in {{REPO}}/aider-polyglot.sh"
)
NO_SETTINGS_PACKAGE = (
    f"{ERROR}no Aider sampling settings for 'deepseek41': add them to its model file's [models.aider] table"
)


def test_the_model_settings_message_is_tolerated_only_as_that_line_of_an_aider_run() -> None:
    from tests.parity import trace

    entry = {item["id"]: item for item in compare.differences()}["aider-model-settings-message"]
    assert (entry["tolerates"]["side"], entry["tolerates"]["actions"]) == ("package", ["aider-run"])
    run = cases.Case(scenario="installed", action="aider-run", args=("2",))

    def results(package_line: str, *, before: str = "") -> tuple[trace.Result, trace.Result]:
        bash = trace.Result("bash", [], "", f"{before}{NO_SETTINGS_ORACLE}\n", 1)
        return bash, trace.Result("package", [], "", f"{before}{package_line}\n", 1)

    tolerated = compare.compare(*results(NO_SETTINGS_PACKAGE), case=run)
    assert tolerated.ok and tolerated.applied == ["aider-model-settings-message"]
    # another action, the line inside another, or another model's line: still a difference
    assert not compare.compare(
        *results(NO_SETTINGS_PACKAGE), case=cases.Case(scenario="installed", action="aider-setup")
    ).ok
    assert not compare.compare(*results(f"x{NO_SETTINGS_PACKAGE}"), case=run).ok
    assert not compare.compare(*results(NO_SETTINGS_PACKAGE.replace("deepseek41", "qwen27b")), case=run).ok
    assert compare.compare(*results(NO_SETTINGS_PACKAGE, before="first\n"), case=run).ok


def test_the_package_says_the_model_settings_line_the_difference_names() -> None:
    # the text the difference maps is the plugin's own: a model without settings, run from a checkout with its wrapper
    m = serving("deepseek41", "strata", "DeepSeek-V4.1-Flash-1017", "0.0.0.0",
                meta=active_json("deepseek41", "strata", "DeepSeek-V4.1-Flash-1017", "0.0.0.0"))  # fmt: skip
    m.files.add_file(SCRIPT, "#!/bin/bash\n")

    with pytest.raises(Reported):
        aider(m).run(["2"])

    assert m.console.texts("warn") == [NO_SETTINGS_PACKAGE]


@pytest.mark.parametrize(
    "spec",
    [
        {"stream": "stdin", "line": "a", "other": "b"},
        {"stream": "stderr", "line": "a"},
        {"stream": "stderr", "line": "a", "other": 1},
        {"stream": "stderr", "line": "a", "other": "b", "lines": "c"},
    ],
)
def test_an_output_tolerance_must_name_its_stream_and_both_lines(spec: dict[str, object]) -> None:
    item = {"id": "x", "reason": "x", "tolerates": {"side": "package", "output": [spec]}}

    with pytest.raises(ValueError, match="output"):
        compare._check(item)
