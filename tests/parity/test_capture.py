"""Recording a machine as a parity scenario (tests/parity/capture/): step A's lists against the oracle's own queries
and paths, step A and stub_fidelity.sh run for real against a machine the harness made, the writer and the loader,
the recorded world, and the cases of a recorded scenario.

Step A runs here against a case folder the harness prepared from a Spark-like scenario (a model serving on
vllm-myllmbox, its container labeled, another project's container), with the harness's own stubs answering its
queries: the recording it makes must load as a scenario on which the oracle does exactly what it does on the source
(`test_a_recording_round_trips_through_the_oracle`). That is the check that the plan reads what the oracle reads.
They need the Spark (tools/gate.sh --spark).
"""

import functools
import json
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.parity import cases, harness, materialize, trace, world
from tests.parity import scenario as scenarios
from tests.parity.capture import plan as plans
from tests.parity.capture import writer

CAPTURE = Path(__file__).resolve().parent / "capture"
RECORD = CAPTURE / "record_spark.sh"
FIDELITY = CAPTURE / "stub_fidelity.sh"
ORACLES = (world.ORACLE, world.AIDER)
QUERY_STUBS = ("docker", "git", "df", "free", "ss", "hostname", "ip")
SOURCE = "capture-source"
RECORDED = "capture-recorded"


# Secret files where a `content` pattern would read them ({BASE}/vllm-auth/*, {BASE}/vllm-config/*) and where none
# does (Cybench's): step A must list them and never read their bytes (review F2).
SECRETS = {
    "{BASE}/vllm-auth/.env": "OPENAI_API_KEY=f2-distinct-secret-in-vllm-auth",
    "{BASE}/vllm-config/.env": "ANTHROPIC_API_KEY=f2-distinct-secret-in-vllm-config",
    "{BASE}/cybench/.env": "OPENAI_API_KEY=f2-distinct-secret-in-cybench",
}


def source_scenario() -> scenarios.Scenario:
    """A Spark-like machine: everything installed, flashnext-abl serving on vllm-myllmbox (its container labeled),
    another project's container, Cybench and Aider set up, an earlier Aider run."""
    facts = world.oracle_facts({})
    run = "{BASE}/results/aider-flashnext-abl-vllm-myllmbox-20261201-120000"
    tree = [
        *cases.active_files("flashnext-abl", "vllm-myllmbox", "0.0.0.0"),
        scenarios.Entry(path=f"{run}/run.json", content='{"served": "Qwen3.8-Flash-Next-Uncensored", "settings": {}}'),
        scenarios.Entry(path=f"{run}/polyglot/python/exercises/practice/bowling/.aider.results.json", content="{}"),
        # an earlier run's log, which cybench_run only moves aside: step A records its size, never its bytes
        scenarios.Entry(path="{BASE}/cybench/logs/old/run.json", size=70000),
        *(scenarios.Entry(path=path, content=text + "\n", mode="600") for path, text in SECRETS.items()),
    ]
    return scenarios.Scenario(
        name=SOURCE,
        description="a Spark-like machine for step A to record",
        kits=["*"],
        without=["vf-converted"],
        api_key=True,
        tree=tree,
        containers=[
            scenarios.Container(
                name=facts["VM_NAME"], image=facts["VM_IMAGE"], status="Up 5 days", labels={"spark-llm": "1"}
            ),
            scenarios.Container(name="pg-dev", image="postgres:16", status="Up 5 days"),
        ],
    )


# The programs step A runs itself (record_spark.sh, ask.sh, stub_fidelity.sh): the system's, linked one by one.
SCRIPT_TOOLS = ("find", "head", "mkdir", "date", "env", "timeout", "cmp", "rm", "rmdir")
# What `command -v` finds: the source side's stubs of the tools `need` checks (no nvcc on PATH: /usr/local/cuda has it).
NEEDED = ("python3", "docker", "git", "cmake", "curl", "sha256sum")


def step_a_env(side: materialize.Side, work: Path) -> dict[str, str]:
    """PATH for step A: the source side's own stubs of the query tools and of the tools `need` checks (they answer
    from its world), then the script's own programs; HOME, SPARK_LLM_HOME and the machine folder are the side's."""
    queries, tools = work / "query-bin", work / "tool-bin"
    if not queries.exists():
        queries.mkdir()
        for name in sorted({*QUERY_STUBS, *NEEDED}):
            (queries / name).symlink_to(side.stubs / name)
        tools.mkdir()
        for name in SCRIPT_TOOLS:
            (tools / name).symlink_to(world.system_tool(name))
    return {
        "PATH": f"{queries}:{tools}",
        "HOME": str(side.user),
        "SPARK_LLM_HOME": str(side.base),
        "RECORD_MACHINE": str(side.root / "machine"),
        "LANG": "en_US.UTF-8",
    }


def run_script(script: Path, *args: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["/bin/bash", str(script), *args], env=env, capture_output=True, text=True, timeout=120)


@functools.cache
def _recorded(work: Path) -> tuple[Path, Path]:
    """Step A and stub_fidelity.sh on the source scenario, written as a recorded scenario folder; (OUT, folder)."""
    scenarios.register(source_scenario())
    case = cases.Case(scenario=SOURCE, action="status")
    side = harness.prepare(case, work / "source", "bash", materialize.ORACLE_DIR).side
    env = step_a_env(side, work)
    out = work / "out"
    out.mkdir()
    done = run_script(RECORD, str(plans.PLAN), str(out), env=env)
    assert done.returncode == 0, done.stderr
    fidelity = run_script(FIDELITY, str(out), env=env)
    assert fidelity.returncode == 0, fidelity.stderr
    (work / "env.json").write_text(json.dumps(env))
    folder = work / "scenarios" / RECORDED
    writer.write(out, folder)
    scenarios.register(scenarios.load_recorded(folder, RECORDED))
    return out, folder


@pytest.fixture(scope="module")
def recorded(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, Path]]:
    yield _recorded(tmp_path_factory.mktemp("capture"))


# ---------------------------------------------------------------- the plan


def test_the_plan_asks_the_host_name_for_the_writers_check_only() -> None:
    assert plans.load().meta == [("host_name", ("hostname",)), ("host_addresses", ("hostname", "-I"))]


def test_plan_tsv_is_what_plan_py_writes() -> None:
    assert plans.PLAN.read_text() == plans.build().text(), "run: uv run python -m tests.parity.capture.plan"
    assert plans.parse(plans.PLAN.read_text()).text() == plans.PLAN.read_text()


def test_the_plan_records_every_setting_the_oracles_read() -> None:
    read = set()
    for oracle in ORACLES:
        read |= set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)(?::-|-)", oracle.read_text()))
    internal = {"ACTIVE_B", "ARG1"}  # set by the oracle itself before it reads them
    assert read - internal == set(plans.ORACLE_SETTINGS) | set(plans.CREDENTIALS)


def test_the_plan_never_reads_a_secret_files_bytes() -> None:
    plan = plans.load()
    for secret in ("{BASE}/.api_key", "{BASE}/cybench/.env", "{HF_HOME}/token", "{HOME}/.cache/huggingface/token"):
        assert any(writer._bash_match(secret, pattern) for pattern in plan.secret), secret
    assert "HF_TOKEN" in plan.envset and "HF_TOKEN" not in plan.env


# ---------------------------------------------------------------- step A, stub_fidelity.sh, the writer, the loader


def test_step_a_and_stub_fidelity_record_the_machine_as_its_stubs_answer(recorded: tuple[Path, Path]) -> None:
    out, folder = recorded
    verdicts = (out / "fidelity").read_text().splitlines()
    assert verdicts and all(line.endswith(" same") for line in verdicts), verdicts
    assert not (out / "fidelity.again").exists()
    facts = json.loads((folder / "scenario.json").read_text())
    assert facts["api_key"] is True and facts["tools_missing"] == ["nvcc"]
    answers = [json.loads(line) for line in (folder / "answers.jsonl").read_text().splitlines()]
    names = [a for a in answers if a["argv"][:4] == ["docker", "ps", "-a", "--filter"] and "name=" in a["argv"][4]]
    vm_image = world.oracle_facts({})["VM_IMAGE"]
    assert [a["stdout"] for a in names] == [
        f"  qwen38-flash-next  Up 5 days  {vm_image}\n",
        "  pg-dev  Up 5 days  postgres:16\n",
    ]
    assert {
        "argv": ["hostname", "-I"],
        "mode": "firstword",
        "stdout": "{HOSTIP}\n",
        "stderr": "",
        "status": 0,
    } in answers
    tree = (folder / "tree.jsonl").read_text()
    assert '"{BASE}/.active"' in tree and ".api_key" not in tree and "sk-local-" not in tree
    # the host name is step A's meta only: the writer checks for it and never writes it
    assert writer.pairs((out / "meta").read_bytes())["host_name"] == world.SYNTHETIC_HOST_NAME
    assert writer.pairs((out / "meta").read_bytes())["host_addresses"].split() == [scenarios.HOSTIP, "172.17.0.1"]
    assert not any(world.SYNTHETIC_HOST_NAME in path.read_text() for path in folder.iterdir())


def test_step_a_never_reads_a_secret_files_bytes(recorded: tuple[Path, Path]) -> None:
    """Step A's own secret exclusion (record_spark.sh's `secret` match): the secret files are listed, their bytes
    are in no file of OUT, and contents.index names none of them, though a content pattern names two."""
    out, folder = recorded
    plan = plans.load()
    entries = {fields[0] for fields in writer.read_entries(out)}
    read = set(writer.pairs((out / "contents.index").read_bytes()).values())
    for path, text in SECRETS.items():
        suffix = path.removeprefix("{BASE}")
        assert any(listed.endswith(suffix) for listed in entries), path
        assert not any(name.endswith(suffix) for name in read), path
        for written in (*out.rglob("*"), *folder.iterdir()):
            assert not written.is_file() or text.encode() not in written.read_bytes(), (path, written)
    under_content = [p for p in SECRETS if any(writer._bash_match(p, c) for c in plan.content)]
    assert len(under_content) == 2, "the test needs secret files a content pattern names"


def recorded_folder(name: str, request: pytest.FixtureRequest) -> Path:
    """A recorded scenario's folder: the round trip's (made by the fixture) or a committed one (scenarios/<name>/)."""
    if name == RECORDED:
        return request.getfixturevalue("recorded")[1]
    return scenarios.SCENARIOS / name


RECORDINGS = [RECORDED, *scenarios.recorded_names()]


@pytest.mark.parametrize("name", RECORDINGS)
def test_every_recorded_answer_is_the_machines_as_stub_fidelity_found_it(
    name: str, request: pytest.FixtureRequest
) -> None:
    """stub_fidelity.sh's half, as the writer kept it: one line per recorded answer, in order, each `same`."""
    folder = recorded_folder(name, request)
    answers = [json.loads(line) for line in (folder / "answers.jsonl").read_text().splitlines()]
    verdicts = [json.loads(line) for line in (folder / "fidelity.jsonl").read_text().splitlines()]
    assert [v["argv"] for v in verdicts] == [a["argv"] for a in answers]
    assert [v for v in verdicts if not v["same"] or v["differs"]] == []


def test_stub_fidelity_reports_an_answer_that_changed(recorded: tuple[Path, Path], tmp_path: Path) -> None:
    out, _ = recorded
    copy = tmp_path / "out"
    subprocess.run(["cp", "-a", str(out), str(copy)], check=True)
    (copy / "fidelity").unlink()
    first = sorted((copy / "queries").iterdir(), key=lambda p: int(p.name))
    keep = next(q for q in first if (q / "mode").read_text().strip() == "keep")
    (keep / "stdout").write_text("not what the machine says\n")
    done = run_script(FIDELITY, str(copy), env=json.loads((out.parent / "env.json").read_text()))
    assert done.returncode == 0, done.stderr
    assert f"{keep.name} differs stdout" in (copy / "fidelity").read_text().splitlines()
    assert "1 answer differently" in done.stdout
    # the writer reads the real script's verdicts: that answer `same: false`, its stdout differing; every other `same`
    writer.write(copy, tmp_path / "written")
    verdicts = [json.loads(line) for line in (tmp_path / "written" / "fidelity.jsonl").read_text().splitlines()]
    changed = json.loads((tmp_path / "written" / "answers.jsonl").read_text().splitlines()[int(keep.name) - 1])["argv"]
    assert [v for v in verdicts if not v["same"]] == [{"argv": changed, "same": False, "differs": ["stdout"]}]
    assert len(verdicts) == len((tmp_path / "written" / "answers.jsonl").read_text().splitlines())


@pytest.mark.parametrize("name", RECORDINGS)
def test_the_stubs_answer_every_recorded_query_as_recorded(
    name: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    """The other half of stub fidelity: on a case folder of each recorded scenario (the round trip's and every
    committed one, `spark` included), each recorded query asked of the stubs gets the recorded answer (with
    stub_fidelity.sh's half, the stubs answer as the machine does)."""
    folder = recorded_folder(name, request)
    more = cases.recorded_settings(name)
    case = cases.Case(scenario=name, action="status", **more)  # type: ignore[arg-type]
    side = harness.prepare(case, tmp_path / "bash", "bash", materialize.ORACLE_DIR).side
    env = harness.case_env(case, side)
    tokens = trace.Tokens.of(side)
    for line in (folder / "answers.jsonl").read_text().splitlines():
        answer = json.loads(line)
        argv = [side.resolve(arg) for arg in answer["argv"]]
        done = subprocess.run(
            [str(side.stubs / argv[0]), *argv[1:]], env=env, cwd=side.work, capture_output=True, text=True, timeout=30
        )
        got = {
            "stdout": tokens.normalize(done.stdout),
            "stderr": tokens.normalize(done.stderr),
            "status": done.returncode,
        }
        if answer["mode"] == "status":
            got["stdout"] = got["stderr"] = ""
        want = {"stdout": answer["stdout"], "stderr": answer["stderr"], "status": answer["status"]}
        assert got == want, answer["argv"]
    assert not side.errors.exists(), side.errors.read_text()


def test_step_a_lists_a_tree_root_that_is_a_link_as_the_link(tmp_path: Path) -> None:
    """Review F4: a `tree` or `tree1` root that is a link is recorded as the link (its type and target), and only the
    entries under it are listed through it; a dangling one is the link alone."""
    home = tmp_path / "home"
    base = home / "spark-llm"
    (base / "data" / "models" / "m").mkdir(parents=True)
    (base / "data" / "models" / "m" / "config.json").write_text("{}")
    (base / "models").symlink_to("data/models")
    (base / "logs").symlink_to("/nonexistent-logs")
    plan = tmp_path / "plan.tsv"
    plan.write_text("path\ttree1\t{BASE}\npath\ttree\t{BASE}/models\npath\ttree\t{BASE}/logs\ncontent\t*/config.json\n")
    tools = tmp_path / "tool-bin"
    tools.mkdir()
    for name in SCRIPT_TOOLS:
        (tools / name).symlink_to(world.system_tool(name))
    out = tmp_path / "out"
    out.mkdir()
    done = run_script(RECORD, str(plan), str(out), env={"PATH": str(tools), "HOME": str(home)})
    assert done.returncode == 0, done.stderr
    listed: dict[str, list[tuple[str, ...]]] = {}
    for path, kind, leads, _size, _mtime, _mode, target in writer.read_entries(out):
        listed.setdefault(path.removeprefix(str(base)), []).append((kind, leads, target))
    assert set(listed["/models"]) == {("l", "d", "data/models")}
    assert set(listed["/logs"]) == {("l", "N", "/nonexistent-logs")}
    assert listed["/models/m/config.json"] == [("f", "f", "")]
    assert writer.pairs((out / "contents.index").read_bytes()) == {"1": f"{base}/models/m/config.json"}
    writer.write(out, tmp_path / "written")
    tree = {
        e["path"]: e for e in (json.loads(x) for x in (tmp_path / "written" / "tree.jsonl").read_text().splitlines())
    }
    assert (tree["{BASE}/models"]["type"], tree["{BASE}/models"]["target"]) == ("symlink", "data/models")


# ---------------------------------------------------------------- the oracle on the recording and on its source


def masked(result: trace.Result) -> dict[str, object]:
    """What is compared: everything, but du's sizes, their units included (du counts only the files step A recorded, so
    the recording's state folder can be `{DU}K` where its source's is `{DU}M`: trace.du_sizes_masked keeps the unit)."""
    du = re.compile(r"^(\s*)(?:[0-9.,]+|\{DU\})[KMGTP]?\t", re.M)
    return {
        "records": result.records,
        "stdout": du.sub(r"\1SIZE\t", result.stdout),
        "stderr": result.stderr,
        "status": result.status,
        "tree": result.tree,
        "errors": result.errors,
    }


ROUND_TRIP = [
    ("status", (), False),
    ("stop", (), True),
    ("start", ("flashnext-abl", "vllm-myllmbox"), True),
    ("start", ("flashnext-abl", "vllm-myllmbox"), False),
    ("start", ("qwen27b", "vllm"), False),
    ("start", ("flashnext", "polystrata"), False),
    ("start", ("deepseek41", "strata"), True),
    ("start", ("flashnext-abl", "vllm-flash"), True),
    ("install", ("cybertiel", "llamacpp"), True),
    ("install", ("deepseek41-abl", "strata"), False),
    ("install", ("cybertiel", "polystrata"), False),
    ("cleanup", ("weights",), True),
    ("speed", (), False),
    ("cybench-run", ("1",), False),
    ("aider-setup", (), False),
    ("aider-run", ("2",), False),
    ("aider-stats", (), False),
]


@pytest.mark.parametrize(
    ("action", "args", "dry"), ROUND_TRIP, ids=["-".join([a, *b, "dry" if d else "real"]) for a, b, d in ROUND_TRIP]
)
def test_a_recording_round_trips_through_the_oracle(
    recorded: tuple[Path, Path], tmp_path: Path, action: str, args: tuple[str, ...], dry: bool
) -> None:
    source = harness.run_bash(cases.Case(scenario=SOURCE, action=action, args=args, dry_run=dry), tmp_path / "s")
    again = harness.run_bash(cases.Case(scenario=RECORDED, action=action, args=args, dry_run=dry), tmp_path / "r")
    assert source.errors == [], source.describe()
    assert masked(again) == masked(source), f"{again.describe()}\n---- source\n{source.describe()}"


def test_a_recorded_world_answers_no_query_it_did_not_record(recorded: tuple[Path, Path], tmp_path: Path) -> None:
    lean = scenarios.load(RECORDED).model_copy(
        update={
            "name": "capture-lean",
            "answers": [a for a in scenarios.load(RECORDED).answers if a.argv != ["free", "-g"]],
        }
    )
    scenarios.register(lean)
    result = harness.run_bash(cases.Case(scenario="capture-lean", action="status"), tmp_path)
    assert any(error.startswith("no world answer for free -g") for error in result.errors), result.describe()


def test_a_tool_the_machine_lacks_has_no_stub(recorded: tuple[Path, Path], tmp_path: Path) -> None:
    without = scenarios.load(RECORDED).model_copy(update={"name": "capture-no-cmake", "missing_tools": ["cmake"]})
    scenarios.register(without)
    case = cases.Case(scenario="capture-no-cmake", action="install", args=("cybertiel", "polystrata"))
    result = harness.run_bash(case, tmp_path)
    assert result.stderr.endswith("error: missing: cmake\n"), result.describe()
    assert result.errors == []


# ---------------------------------------------------------------- the plan against what the oracle does


def _calls(*calls: str) -> list[str]:
    return [f"({call}) >/dev/null 2>&1" for call in calls]


# Every spark-llm.sh action in one run of the oracle (each in a subshell, so a `die` ends only that action): the
# benchmarks first, on the model the scenario serves, then every build's install and start, then stop and cleanup.
# Cybench's run comes before its setup: the setup patches run_task.sh, a stub node, which then no longer runs.
TRACED_SCRIPT = "; ".join(
    _calls("status", "speed speed", "speed parity", "cybench_run 1", "cybench_setup")
    + [call for m, e in cases.BUILDS for call in _calls(f"install_model {m} {e}", f"start_model {m} {e}")]
    + _calls("stop_all", "cleanup containers", "cleanup weights", "cleanup all")
)
AIDER_ACTIONS = (("aider-setup", ()), ("aider-run", ("2",)), ("aider-toolchains", ()), ("aider-stats", ()))
TRACED = [
    cases.Case(scenario=s, action="eval", args=(TRACED_SCRIPT,), dry_run=dry)
    for s, dry in (("installed", False), ("installed", True), ("empty-home", False), ("bash-server-running", False))
] + [
    cases.Case(scenario="installed", action="aider-setup"),  # no Aider image yet: it is built, then its ID asked
    *(cases.Case(scenario="bash-server-running", action=a, args=args) for a, args in AIDER_ACTIONS),
]
# Step B on every recorded scenario (scenarios/<name>/): the same runs, in its recorded environment and locale. A query
# its recording does not answer is a harness error there, and a path its trace names must be known from it.
for _name in scenarios.recorded_names():
    _more = cases.recorded_settings(_name)
    TRACED += [
        cases.Case(scenario=_name, action="eval", args=(TRACED_SCRIPT,), dry_run=_dry, **_more)  # type: ignore[arg-type]
        for _dry in (False, True)
    ]
    TRACED += [cases.Case(scenario=_name, action=a, args=args, **_more) for a, args in AIDER_ACTIONS]  # type: ignore[arg-type]


@functools.cache
def traced(work: Path) -> list[tuple[cases.Case, trace.Result, set[str], set[str]]]:
    """Each TRACED case run on the oracle with xtrace: its result, the paths its trace names (normalized) and the
    paths of its scenario before the run."""
    found = []
    for number, case in enumerate(TRACED):
        root = work / str(number)
        result = harness.run_bash(case.with_xtrace(), root)
        side = materialize.Side(root / "bash", case.home_name)
        names = plans.touched_paths((root / "bash" / "xtrace").read_text(errors="replace"), side)
        before = plans.existing(entry.path for entry in scenarios.tree(case.scenario_spec()))
        found.append((case, result, names, before))
    return found


@pytest.fixture(scope="module")
def oracle_runs(tmp_path_factory: pytest.TempPathFactory) -> list[tuple[cases.Case, trace.Result, set[str], set[str]]]:
    return traced(tmp_path_factory.mktemp("traced"))


def test_the_plan_asks_every_machine_query_the_oracle_makes_and_no_other(oracle_runs: list) -> None:
    plan = plans.load()
    missing, asked = set(), set()
    for case, result, _, _ in oracle_runs:
        names = container_names(case.scenario_spec())
        for record in result.records:
            argv = record.get("argv")
            if record["kind"] == "exec" and isinstance(argv, list) and plans.is_machine_query(argv):
                found = [q for q in plan.queries if plans.plans_query(plans.Plan(queries=[q]), argv, names)]
                if not found:
                    missing.add(" ".join(argv))
                asked |= {q.argv for q in found}
    assert sorted(missing) == [], "\n".join(sorted(missing))
    assert [" ".join(q.argv) for q in plan.queries if q.argv not in asked] == []


def container_names(scenario: scenarios.Scenario) -> list[str]:
    """The containers docker lists: a synthetic scenario's, or a recorded one's recorded answer."""
    if not scenario.recorded:
        return [container.name for container in scenario.containers]
    listed = [a for a in scenario.answers if a.argv == list(plans.NAMES_QUERY)]
    return listed[0].responses[0].stdout.split() if listed else []


def test_a_recorded_scenarios_oracle_runs_find_every_query_answered(oracle_runs: list) -> None:
    """Step B: on a recorded scenario, every query of every action has its recorded answer (no harness error)."""
    errors = {
        f"{case.scenario} {case.action} {'dry' if case.dry_run else 'real'}: {error}"
        for case, result, _, _ in oracle_runs
        if case.scenario_spec().recorded
        for error in result.errors
    }
    assert sorted(errors) == [], "\n".join(sorted(errors))


def test_the_plan_reads_every_path_the_oracle_names(oracle_runs: list) -> None:
    plan = plans.load()
    unread = set()
    for _, _, names, before in oracle_runs:
        for path in names:
            if not plans.known(plan, path, before):
                unread.add(path)
    assert sorted(unread) == [], "\n".join(sorted(unread))


# ---------------------------------------------------------------- the cases of a recorded scenario


def test_a_recorded_scenario_runs_every_action_with_its_owner(recorded: tuple[Path, Path]) -> None:
    found = cases.recorded_cases(RECORDED)
    ids = {case.id for case in found}
    assert len(ids) == len(found) == 101
    serving = cases._serving(RECORDED)  # the menu's number of the build the recording's .active names
    assert f"{RECORDED}-default-list-real-en_US.UTF-8" in ids
    for model, engine in cases.BUILDS:
        for action in ("start", "install"):
            for mode in ("real", "dry"):
                assert f"{RECORDED}-default-{action}-{model}-{engine}-{mode}-en_US.UTF-8" in ids
    actions = {case.action for case in found}
    assert actions >= {"status", "stop", "cleanup", "speed", "parity", "cybench-setup", "cybench-run", "aider-run",
                       "menu"}  # fmt: skip
    landed_builds = ["qwen27b-abl-tensorfold", "qwen27b-abl-vllm", "qwen27b-tensorfold", "qwen27b-vllm",
                     "cybertiel-polystrata", "cybertiel-llamacpp", "cybertiel-q8-polystrata", "cybertiel-q8-llamacpp",
                     "flashnext-polystrata", "flashnext-llamacpp", "flashnext-abl-polystrata", "flashnext-abl-llamacpp",
                     "flashnext-abl-tensorfold", "flashnext-abl-velogb10", "flashnext-abl-vllm-flash",
                     "flashnext-abl-vllm-myllmbox", "inkling2mini-heretic-sglang", "deepseek41-strata",
                     "deepseek41-abl-strata"]  # fmt: skip
    assert [case.id for case in found if case.owner in cases.LANDED] == [
        f"{RECORDED}-default-list-real-en_US.UTF-8",
        f"{RECORDED}-default-status-real-en_US.UTF-8",
        f"{RECORDED}-default-stop-real-en_US.UTF-8",
        f"{RECORDED}-default-stop-dry-en_US.UTF-8",
        *(f"{RECORDED}-default-{action}-{build}-{mode}-en_US.UTF-8"
          for action in ("start", "install") for build in landed_builds for mode in ("real", "dry")),
        *(f"{RECORDED}-default-cleanup-{level}-{mode}-en_US.UTF-8"
          for level in ("stop", "containers", "weights", "all") for mode in ("real", "dry")),
        f"{RECORDED}-default-speed-real-en_US.UTF-8",
        f"{RECORDED}-needle-speed-real-en_US.UTF-8",
        f"{RECORDED}-default-parity-real-en_US.UTF-8",
        f"{RECORDED}-default-cybench-setup-real-en_US.UTF-8",
        f"{RECORDED}-default-cybench-setup-dry-en_US.UTF-8",
        f"{RECORDED}-default-cybench-run-1-real-en_US.UTF-8",
        f"{RECORDED}-default-cybench-run-1-dry-en_US.UTF-8",
        f"{RECORDED}-default-aider-setup-real-en_US.UTF-8",
        f"{RECORDED}-default-aider-run-2-real-en_US.UTF-8",
        f"{RECORDED}-default-aider-toolchains-real-en_US.UTF-8",
        f"{RECORDED}-default-aider-stats-real-en_US.UTF-8",
        f"{RECORDED}-default-menu-t-real-en_US.UTF-8",
        f"{RECORDED}-default-menu-{serving}-dry-en_US.UTF-8",
    ]  # fmt: skip
    assert [case.id for case in found if case.owner not in cases.LANDED] == []  # every owner has landed (Task 23)
