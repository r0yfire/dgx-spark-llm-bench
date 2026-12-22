"""Tests of the parity harness itself: the tree materializer, both runners, the comparator and the case list.

The runner tests run the real bash_runner.sh and the real package runner, so they need what the parity tier needs
(bash 5, GNU tools, /proc): tools/gate.sh runs them on the Spark.
"""

import argparse
import os
import re
import secrets
import socket
import subprocess
import time
import tomllib
from pathlib import Path

import pytest

from spark_llm import cli
from tests.parity import cases, compare, harness, materialize, package_runner, trace, world
from tests.parity import scenario as scenarios
from tests.parity.stubs import helpers

ROOT = Path(__file__).resolve().parents[2]


def small_scenario(**fields: object) -> scenarios.Scenario:
    return scenarios.Scenario.model_validate({"name": "test", "description": "a test scenario", **fields})


# ---------------------------------------------------------------- materialize


def test_materialize_sparse_file_size_and_mtime(tmp_path: Path) -> None:
    size = 39_075_714_624  # a DeepSeek shard: 39 GB, written as a sparse file
    scenario = small_scenario(
        tree=[
            {"path": "{BASE}/models/deepseek41/ista-iq2xxs/shard.gguf", "size": size, "mtime": 1_700_000_000},
            {"path": "{BASE}/models/link.gguf", "type": "symlink", "target": "deepseek41/ista-iq2xxs/shard.gguf"},
            {"path": "{BASE}/.api_key", "content": "k\n", "mode": "600"},
            {"path": "{BASE}/venv/bin/hf", "type": "stub"},
        ]
    )

    base = materialize.materialize(scenario, tmp_path / "bash")

    shard = base / "models/deepseek41/ista-iq2xxs/shard.gguf"
    info = shard.stat()
    assert info.st_size == size
    assert info.st_blocks * 512 < 1024 * 1024  # sparse: nothing of it is on the disk
    assert info.st_mtime == 1_700_000_000
    assert os.readlink(base / "models/link.gguf") == "deepseek41/ista-iq2xxs/shard.gguf"
    assert (base / "models/link.gguf").stat().st_size == size
    assert (base / ".api_key").stat().st_mode & 0o777 == 0o600
    assert os.access(base / "venv/bin/hf", os.X_OK)
    assert (tmp_path / "bash/work/x1.txt").is_file()


def test_materialize_refuses_a_path_outside_the_case(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outside the case folder"):
        materialize.materialize(small_scenario(tree=[{"path": "{BASE}/../../escape", "content": "x"}]), tmp_path / "s")


def test_snapshot_diff_sees_added_changed_and_removed(tmp_path: Path) -> None:
    scenario = small_scenario(tree=[{"path": "{BASE}/a", "content": "1"}, {"path": "{BASE}/b", "content": "2"}])
    side = materialize.Side(tmp_path / "s")
    materialize.materialize(scenario, side.root)
    before = materialize.snapshot(side)
    (side.base / "a").write_text("changed")
    (side.base / "b").unlink()
    (side.base / "c").write_text("new")

    found = materialize.diff(before, materialize.snapshot(side))

    assert (sorted(found.added), sorted(found.removed), sorted(found.changed)) == (
        ["{BASE}/c"],
        ["{BASE}/b"],
        ["{BASE}/a"],
    )


# ---------------------------------------------------------------- the runners


def installed_case(action: str, *args: str, **variant: str) -> cases.Case:
    return cases.Case(scenario="installed", action=action, args=tuple(args), env=dict(variant))


def test_bash_runner_keeps_argument_boundaries(tmp_path: Path) -> None:
    # vf_start hands serve.sh its Docker flags as ONE argument of `env`: DOCKER_EXTRA="--label spark-llm=1 -v ..."
    result = harness.run_bash(installed_case("start", "flashnext-abl", "vllm-flash"), tmp_path)

    envs = [r for r in result.records if r["kind"] == "exec" and r["argv"][0] == "env"]
    assert len(envs) == 1, result.describe()
    docker_extra = [arg for arg in envs[0]["argv"] if arg.startswith("DOCKER_EXTRA=")]
    assert docker_extra == [
        "DOCKER_EXTRA=--label spark-llm=1 -v {BASE}/models/flashnext-abl-modelopt-nvfp4:/src:ro"
        " -v {BASE}/vllm-auth:/opt/spark-llm-auth:ro -e VLLM_API_KEY -e PYTHONPATH=/opt/spark-llm-auth"
    ]
    serve = [r for r in result.records if r["kind"] == "exec" and r["argv"][0] == "scripts/serve.sh"]
    assert len(serve) == 1
    assert serve[0]["env_values"]["DOCKER_EXTRA"] == docker_extra[0].removeprefix("DOCKER_EXTRA=")
    assert serve[0]["env_values"]["VLLM_API_KEY"] == "{KEY}"


def test_bash_runner_keeps_an_extra_argument_with_spaces_and_globs(tmp_path: Path) -> None:
    # LLAMA_EXTRA is split on whitespace and globbed by the oracle (unquoted): each word is one element of the argv
    case = installed_case("start", "cybertiel", "llamacpp", LLAMA_EXTRA="--a 'b c'  x*  \"*\"")
    result = harness.run_bash(case, tmp_path)

    runs = [r for r in result.records if r["kind"] == "exec" and r["argv"][:2] == ["docker", "run"]]
    assert len(runs) == 1, result.describe()
    assert runs[0]["argv"][-6:] == ["--a", "'b", "c'", "x1.txt", "x2.txt", '"*"']


def test_bash_runner_records_native_launch_env_names(tmp_path: Path) -> None:
    case = installed_case("start", "flashnext-abl", "velogb10", HF_TOKEN="canary-not-a-token", LC_PARITY="x")
    result = harness.run_bash(case, tmp_path)

    launches = [r for r in result.records if r["kind"] == "launch"]
    assert [r["pid_file"] for r in launches] == ["{BASE}/.velogb10.pid", "{BASE}/.velogb10-proxy.pid"]
    engine, proxy = launches
    assert engine["argv"][:4] == ["env", "-C", "{BASE}/velogb10/velogb10", "{BASE}/velogb10/velogb10/gb10_inference"]
    assert proxy["argv"][:4] == ["python3", "-I", "-u", "{REPO}/auth-proxy.py"]
    for launch in launches:
        # scrub_env's allow-list of the run's environment: never HF_TOKEN, SPARK_LLM_HOME or PORT
        assert "HF_TOKEN" not in launch["env"]
        assert "SPARK_LLM_HOME" not in launch["env"]
        assert {"PATH", "HOME", "LANG", "LC_PARITY"} <= set(launch["env"])
        assert launch["env_values"]["LC_PARITY"] == "x"
    assert engine["log"] == "{BASE}/logs/velogb10-flashnext-abl.log"
    assert result.status == 0, result.describe()


# A Docker credential the run inherits (checkpoint 3, F4): vf_env_keep passes every DOCKER_* variable to serve.sh, so
# its record names them; a record keeps the value of only the names Docker reads to find its daemon (and DOCKER_EXTRA,
# the Docker flags the tools hand serve.sh themselves).
DOCKER_CANARY = "canary-docker-password-f4"
DOCKER_DAEMON_NAMES = (
    "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY", "DOCKER_API_VERSION",
)  # fmt: skip


def test_a_docker_credential_never_reaches_a_record(tmp_path: Path) -> None:
    case = installed_case(
        "start", "flashnext-abl", "vllm-flash", DOCKER_PASSWORD=DOCKER_CANARY, DOCKER_HOST="unix:///run/f4.sock"
    )
    result = harness.run_bash(case, tmp_path)

    [serve] = [r for r in result.records if r["kind"] == "exec" and r["argv"][0] == "scripts/serve.sh"]
    assert {"DOCKER_PASSWORD", "DOCKER_HOST", "DOCKER_EXTRA"} <= set(serve["env"])  # kept by name
    assert "DOCKER_PASSWORD" not in serve["env_values"]
    assert serve["env_values"]["DOCKER_HOST"] == "unix:///run/f4.sock"
    assert serve["env_values"]["DOCKER_EXTRA"].startswith("--label spark-llm=1 ")
    written = b"".join(path.read_bytes() for path in (tmp_path / "bash" / "trace").iterdir())
    leaked = DOCKER_CANARY.encode() in written or DOCKER_CANARY in repr(result.records)  # a bool: no value printed
    assert not leaked


def test_the_launch_recorder_keeps_a_docker_credential_by_name_only() -> None:
    env = {"DOCKER_PASSWORD": DOCKER_CANARY, "DOCKER_AUTH_CONFIG": DOCKER_CANARY, "DOCKER_CONFIG": "/c", "PATH": "/b"}

    fields = helpers.env_fields(env)

    assert fields["env"] == ["DOCKER_AUTH_CONFIG", "DOCKER_CONFIG", "DOCKER_PASSWORD", "PATH"]
    assert fields["envv"] == ["DOCKER_CONFIG", "/c", "PATH", "/b"]
    assert [name for name in DOCKER_DAEMON_NAMES if not helpers.keeps_value(name)] == []
    assert not helpers.keeps_value("DOCKER_TOKEN") and helpers.keeps_value("DOCKER_EXTRA")


def test_oracle_launch_record_is_the_servers_environment_under_the_c_locale(tmp_path: Path) -> None:
    # CPython adds LC_CTYPE=C.UTF-8 to its own environment under LANG=C (PEP 538, -I or not): the record must hold what
    # the oracle's server gets, which is scrub_env's allow-list of the run's environment and nothing a recorder adds.
    case = cases.Case(scenario="installed", action="start", args=("flashnext-abl", "velogb10"), locale="C")
    result = harness.run_bash(case, tmp_path).check()

    launches = [r for r in result.records if r["kind"] == "launch"]
    assert len(launches) == 2
    for launch in launches:
        assert launch["env"] == ["HOME", "LANG", "LOGNAME", "PATH", "SHELL", "TMPDIR", "USER"]
        assert launch["env_values"]["LANG"] == "C"


def test_oracle_passes_an_invalid_env_name_to_its_native_servers(tmp_path: Path) -> None:
    # The fact behind the intentional difference scrub-env-invalid-name: scrub_env cannot unset `a.b`, so it reaches
    # the server; the comparator tolerates it on the oracle's side only.
    case = installed_case("start", "flashnext-abl", "velogb10", **{"a.b": "1"})
    launches = [r for r in harness.run_bash(case, tmp_path).records if r["kind"] == "launch"]
    assert launches and all("a.b" in launch["env"] for launch in launches)


def test_bash_runner_fails_loudly_on_an_unlisted_command(tmp_path: Path) -> None:
    case = cases.Case(scenario="empty-home", action="eval", args=("nvidia-smi --query-gpu=name",))
    with pytest.raises(harness.HarnessError, match="nvidia-smi"):
        harness.run_bash(case, tmp_path).check()


def test_bash_runner_fails_loudly_on_a_query_the_world_cannot_answer(tmp_path: Path) -> None:
    case = cases.Case(scenario="empty-home", action="eval", args=("docker system df",))
    with pytest.raises(harness.HarnessError, match="no world answer for docker system df"):
        harness.run_bash(case, tmp_path).check()


def test_writing_tools_refuse_a_path_outside_the_case(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("keep me")
    case = cases.Case(scenario="empty-home", action="eval", args=(f"rm -f {outside}",))
    with pytest.raises(harness.HarnessError, match="outside the case folder"):
        harness.run_bash(case, tmp_path / "work").check()
    assert outside.read_text() == "keep me"


def test_bash_runner_time_is_the_sleeps_it_was_asked_for(tmp_path: Path) -> None:
    # SECONDS no longer counts real time: a sleep (recorded, instant) adds its seconds, as the package's clock does
    result = harness.run_bash(
        cases.Case(scenario="empty-home", action="eval", args=("sleep 10; echo $SECONDS",)), tmp_path
    )
    assert result.stdout == "10\n"
    assert result.records == [{"kind": "sleep", "seconds": "10"}]


def test_bash_runner_cleans_up_its_dummy_processes(tmp_path: Path) -> None:
    result = harness.run_bash(cases.Case(scenario="bash-server-running", action="status"), tmp_path)

    assert result.dummies  # the scenario's servers ran as dummies
    for pid, _ in result.dummies:
        assert not Path(f"/proc/{pid}").exists() or "dummy" not in Path(f"/proc/{pid}/cmdline").read_text()


def test_curl_stub_records_the_request_not_the_key(tmp_path: Path) -> None:
    case = cases.Case(
        scenario="installed",
        action="eval",
        args=("kcurl -fs --max-time 5 -o /dev/null http://127.0.0.1:8000/v1/models && echo listed",),
    )
    result = harness.run_bash(case, tmp_path)

    assert [r for r in result.records if r["kind"] == "http"] == [
        {
            "kind": "http",
            "method": "GET",
            "url": "http://127.0.0.1:8000/v1/models",
            "auth": "{KEY}",
            "content_type": "",
            "body": "",
            "timeout": "5",
            "proxy": "",
        }
    ]
    assert result.stdout == "listed\n"
    assert result.key
    written = b"".join(path.read_bytes() for path in (tmp_path / "bash" / "trace").iterdir())
    # the key went in on curl's stdin; the record holds {KEY} (a bool first: a failure must not print the key)
    leaked = result.key.encode() in written
    assert not leaked


def test_package_runner_gives_the_package_the_cases_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, str]] = []
    dispatch = cli._dispatch

    def spy(args: argparse.Namespace) -> int:
        seen.append(dict(args.env))
        return dispatch(args)

    monkeypatch.setattr(cli, "_dispatch", spy)
    case = cases.Case(scenario="empty-home", action="list", locale="C", env={"PORT": "8100"})
    result = package_runner.run(case, tmp_path)

    side = materialize.Side(tmp_path / "package", repo=package_runner.PACKAGE_REPO)
    assert seen == [harness.case_env(case, side)]  # exactly the case's environment, nothing of this process's
    assert seen[0]["PATH"] == f"{side.stubs}:{side.tools}" and seen[0]["LANG"] == "C" and seen[0]["PORT"] == "8100"
    assert result.status == 0
    assert result.stdout.startswith("  MODEL          ENGINE      TITLE")
    assert result.records == []


def test_package_side_opens_no_socket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def call_list(argv: list[str], **_: object) -> int:
        socket.create_connection(("127.0.0.1", 9))
        return 0

    monkeypatch.setattr(package_runner, "_main", call_list)
    with pytest.raises(harness.HarnessError, match="opened a socket"):
        package_runner.run(cases.Case(scenario="empty-home", action="list"), tmp_path).check()


def test_package_runner_stops_a_run_that_hangs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(argv: list[str], **_: object) -> int:
        time.sleep(30)
        return 0

    monkeypatch.setattr(package_runner, "_main", hang)
    monkeypatch.setattr(package_runner, "TIMEOUT", 1)
    with pytest.raises(harness.HarnessError, match="longer than 1 s"):
        package_runner.run(cases.Case(scenario="empty-home", action="list"), tmp_path)


def test_package_files_refuse_a_change_outside_the_case(tmp_path: Path) -> None:
    side = materialize.Side(tmp_path / "package")
    side.root.mkdir()
    files = package_runner.GuardedFiles(side)
    with pytest.raises(PermissionError):
        files.write_text(tmp_path / "outside.txt", "x")
    assert not (tmp_path / "outside.txt").exists()
    assert "outside the case folder" in side.errors.read_text()
    assert files.is_executable(Path("/usr/local/cuda/bin/nvcc")) is False  # the case's machine folder, empty here


# ---------------------------------------------------------------- the comparator


def result(side: str, records: list[dict[str, object]], stdout: str = "") -> trace.Result:
    return trace.Result(side=side, records=records, stdout=stdout, stderr="", status=0)


def query(*argv: str) -> dict[str, object]:
    return {
        "kind": "exec",
        "argv": list(argv),
        "cwd": "{WORK}",
        "env": [],
        "env_values": {},
        "stdin": "none",
        "stdout": "pipe",
        "stderr": "pipe",
    }


def test_compare_flags_extra_and_missing_queries() -> None:
    bash = result("bash", [query("docker", "info"), query("docker", "image", "inspect", "img")])
    pkg = result("package", [query("docker", "info"), query("docker", "image", "ls")])

    found = compare.compare(bash, pkg)

    assert not found.ok
    assert found.only_bash == [query("docker", "image", "inspect", "img")]
    assert found.only_package == [query("docker", "image", "ls")]
    assert "docker image inspect img" in found.report() and "docker image ls" in found.report()


def test_compare_accepts_equal_runs() -> None:
    same = [query("docker", "info")]
    assert compare.compare(result("bash", same, "x\n"), result("package", same, "x\n")).ok


def test_compare_flags_order_output_and_status() -> None:
    bash = result("bash", [query("a"), query("b")], "one\n")
    pkg = result("package", [query("b"), query("a")], "two\n")
    pkg.status = 1

    found = compare.compare(bash, pkg)

    assert not found.ok
    assert found.only_bash == [] and found.only_package == []  # the same calls, in another order
    assert "order" in found.report() and "stdout" in found.report() and "exit status" in found.report()


# The package takes the benchmark lock in a real install or start only (core.lock): `bench-lock` and `lock-held-env`
# tolerate its file and its variable there and nowhere else, so a stop, a status, a cleanup or any dry run that took
# it would be reported (checkpoint 2 review, F5).
LOCK_CASES = [
    (cases.Case(scenario="installed", action="start", args=("cybertiel", "llamacpp")), True),
    (cases.Case(scenario="installed", action="install", args=("cybertiel", "llamacpp")), True),
    (cases.Case(scenario="installed", action="start", args=("cybertiel", "llamacpp"), dry_run=True), False),
    (cases.Case(scenario="installed", action="install", args=("cybertiel", "llamacpp"), dry_run=True), False),
    (cases.Case(scenario="installed", action="stop"), False),
    (cases.Case(scenario="installed", action="stop", dry_run=True), False),
    (cases.Case(scenario="installed", action="status"), False),
    (cases.Case(scenario="installed", action="cleanup", args=("all",)), False),
]


@pytest.mark.parametrize(("case", "tolerated"), LOCK_CASES, ids=[case.id for case, _ in LOCK_CASES])
def test_a_lock_file_is_tolerated_only_where_the_package_takes_the_lock(case: cases.Case, tolerated: bool) -> None:
    lock = {"{BASE}/.bench.lock": {"change": "added", "type": "file", "size": 0}}
    package = trace.Result("package", [], "", "", 0, tree=lock)

    found = compare.compare(result("bash", []), package, case=case)

    assert found.ok == tolerated, found.report()
    assert found.applied == (["bench-lock"] if tolerated else [])
    if not tolerated:
        assert found.tree == ['{BASE}/.bench.lock: (unchanged) | {"change": "added", "size": 0, "type": "file"}']


@pytest.mark.parametrize(("case", "tolerated"), LOCK_CASES, ids=[case.id for case, _ in LOCK_CASES])
def test_the_held_lock_variable_is_tolerated_only_where_the_package_takes_the_lock(
    case: cases.Case, tolerated: bool
) -> None:
    held = {**query("docker", "info"), "env": ["PATH", "SPARK_LLM_LOCK_HELD"]}
    bash = result("bash", [{**query("docker", "info"), "env": ["PATH"]}])

    found = compare.compare(bash, result("package", [held]), case=case)

    assert found.ok == tolerated, found.report()
    if not tolerated:
        assert [record["env"] for record in found.only_package] == [["PATH", "SPARK_LLM_LOCK_HELD"]]


def test_a_scoped_difference_tolerates_nothing_without_a_case() -> None:
    lock = {"{BASE}/.bench.lock": {"change": "added", "type": "file", "size": 0}}

    assert not compare.compare(result("bash", []), trace.Result("package", [], "", "", 0, tree=lock)).ok


def test_normalize_masks_key_and_hostip(tmp_path: Path) -> None:
    key = "sk-local-" + secrets.token_hex(16)
    side = materialize.Side(tmp_path / "bash")
    tokens = trace.Tokens.of(side, key=key, pids={"4242": "vg"}, starts={"987654": "vg"})
    text = f"key {key} at http://{scenarios.HOSTIP}:8000 in {side.base}/x and {side.user}/y, pid 4242 started 987654"

    assert (
        tokens.normalize(text)
        == "key {KEY} at http://{HOSTIP}:8000 in {BASE}/x and {HOME}/y, pid {PID:vg} started 987654"
    )  # a start time is masked only in a PID file (test_pid_masking_touches_only_pids_and_start_times)
    masked = key not in tokens.normalize(f"Bearer {key}")  # a bool: a failure must not print the key
    assert masked


def test_pid_masking_touches_only_pids_and_start_times(tmp_path: Path) -> None:
    # A dummy's PID or start time may equal any other number of the run (a port, a context, a size, a time): only the
    # places a PID or start time is printed are masked.
    side = materialize.Side(tmp_path / "bash")
    tokens = trace.Tokens.of(side, pids={"8000": "vg"}, starts={"262144": "vg"})
    text = (
        "listen 0.0.0.0:8000, port 8000, 262144 ctx; veloGB10: running (pid 8000); session 8000; ps -o pid,args -s 8000"
    )
    assert tokens.normalize(text) == (
        "listen 0.0.0.0:8000, port 8000, 262144 ctx; veloGB10: running (pid {PID:vg}); session {PID:vg}; "
        "ps -o pid,args -s {PID:vg}"
    )
    fields = {"kind": ["exec"], "argv": ["pkill", "-TERM", "-s", "8000"], "cwd": ["/"], "stdin": ["none"],
              "stdout": ["pipe"], "stderr": ["pipe"]}  # fmt: skip
    assert trace.canonical(fields, tokens)["argv"] == ["pkill", "-TERM", "-s", "{PID:vg}"]
    fields["argv"] = ["docker", "run", "-p", "8000:8000", "--port", "8000", "--max-model-len", "262144"]
    assert trace.canonical(fields, tokens)["argv"] == fields["argv"]
    assert tokens.pid_file("8000 262144\n") == "{PID:vg} {START:vg}\n"
    assert tokens.normalize("8000 262144\n") == "8000 262144\n"


def test_temporary_files_left_behind_are_compared(tmp_path: Path) -> None:
    case = cases.Case(scenario="empty-home", action="eval", args=('printf x > "$TMPDIR/left-behind"',))
    result = harness.run_bash(case, tmp_path).check()
    assert result.tree["{SIDE}/tmp/left-behind"]["change"] == "added"


def test_intentional_differences_are_machine_readable_and_listed() -> None:
    source = tomllib.loads(compare.DIFFERENCES.read_text())
    ids = [item["id"] for item in source["difference"]]
    assert len(ids) == len(set(ids))
    assert {"clock-not-date", "http-client-no-proxy", "scrub-env-invalid-name", "two-invalid-settings-order"} <= set(
        ids
    )
    for item in source["difference"]:
        assert item["reason"] and "tolerates" in item
    # INTENTIONAL_DIFFERENCES.md is generated from differences.toml and kept in step with it
    assert (compare.HERE / "INTENTIONAL_DIFFERENCES.md").read_text() == compare.differences_markdown()


# A difference that names its scope (checkpoint 2 residual): a misspelt key would be read as no scope at all, widening
# the tolerance to every case, so loading differences.toml refuses any key it does not read, and a scope of the wrong
# type.
SCOPED = """[[difference]]
id = "scoped"
reason = "a scoped difference"
[difference.tolerates]
side = "package"
actions = ["start"]
dry_run = false
tree = ["{BASE}/.bench.lock"]
"""


@pytest.mark.parametrize(
    ("old", "new", "named"),
    [
        ("actions =", "action =", "'action'"),
        ("dry_run =", "dryrun =", "'dryrun'"),
        ("tree =", "trees =", "'trees'"),
        ('reason = "a scoped difference"', 'reason = "a scoped difference"\nreasons = "x"', "'reasons'"),
        ('actions = ["start"]', 'actions = "start"', "actions"),
        ("dry_run = false", 'dry_run = "false"', "dry_run"),
        ('side = "package"', 'side = "packages"', "side"),
    ],
)
def test_a_differences_file_with_an_unknown_key_or_scope_is_refused(
    old: str, new: str, named: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "differences.toml"
    monkeypatch.setattr(compare, "DIFFERENCES", path)
    path.write_text(SCOPED)
    assert [item["id"] for item in compare.differences()] == ["scoped"]

    path.write_text(SCOPED.replace(old, new, 1))
    with pytest.raises(ValueError, match=r"^differences.toml, scoped: ") as raised:
        compare.differences()
    assert named in str(raised.value)


def test_comparator_fed_by_the_real_runners_agrees_on_list(tmp_path: Path) -> None:
    case = cases.Case(scenario="installed", action="list")
    found = compare.compare(harness.run_bash(case, tmp_path / "b"), package_runner.run(case, tmp_path / "p"), case=case)
    assert found.ok, found.report()


def test_comparator_fed_by_the_real_runners_reports_the_oracles_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A package that does nothing (its main replaced: no case has to stay unlanded for this, Task 22 landed the one it
    # used): the comparator must name the oracle's queries the package did not make (cybench_setup's preflight:
    # need_docker, then df).
    def main(argv: list[str], *, env: object, ports: object) -> int:
        return 0

    monkeypatch.setattr(package_runner, "_main", main)
    case = cases.Case(scenario="bash-server-running", action="cybench-setup")
    found = compare.compare(harness.run_bash(case, tmp_path / "b"), package_runner.run(case, tmp_path / "p"), case=case)

    assert not found.ok
    oracle_only = [" ".join(r["argv"]) for r in found.only_bash if r["kind"] == "exec"]
    assert "docker info" in oracle_only
    assert any(argv.startswith("df -BG --output=avail ") for argv in oracle_only)
    assert found.only_package == []


# ---------------------------------------------------------------- scenarios


def missing_for_all(scenario_name: str, tmp_path: Path) -> dict[str, str]:
    """The oracle's own missing_for for every build of its MODELS table, run on the materialized scenario."""
    builds = [f"{model}:{engine}" for model, engine in cases.oracle_builds()]
    script = "; ".join(f'printf "%s\\036" "$(missing_for {b.split(":")[0]} {b.split(":")[1]})"' for b in builds)
    found = harness.run_bash(cases.Case(scenario=scenario_name, action="eval", args=(script,)), tmp_path)
    found.check()
    answers = found.stdout.split("\x1e")[:-1]
    assert len(answers) == len(builds), found.describe()
    return dict(zip(builds, answers, strict=True))


def test_installed_scenario_is_installed_for_the_oracle(tmp_path: Path) -> None:
    missing = missing_for_all("installed", tmp_path)
    assert {build: text for build, text in missing.items() if text} == {}


@pytest.mark.parametrize(
    ("scenario_name", "broken"),
    [
        ("engine-missing", {"tensorfold", "velogb10", "polystrata", "strata", "vllm-flash", "vllm-myllmbox"}),
        ("image-missing", {"vllm", "llamacpp", "vllm-flash", "vllm-myllmbox", "sglang"}),
    ],
)
def test_broken_scenarios_are_missing_something_for_the_oracle(
    scenario_name: str, broken: set[str], tmp_path: Path
) -> None:
    missing = missing_for_all(scenario_name, tmp_path)
    for build, text in missing.items():
        assert bool(text) == (build.split(":")[1] in broken), (build, text)


def test_stale_pack_scenario_breaks_only_the_packs(tmp_path: Path) -> None:
    missing = missing_for_all("stale-pack", tmp_path)
    stale = {build: text for build, text in missing.items() if text}
    assert set(stale) == {
        "flashnext:polystrata",
        "flashnext-abl:polystrata",
        "deepseek41:strata",
        "deepseek41-abl:strata",
    }
    assert all("pack of" in text for text in stale.values())


def test_every_scenario_loads_and_compiles(tmp_path: Path) -> None:
    for name in scenarios.names():
        found = scenarios.load(name)
        assert found.name == name
        world.compile_world(cases.Case(scenario=name, action="status"), materialize.Side(tmp_path / name))


# ---------------------------------------------------------------- the case list


def test_xfail_reason_names_a_task() -> None:
    every = cases.all_cases()
    assert len(every) == len({case.id for case in every})
    for case in every:
        assert case.owner in cases.TASKS, case.id
        mark = case.mark()
        if case.owner in cases.LANDED:
            assert mark is None, case.id
        else:
            assert mark is not None and mark.kwargs["strict"] is True, case.id
            assert mark.kwargs["raises"] is compare.ParityMismatch
            assert re.fullmatch(rf"Task {case.owner} \(.+\) has not landed: .+", mark.kwargs["reason"]), case.id


# The stale-pid-<engine> scenarios (one per engine that starts native processes, each holding only its own PID
# files) and the task that owns their stop: the engine's own (ruling CP2-4).
STALE_PID_OWNERS = {"polystrata": 19, "strata": 20, "tensorfold": 18, "velogb10": 13, "sglang": 15}


@pytest.mark.parametrize(("engine", "task"), STALE_PID_OWNERS.items())
def test_a_stop_is_owned_by_the_engines_whose_pid_files_the_scenario_holds(
    engine: str, task: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # cases._engines_running matches each engine's declared PID files (engine.toml, every `paths` key ending in
    # pid_file), a running server's and a stale one in the tree alike: `.polystrata.pid` is PolyStrata's, never
    # Strata's (checkpoint 2 review, F2 and its note)
    for dry in (False, True):
        stale = cases.Case(scenario=f"stale-pid-{engine}", action="stop", dry_run=dry)
        assert cases._engines_running(stale) == {engine}
        assert stale.owner == task == cases.ENGINE_TASK[engine]
    assert cases.Case(scenario=f"stale-pid-{engine}", action="status").owner == 20  # status needs every engine
    assert cases._engines_running(cases.Case(scenario="bash-server-running", action="stop")) == {"velogb10"}
    elsewhere = small_scenario(tree=[{"path": "{HOME}/.strata.pid", "content": "4194304 1\n"}])
    monkeypatch.setattr(cases.Case, "scenario_spec", lambda self: elsewhere)
    assert cases._engines_running(cases.Case(scenario="test", action="stop")) == set()  # not the state folder's


def test_every_engine_with_a_pid_file_has_its_stale_pid_scenario() -> None:
    declared = set(cases._pid_file_engines().values())
    assert declared == set(STALE_PID_OWNERS)
    assert {name for name in scenarios.names() if name.startswith("stale-pid-")} == {
        f"stale-pid-{engine}" for engine in declared
    }
    for engine in declared:  # only that engine's own PID files, every one of them
        scenario = scenarios.load(f"stale-pid-{engine}")
        mine = {path for path, owner in cases._pid_file_engines().items() if owner == engine}
        assert {entry.path for entry in scenario.tree} == mine and scenario.servers == []


def test_cases_run_both_locales() -> None:
    """Both locales, and a recorded scenario's own (the machine's LANG as recorded: the Spark spells it en_US.utf8)."""
    recorded = {cases.recorded_settings(name)["locale"] for name in scenarios.recorded_names()}
    synthetic = {case.locale for case in cases.all_cases() if case.scenario not in scenarios.recorded_names()}
    assert synthetic == {"en_US.UTF-8", "C"}
    assert {case.locale for case in cases.all_cases()} == synthetic | recorded


def test_no_variant_sets_two_invalid_engine_values() -> None:
    for case in cases.all_cases():
        invalid = [name for name, value in case.env.items() if cases.is_invalid(name, value)]
        assert len(invalid) <= 1, case.id


def test_settings_variants_cover_ps_repo_and_ctx_over_each_engines_limit() -> None:
    every = cases.all_cases()
    ps_repo = [c for c in every if c.variant == "ps-repo" and c.action == "install"]
    assert {c.args for c in ps_repo} == {b for b in cases.BUILDS if b[1] == "polystrata"}
    assert all(c.scenario == "empty-home" and c.owner == 19 for c in ps_repo)
    capped = {"strata", "velogb10", "vllm-flash", "vllm-myllmbox", "sglang"}  # spark-llm.sh 1526-1539
    over = [c for c in every if c.variant == "ctx-over-limit"]
    assert {c.args[1] for c in over} == capped
    for c in over:
        assert c.owner == cases.ENGINE_TASK[c.args[1]]
        assert int(c.env["CTX"]) > {"strata": 1048576, "sglang": 1048576}.get(c.args[1], 262144)
    just_over = [c for c in every if c.variant == "ctx-just-over-262144"]
    assert {c.args[1] for c in just_over} == {"velogb10", "vllm-flash", "vllm-myllmbox", "strata", "sglang"}


def test_ps_repo_reaches_the_run_config_of_a_polystrata_start(tmp_path: Path) -> None:
    # spark-llm.sh 1580: a start writes ps_repo=$PS_REPO into .active.json; the variant covers it, owned by Task 19
    starts = [c for c in cases.all_cases() if c.variant == "ps-repo" and c.action == "start"]
    assert {c.args for c in starts} == {b for b in cases.BUILDS if b[1] == "polystrata"}
    assert all(c.scenario == "installed" and c.owner == 19 for c in starts)
    case = next(c for c in starts if c.args == ("flashnext", "polystrata"))
    result = harness.run_bash(case, tmp_path).check()
    assert result.status == 0 and "Ready: " in result.stdout.splitlines()[-1]
    assert '"ps_repo": "https://example.invalid/PolyStrata.git"' in str(result.tree["{BASE}/.active.json"]["content"])


@pytest.mark.parametrize("answer", ["y\n", "Y", " y \n", "\ty\t\n", "n\n", "", "yes\n", "y y\n", "\ny\n"])
def test_a_cases_answer_confirms_as_the_oracles_read_does(answer: str) -> None:
    # confirm (spark-llm.sh 198): `read -r -p ... a` then `[[ "$a" =~ ^[Yy]$ ]]`; cases._confirms decides the owner of
    # a cleanup without --yes from the case's input
    script = 'read -r a; [[ "$a" =~ ^[Yy]$ ]]'
    bash = subprocess.run(["/bin/bash", "-c", script], input=answer, text=True, capture_output=True, check=False)

    assert cases._confirms(answer) == (bash.returncode == 0)


def test_the_oracles_cleanup_all_stops_when_home_is_unset(tmp_path: Path) -> None:
    # Bash 5.2 leaves HOME unset when the environment has none, and set -u stops the oracle's `cleanup all` at its
    # guard (spark-llm.sh 1838) before anything is removed: what tests/unit/test_lifecycle.py's
    # test_cleanup_all_refuses_home_when_home_is_unset holds the package to (the Mac's bash 3.2 goes on there).
    case = cases.Case(scenario="installed", action="eval", args=("unset HOME; YES=1; cleanup all",))
    result = harness.run_bash(case, tmp_path).check()

    assert result.status == 1
    assert result.stderr.endswith(": HOME: unbound variable\n")
    assert (result.stdout, result.records, result.tree) == ("", [], {})


def test_the_oracles_leaked_mktemp_file_is_an_intentional_difference(tmp_path: Path) -> None:
    # aider-polyglot.sh 223-224: `tmp=$(mktemp)`, then model_settings dies on a refused setting and leaves the file
    case = next(c for c in cases.all_cases() if c.id == AIDER_REFUSED)
    bash = harness.run_bash(case, tmp_path).check()
    leaked = [path for path in bash.tree if path.startswith("{SIDE}/tmp/")]
    assert len(leaked) == 1 and bash.tree[leaked[0]]["change"] == "added"

    kept, applied = compare.tolerate(bash, compare.differences(), case=case)
    assert applied == ["oracle-mktemp-leak"] and not any(path.startswith("{SIDE}/tmp/") for path in kept.tree)
    package = trace.Result("package", [], "", "", 1, tree=dict(bash.tree))
    assert compare.tolerate(package, compare.differences(), case=case)[1] == []  # the package may not leak one
    # only the case its reason names: an Aider --run refusal (a leak anywhere else is reported)
    for action in ("aider-setup", "stop"):
        other = cases.Case(scenario="bash-server-running", action=action)
        assert compare.tolerate(bash, compare.differences(), case=other)[1] == []


AIDER_REFUSED = "bash-server-running-aider-thinking-invalid-aider-run-2-real-en_US.UTF-8"


def test_norecursedirs_keeps_build_and_dist_folders() -> None:
    options = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]
    assert {"build", "dist", "venv"}.isdisjoint(options["norecursedirs"])
    assert ".*" in options["norecursedirs"]
