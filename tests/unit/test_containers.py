"""Containers: the Docker side of the model servers (spark-llm.sh need_docker 245-248, the pulls 293-294, 1188 and 1265,
the image checks 1304-1351, wait_ready's liveness and cleanup 1435-1444, vf_alive 1159-1162, legacy_names and
our_containers 1460-1467, stop_all's sweep 1471-1473, write_active's image_id 1573-1600).

Every query is checked against the oracle twice: its argv is the one the oracle's code runs, answered in the tests
from the recording of the Spark (tests/parity/scenarios/spark/answers.jsonl, where the oracle asked it), and its
reading of the answer is the oracle's own function run in bash with `docker` replaced (oracle_shell)."""

import json
from pathlib import Path
from typing import Any

import pytest

from spark_llm.core.containers import BASH_TOOL_MODELS, LABEL, Containers, legacy_names
from spark_llm.errors import CommandFailed, EngineExited, SparkLlmError
from spark_llm.ports import Quiet
from tests.fakes import ConsoleLine, FakeCommands, RunCall
from tests.integration.test_containers import BUSYBOX, OwnContainers
from tests.unit.machine import Machine, machine, registry
from tests.unit.oracle_shell import oracle_calls, oracle_registry

ANSWERS = Path(__file__).resolve().parents[1] / "parity" / "scenarios" / "spark" / "answers.jsonl"
DOCKER = {"docker": "/usr/bin/docker"}
PS_ALL = ["docker", "ps", "-a", "--format", "{{.Names}}"]
PS_LABELED = ["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"]
IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda13"

# `docker`, replaced for the oracle's functions: it answers our_containers' two queries from the environment.
PRELUDE = r"""
docker(){
  case "$*" in
    "ps -a --format {{.Names}}") printf '%s' "$ALL"; return "${ALL_RC:-0}" ;;
    "ps -a --filter label=spark-llm=1 --format {{.Names}}") printf '%s' "$LABELED"; return "${LABELED_RC:-0}" ;;
    *) echo "unexpected docker $*" >&2; return 99 ;;
  esac
}
"""


def docker_machine(*, dry_run: bool = False) -> tuple[Containers, Machine]:
    m = machine({"PATH": "/usr/bin", "USER": "ada"}, dry_run=dry_run, which=DOCKER)
    return Containers(m.ctx), m


def recorded() -> list[dict[str, Any]]:
    """The docker queries the oracle made on the Spark, with their answers (argv, stdout, stderr, status)."""
    records = [json.loads(line) for line in ANSWERS.read_text().splitlines() if line.strip()]
    return [record for record in records if record["argv"][0] == "docker"]


# ---------------------------------------------------------------- our containers


def test_label_is_the_oracles() -> None:
    assert LABEL == "spark-llm=1"  # docker run --label spark-llm=1 (1273, 1496, 1513), our_containers' filter (1465)


def test_legacy_names_match_the_oracle() -> None:
    [(status, oracle)] = oracle_calls(["legacy_names"])

    assert status == 0
    assert legacy_names() == oracle.split("\n")
    assert legacy_names()[:2] == ["llm-qwen", "llm-cybertiel"]
    assert sorted(BASH_TOOL_MODELS) == sorted(oracle_registry(registry()).models)  # the Bash tool's models, frozen


def test_a_model_added_since_adds_no_legacy_name() -> None:
    # Older versions of the script started only the Bash tool's models without the label (review of Task 32, I3): a
    # model added since has no legacy name, so an unlabeled container of its name is someone else's, left alone.
    added = sorted(set(registry().models) - set(BASH_TOOL_MODELS))
    containers, m = docker_machine()
    m.commands.answer(PS_ALL, "".join(f"llm-{model}\n" for model in added) + "llm-qwen27b\n")
    m.commands.answer(PS_LABELED, "")

    assert added  # the Qwen4 models of Task 32, at least
    assert not {f"llm-{model}" for model in added} & set(legacy_names())
    assert containers.ours() == ["llm-qwen27b"]


def test_ours_includes_legacy_names() -> None:
    # Containers older versions started without the label count as ours by name (llm-qwen, llm-<model>), next to
    # every labeled container; a container of someone else's (or an llm-* name of no model) never does.
    containers, m = docker_machine()
    m.commands.answer(PS_ALL, "llm-qwen\nweb\nllm-flashnext\nqwen38-flash-next\nllm-notamodel\nspark-llm-it-1\n")
    m.commands.answer(PS_LABELED, "qwen38-flash-next\nspark-llm-it-1\n")

    ours = containers.ours()

    assert ours == ["llm-flashnext", "llm-qwen", "qwen38-flash-next", "spark-llm-it-1"]
    assert [query.argv for query in m.commands.queries] == [PS_ALL, PS_LABELED]


@pytest.mark.parametrize(
    ("all_names", "labeled", "labeled_rc"),
    [
        ("llm-qwen\nweb\nllm-flashnext\nqwen38-flash-next\nllm-notamodel\n", "qwen38-flash-next\n", 0),
        ("llm-qwen27b\nllm-qwen27b-abl\nllm-qwen27b\n", "llm-qwen27b-abl\nother\n", 0),  # duplicates: once each
        ("", "", 0),  # no container at all
        ("llm-cybertiel\n", "", 1),  # the labeled query failing counts for nothing
        ("llm-deepseek41\n", "x\ny\n", 1),  # ... and what it printed before failing still counts (|| true)
    ],
)
def test_ours_reads_docker_as_our_containers_does(all_names: str, labeled: str, labeled_rc: int) -> None:
    containers, m = docker_machine()
    m.commands.answer(PS_ALL, all_names)
    m.commands.answer(PS_LABELED, labeled, returncode=labeled_rc)
    env = {"ALL": all_names, "LABELED": labeled, "LABELED_RC": str(labeled_rc)}
    [(status, oracle)] = oracle_calls(["our_containers"], env=env, prelude=PRELUDE)

    assert status == 0
    assert containers.ours() == oracle.split()


def test_ours_is_empty_when_docker_cannot_list() -> None:
    # `all=$(docker ps -a ...) || return 0`: nothing, and the labeled query is never asked.
    containers, m = docker_machine()
    m.commands.answer(PS_ALL, "", stderr="Cannot connect to the Docker daemon\n", returncode=1)
    [(status, oracle)] = oracle_calls(["our_containers"], env={"ALL": "llm-qwen\n", "ALL_RC": "1"}, prelude=PRELUDE)

    assert containers.ours() == []
    assert (status, oracle) == (0, "")
    assert [query.argv for query in m.commands.queries] == [PS_ALL]


# ---------------------------------------------------------------- one container


def test_running_is_state_running_true() -> None:
    containers, m = docker_machine()
    inspect = ["docker", "inspect", "--type", "container", "-f", "{{.State.Running}}"]
    m.commands.answer([*inspect, "llm-qwen"], "true\n")
    m.commands.answer([*inspect, "llm-gone"], "false\n")
    m.commands.answer([*inspect, "llm-none"], "", stderr="Error: No such container: llm-none\n", returncode=1)

    assert containers.running("llm-qwen") is True
    assert containers.running("llm-gone") is False
    assert containers.running("llm-none") is False


def test_state_is_status_and_restart_count() -> None:
    # vf_alive: s=$(docker inspect --type container -f '{{.State.Status}} {{.RestartCount}}' "$1" 2>/dev/null)
    #   || return 1
    containers, m = docker_machine()
    inspect = ["docker", "inspect", "--type", "container", "-f", "{{.State.Status}} {{.RestartCount}}"]
    m.commands.answer([*inspect, "llm-flashnext-abl"], "restarting 1\n")
    m.commands.answer([*inspect, "llm-none"], "", stderr="Error: No such container: llm-none\n", returncode=1)

    assert containers.state("llm-flashnext-abl") == "restarting 1"
    assert containers.state("llm-none") == ""


def test_remove_is_stop_alls_run_q() -> None:
    # stop_all: `run -q docker rm -f "$c"`: its stdout (the name) dropped, its stderr shown, a failure ends the run.
    containers, m = docker_machine()
    m.commands.run_returns(["docker", "rm", "-f", "llm-gone"], 1)

    containers.remove("llm-qwen")
    with pytest.raises(CommandFailed):
        containers.remove("llm-gone")

    assert m.commands.runs[0] == RunCall(
        ["docker", "rm", "-f", "llm-qwen"], None, None, None, None, False, Quiet.STDOUT, True
    )


def test_remove_silently_is_the_liveness_cleanup() -> None:
    # wait_ready: `docker rm -f "$c" >/dev/null 2>&1 || true`: nothing shown, a failure ignored.
    containers, m = docker_machine()
    m.commands.run_returns(["docker", "rm", "-f", "llm-gone"], 1)

    containers.remove("llm-gone", silent=True)

    assert m.commands.runs == [
        RunCall(["docker", "rm", "-f", "llm-gone"], None, None, None, None, False, Quiet.ALL, False)
    ]


def test_remove_under_dry_run_prints_its_line() -> None:
    containers, m = docker_machine(dry_run=True)

    containers.remove("llm-qwen")

    assert m.console.lines == [ConsoleLine("info", "+ docker rm -f llm-qwen")]
    assert m.commands.runs == []


def test_show_logs_leaves_both_streams_on_the_terminals_stdout() -> None:
    # `docker logs --tail 60 "$c" 2>&1 || true` (spark-llm.sh 1435-1442): not read back; docker writes the container's
    # stdout and stderr to the terminal's stdout as one stream, as it writes them, whatever its status.
    containers, m = docker_machine()
    logs = ["docker", "logs", "--tail", "60", "llm-qwen"]
    m.commands.answer(logs, "loading weights\n", stderr="CUDA error: out of memory")
    m.commands.answer(["docker", "logs", "--tail", "60", "llm-none"], stderr="Error: No such container\n", returncode=1)

    containers.show_logs("llm-qwen", 60)
    containers.show_logs("llm-none", 60)

    assert [(c.argv, c.show_stdout, c.stderr_to_stdout) for c in m.commands.queries] == [
        (logs, True, True), (["docker", "logs", "--tail", "60", "llm-none"], True, True),
    ]  # fmt: skip
    assert m.console.lines == [
        ConsoleLine("out", "loading weights\nCUDA error: out of memory"),
        ConsoleLine("out", "Error: No such container\n"),
    ]


def test_show_status_is_statuss_listing_and_fails_as_set_e_does() -> None:
    # status's `docker ps -a --filter "name=^/?$c\$" --format '  {{.Names}}  {{.Status}}  {{.Image}}'` (spark-llm.sh
    # 1632): docker prints the line and its errors itself; a failure ends the run with its status (set -e)
    containers, m = docker_machine()
    listing = ["--format", "  {{.Names}}  {{.Status}}  {{.Image}}"]
    shown = "  llm-qwen  Up 2 hours  img\n"
    m.commands.answer(["docker", "ps", "-a", "--filter", "name=^/?llm-qwen$", *listing], shown)
    m.commands.answer(["docker", "ps", "-a", "--filter", "name=^/?llm-x$", *listing], stderr="denied\n", returncode=1)

    containers.show_status("llm-qwen")
    with pytest.raises(CommandFailed) as raised:
        containers.show_status("llm-x")

    assert (raised.value.returncode, raised.value.stderr, raised.value.shown) == (1, "", True)
    assert [(c.show_stdout, c.show_stderr) for c in m.commands.queries] == [(True, True), (True, True)]
    assert m.console.lines == [ConsoleLine("out", shown), ConsoleLine("err", "denied\n")]


# ---------------------------------------------------------------- images


def test_image_present_is_image_inspects_status() -> None:
    containers, m = docker_machine()
    m.commands.answer(["docker", "image", "inspect", IMAGE], '[{"Id": "sha256:1"}]\n')
    m.commands.answer(
        ["docker", "image", "inspect", "missing:1"], "[]\n", stderr="Error: No such image\n", returncode=1
    )

    assert containers.image_present(IMAGE) is True
    assert containers.image_present("missing:1") is False


def test_image_id_is_what_inspect_prints() -> None:
    # "image_id=$(docker image inspect -f '{{.Id}}' "$IMG" 2>/dev/null || true)": stdout, trailing newlines dropped,
    # whatever the status.
    containers, m = docker_machine()
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], "sha256:653a\n\n")
    m.commands.answer(["docker", "image", "inspect", "-f", "{{.Id}}", "gone:1"], "[]\n", returncode=1)

    assert containers.image_id(IMAGE) == "sha256:653a"
    assert containers.image_id("gone:1") == "[]"


def test_pull_always_runs_docker_pull() -> None:
    # install_model: `run docker pull "$VLLM_IMAGE"` (293), `run docker pull "$LLAMA_IMAGE"` (294)
    containers, m = docker_machine()

    containers.pull(IMAGE)

    assert [run.argv for run in m.commands.runs] == [["docker", "pull", IMAGE]]
    assert m.commands.queries == []


def test_pull_if_absent_says_when_the_image_is_there() -> None:
    # sg_install, vm_install: `if docker image inspect "$IMG" >/dev/null 2>&1; then say "Image $IMG already pulled";
    # else run docker pull "$IMG"; fi`
    containers, m = docker_machine()
    m.commands.answer(["docker", "image", "inspect", "have:1"], "[{}]\n")
    m.commands.answer(["docker", "image", "inspect", "lack:1"], "[]\n", returncode=1)

    containers.pull("have:1", if_absent=True)
    containers.pull("lack:1", if_absent=True)

    assert m.console.lines == [ConsoleLine("say", "Image have:1 already pulled")]
    assert [run.argv for run in m.commands.runs] == [["docker", "pull", "lack:1"]]


def test_pull_under_dry_run_prints_its_line() -> None:
    containers, m = docker_machine(dry_run=True)
    m.commands.answer(["docker", "image", "inspect", "lack:1"], "[]\n", returncode=1)

    containers.pull("lack:1", if_absent=True)

    assert m.console.lines == [ConsoleLine("info", "+ docker pull lack:1")]


# ---------------------------------------------------------------- need_docker


def test_need_docker_passes_when_the_daemon_answers() -> None:
    containers, m = docker_machine()
    m.commands.answer(["docker", "info"], "Server Version: 28.5.1\n")

    containers.need_docker()

    assert [query.argv for query in m.commands.queries] == [["docker", "info"]]


def test_need_docker_messages_match_the_oracle() -> None:
    missing = machine({"PATH": "/usr/bin", "USER": "ada"})  # no docker installed
    containers, m = docker_machine()
    m.commands.answer(["docker", "info"], stderr="permission denied\n", returncode=1)
    oracle = oracle_calls(
        ["need(){ return 0; }; docker(){ return 1; }; need_docker", "command(){ return 1; }; need_docker"],
        env={"USER": "ada"},
    )

    with pytest.raises(SparkLlmError) as no_daemon:
        containers.need_docker()
    with pytest.raises(SparkLlmError) as no_docker:
        Containers(missing.ctx).need_docker()

    assert [f"error: {no_daemon.value}", f"error: {no_docker.value}"] == [output for _, output in oracle]
    assert [status for status, _ in oracle] == [1, 1]
    assert missing.commands.queries == []  # `need docker` first: docker info is not asked


# ---------------------------------------------------------------- the recording


def test_queries_are_the_oracles_as_recorded_on_the_spark() -> None:
    # Every query a Containers method makes for a recorded image or container is one the oracle made on the Spark
    # (FakeCommands answers only an exact argv), and the answer reads as the oracle read it.
    containers, m = docker_machine()
    records = recorded()
    argvs: list[list[str]] = [record["argv"] for record in records]
    for argv, record in zip(argvs, records, strict=True):
        m.commands.answer(argv, record["stdout"], stderr=record["stderr"], returncode=record["status"], repeat=True)
    present = [argv[3] for argv in argvs if argv[:3] == ["docker", "image", "inspect"] and len(argv) == 4]
    with_id = [argv[5] for argv in argvs if argv[:5] == ["docker", "image", "inspect", "-f", "{{.Id}}"]]

    containers.need_docker()
    assert all(containers.image_present(image) for image in present)
    assert all(containers.image_id(image).startswith("sha256:") for image in with_id)
    assert containers.ours() == ["qwen38-flash-next"]

    assert len(present) == 5 and len(with_id) == 6
    assert {tuple(query.argv) for query in m.commands.queries} <= {tuple(argv) for argv in argvs}


# ---------------------------------------------------------------- the integration test's own containers

# tests/integration/test_containers.py may remove only containers its own `docker run` created (ruling R10-4): it
# records the ID `docker run -d` printed, only once the run succeeded, and removes by that ID.
OWN = "spark-llm-it-0123456789ab"
CONTAINER_ID = "c0ffee" * 10 + "c0ff"


def own_run(name: str, script: str) -> list[str]:
    return ["docker", "run", "-d", "--name", name, "--label", LABEL, BUSYBOX, "sh", "-c", script]


def test_own_containers_remove_nothing_when_their_run_fails() -> None:
    # A container of that name is already there (a leftover of an earlier run, say): docker run refuses with 125 and
    # creates nothing, so the teardown must not remove the one that was there.
    commands = FakeCommands()
    conflict = f'docker: Error response from daemon: Conflict. The container name "/{OWN}" is already in use.\n'
    commands.answer(own_run(OWN, "sleep 600"), stderr=conflict, returncode=125)
    own = OwnContainers(commands)

    with pytest.raises(AssertionError, match="docker run failed"):
        own.start(OWN, "sleep 600")
    own.remove_all()

    assert own.ids == []
    assert [query.argv[:2] for query in commands.queries] == [["docker", "run"]]  # no docker rm at all
    assert commands.runs == []


def test_own_containers_remove_by_the_id_their_run_printed() -> None:
    commands = FakeCommands()
    commands.answer(own_run(OWN, "sleep 600"), f"{CONTAINER_ID}\n")
    commands.answer(["docker", "rm", "-f", CONTAINER_ID], f"{CONTAINER_ID}\n")
    own = OwnContainers(commands)

    assert own.start(OWN, "sleep 600") == CONTAINER_ID
    own.remove_all()

    assert [query.argv for query in commands.queries][1:] == [["docker", "rm", "-f", CONTAINER_ID]]  # never by name
    assert commands.unused() == []


def test_own_containers_record_nothing_from_a_run_that_printed_no_id() -> None:
    commands = FakeCommands()
    commands.answer(own_run(OWN, "true"), "WARNING: something\n")
    own = OwnContainers(commands)

    with pytest.raises(AssertionError, match="no container ID"):
        own.start(OWN, "true")
    own.remove_all()

    assert own.ids == []
    assert len(commands.queries) == 1


def test_check_running_is_the_liveness_check_of_a_container_left_in_place() -> None:
    # wait_ready for vllm and llamacpp (spark-llm.sh 1435): `[ "$(docker inspect --type container -f
    # '{{.State.Running}}' "$c" 2>/dev/null)" = true ] || { docker logs --tail 60 "$c" 2>&1 || true; die "container
    # $c exited"; }`. The check shows and removes nothing itself: the tail is EngineExited's, and there is no cleanup.
    m = machine()
    inspect = ["docker", "inspect", "--type", "container", "-f", "{{.State.Running}}", "llm-x"]
    logs = ["docker", "logs", "--tail", "60", "llm-x"]
    m.commands.answer(inspect, "true\n")
    m.commands.answer(inspect, "false\n")
    m.commands.answer(logs, "loading\n", stderr="CUDA error")
    containers = Containers(m.ctx)

    containers.check_running("llm-x")
    with pytest.raises(EngineExited) as raised:
        containers.check_running("llm-x")
    assert (raised.value.message, raised.value.cleanup) == ("container llm-x exited", None)
    assert m.console.lines == [] and m.commands.runs == []
    assert raised.value.show_tail is not None
    raised.value.show_tail()

    assert m.console.lines == [ConsoleLine("out", "loading\nCUDA error")]
    shown = m.commands.queries[-1]
    assert (shown.argv, shown.stderr_to_stdout, shown.show_stdout) == (logs, True, True)


@pytest.mark.parametrize("engine_cleanup", [True, False], ids=["and-the-engines", "alone"])
def test_check_running_with_remove_removes_the_container_after_its_logs_then_cleans_up(engine_cleanup: bool) -> None:
    # wait_ready for vllm-myllmbox and sglang (spark-llm.sh 1438-1444): after the logs, `docker rm -f "$c" >/dev/null
    # 2>&1 || true` (nothing shown, a failure ignored), then what else the engine stops (sg_stop_proxy), then
    # `container $c exited (removed)`. The check itself still shows, removes and stops nothing.
    m = machine()
    inspect = ["docker", "inspect", "--type", "container", "-f", "{{.State.Running}}", "llm-x"]
    rm = ["docker", "rm", "-f", "llm-x"]
    events: list[str] = []
    m.commands.answer(inspect, "false\n")
    m.commands.answer(["docker", "logs", "--tail", "60", "llm-x"], "loading\n")
    m.commands.run_returns(rm, 1, effect=lambda: events.append("rm"))  # a failing removal is ignored
    cleanup = (lambda: events.append("engine")) if engine_cleanup else None

    with pytest.raises(EngineExited) as raised:
        Containers(m.ctx).check_running("llm-x", remove=True, cleanup=cleanup)
    assert raised.value.message == "container llm-x exited (removed)"
    assert (m.console.lines, m.commands.runs, events) == ([], [], [])
    assert raised.value.show_tail is not None and raised.value.cleanup is not None
    raised.value.show_tail()
    raised.value.cleanup()

    assert m.console.lines == [ConsoleLine("out", "loading\n")]
    assert m.commands.runs == [RunCall(rm, None, None, None, None, False, Quiet.ALL, False)]
    assert events == (["rm", "engine"] if engine_cleanup else ["rm"])


# vf_alive's docker, replaced: it prints STATE (the container's status and restart count) and exits RC.
VF_PRELUDE = 'docker(){ [ -n "${STATE:-}" ] && printf "%s\\n" "$STATE"; return "${RC:-0}"; }'
VF_STATES = ["running 0", "running 2", "running 3", "restarting 1", "restarting 2", "restarting 3", "exited 0",
             "created 0", "gone"]  # fmt: skip


@pytest.mark.parametrize("state", VF_STATES)
def test_check_running_with_restarts_allowed_is_vf_alive(state: str) -> None:
    # vllm-flash (spark-llm.sh 1159-1162, 1437): running or being restarted by its restart policy, at most twice; a
    # container docker cannot inspect is gone. Gone: its logs, then removed (silently), `container <c> exited
    # (removed)`.
    m = machine()
    inspect = ["docker", "inspect", "--type", "container", "-f", "{{.State.Status}} {{.RestartCount}}", "llm-x"]
    gone = state == "gone"
    m.commands.answer(inspect, "" if gone else f"{state}\n", returncode=1 if gone else 0)
    [(status, _)] = oracle_calls(["vf_alive llm-x"], {"STATE": "" if gone else state, "RC": "1" if gone else "0"},
                                 prelude=VF_PRELUDE)  # fmt: skip

    if status == 0:
        Containers(m.ctx).check_running("llm-x", remove=True, restarts_allowed=2)
    else:
        with pytest.raises(EngineExited) as raised:
            Containers(m.ctx).check_running("llm-x", remove=True, restarts_allowed=2)
        assert raised.value.message == "container llm-x exited (removed)"
        assert raised.value.cleanup is not None
    assert [call.argv for call in m.commands.queries] == [inspect]  # never {{.State.Running}}
    assert state.split()[0] in ("running", "restarting") or status != 0
