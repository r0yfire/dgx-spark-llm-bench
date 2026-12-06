"""Every build's lifecycle on the real Spark (design, Verification on the Spark): an install that downloads nothing,
a start, the harness's own key probes, status, and a stop that leaves nothing running as the design defines it.

The builds run one after the other in registry order (tests/spark/conftest.py), each install, start and stop through
the package as a program, with the canaries in its environment, on the tier's state folder and ports (a scratch state
and free ports unless SPARK_LLM_SPARK_TESTS_HOME and SPARK_LLM_SPARK_TESTS_PORTS say otherwise)."""

import pytest

from tests.spark import observe, session
from tests.spark.session import Served, Spark, Target

TARGETS = session.tier_targets()


@pytest.mark.parametrize("target", TARGETS, ids=lambda target: target.id)
def test_install_downloads_nothing(spark: Spark, target: Target) -> None:
    """An install of an installed build leaves its model tree as it was (every file's size, mtime and inode), adds or
    changes no large file in its engine's folders, and receives less than SPARK_LLM_SPARK_RX_LIMIT_MB over the network
    (the registry and Hub checks, nothing more). A build that is not installed is a failure, never installed here: a
    dry-run start first says whether anything is missing (review of Task 29, F5)."""
    trees, engine_trees = target.trees(spark.home), target.engine_trees(spark.home)
    before = {tree: observe.tree_state(tree) for tree in trees}
    engine_before = {tree: observe.tree_state(tree) for tree in engine_trees}
    dry = spark.command("--dry-run", "start", target.model, "--engine", target.engine, timeout=600)
    missing = session.not_installed(dry.output)
    if missing or not all(before.values()):
        pytest.fail(
            f"{target.id} is not installed in {spark.home} (missing: {'; '.join(missing) or 'its model files'}): "
            "the tier never installs a build, so this install is not run",
            pytrace=False,
        )
    received = observe.rx_bytes()

    run = spark.command("install", target.model, "--engine", target.engine, hf_canary=False)

    received = observe.rx_bytes() - received
    changes = {str(tree): observe.tree_changes(before[tree], observe.tree_state(tree)) for tree in trees}
    engine_changes = {
        str(tree): observe.large_changes(engine_before[tree], observe.tree_state(tree), observe.SMALL_FILE)
        for tree in engine_trees
    }
    assert run.returncode == 0, str(run)
    assert {tree: lines for tree, lines in changes.items() if lines} == {}
    assert {tree: lines for tree, lines in engine_changes.items() if lines} == {}
    assert received < spark.settings.rx_limit, f"received {received >> 20} MiB during the install"


@pytest.mark.parametrize("target", TARGETS, ids=lambda target: target.id)
def test_start_serves_with_the_key_only(spark: Spark, target: Target) -> None:
    """The start succeeds; then the harness's own probes, to the address the server listens on: a chat request
    with the key is answered, and one without a key or with a wrong key is refused with 401 or 403 (on the vLLM
    engines, `/invocations` too)."""
    served = spark.serve(target)
    assert served.up, str(served.start)
    secret = spark.secret()
    assert secret is not None, f"no key file at {spark.key_file} after a start"
    host = session.probe_host(served.bind)
    body = session.chat_body(target.served)

    keyed = observe.probe(host, spark.port, session.CHAT, bearer=secret.text, timeout=600, body=body)
    outcomes = session.wrong_and_missing_key_outcomes(host, [spark.port], session.key_routes(target.auth))

    assert keyed == "HTTP 200"
    assert outcomes
    assert {probe: outcome for probe, outcome in outcomes.items() if outcome not in ("HTTP 401", "HTTP 403")} == {}


@pytest.mark.parametrize("target", TARGETS, ids=lambda target: target.id)
def test_status_names_the_running_build(spark: Spark, served: Served, target: Target) -> None:
    """`status` answers, names the build as active on its bind address, and shows its container or its native
    server running."""
    run = spark.command("status", timeout=120)

    assert run.returncode == 0, str(run)
    assert f"Active: {target.model} {target.engine} {served.bind}" in run.output, str(run)
    if target.container is not None:
        assert target.container in run.output, str(run)
    else:
        assert ": running (pid " in run.output, str(run)


@pytest.mark.parametrize("target", TARGETS, ids=lambda target: target.id)
def test_stop_leaves_nothing_running(spark: Spark, target: Target) -> None:
    """`stop` ends the build's server, and then nothing runs: no process holding a marker, none of our containers,
    the tier's PORT, VG_PORT and SG_PORT free, no PID file, and free memory back within
    SPARK_LLM_SPARK_MEM_TOLERANCE_GIB of the baseline the session took before its first start."""
    served = spark.serve(target)  # its start, made once for the build: a failed one is stopped too

    run = spark.stop()
    left = spark.wait_nothing_running()

    assert served.up, str(served.start)
    assert run.returncode == 0, str(run)
    assert left == []
    assert not (spark.home / ".active").exists()
