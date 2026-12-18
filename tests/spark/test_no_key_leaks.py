"""The API key and the user's credentials on the real Spark (design, Verification on the Spark, Credentials): canary
values for HF_TOKEN, OPENAI_API_KEY and CC, exported before each start, are in no server's environment (the native
servers' sessions, the containers, serve.sh's and run.sh's included); the key is on no server's command line, in no
server's log, and, at the end, in no file under the state folder (but `.api_key` and Cybench's `.env`, both mode 600),
and no command line held it at any moment of the run; `.api_key` is unchanged.

No test here shows a value: only variable names, file paths, process names and fingerprints."""

import stat

import pytest

from tests.spark import observe, session
from tests.spark.session import Served, Spark, Target

TARGETS = session.tier_targets()
ALLOWED = (".api_key", "cybench/.env")  # the two files that hold the key, each mode 600


@pytest.mark.parametrize("target", TARGETS, ids=lambda target: target.id)
def test_canaries_absent_from_server_environments(spark: Spark, served: Served, target: Target) -> None:
    unreadable = [seen.where for seen in served.seen if not seen.env.readable]
    holding = {seen.where: seen.env.canaries for seen in served.seen if seen.env.canaries}

    assert served.seen, f"{target.id} serves, and the session found none of its processes or containers"
    assert session.empty_sessions(served.sessions) == []  # every PID file's server read, not only its proxy's
    assert unreadable == []
    assert holding == {}


@pytest.mark.parametrize("target", TARGETS, ids=lambda target: target.id)
def test_no_key_in_server_command_lines(spark: Spark, served: Served, target: Target) -> None:
    """Every process of a native server's session, and every container's command (Path, Args, Cmd, Entrypoint)."""
    holding = [seen.where for seen in served.seen if seen.key_in_command]

    assert served.seen, f"{target.id} serves, and the session found none of its processes or containers"
    assert session.empty_sessions(served.sessions) == []
    assert holding == []


@pytest.mark.parametrize("target", TARGETS, ids=lambda target: target.id)
def test_no_key_in_the_servers_logs(spark: Spark, served: Served, target: Target) -> None:
    """The state folder's logs/ (the native servers' and the proxies' logs, the image builds') and `docker logs` of
    every container the start left running."""
    secret = spark.secret()
    assert secret is not None, f"no key file at {spark.key_file}"
    scan = observe.scan_files(
        spark.home / "logs", [secret.value], allowed=(), limit=spark.settings.scan_limit, as_root=spark.reads_as_root()
    )
    containers = [seen.where.removeprefix("container ") for seen in served.seen if seen.where.startswith("container ")]
    in_container_logs = [name for name in containers if secret.value in spark.container_log(name)]

    assert scan.scanned or containers, f"{target.id}: no log to read"
    assert (scan.hits, scan.unreadable, scan.large) == ([], [], [])
    assert in_container_logs == []


def test_no_key_in_any_file_log_or_result(spark: Spark) -> None:
    """Every file under the state folder up to SPARK_LLM_SPARK_SCAN_LIMIT_MB (the weights above it are listed, not
    read): the key is in none but `.api_key` and `cybench/.env`, which are mode 600. A file this user cannot read (a
    container's, root's) is read as root, through `sudo -n` (ruling R29-9); one even root cannot read fails."""
    secret = spark.secret()
    assert secret is not None, f"no key file at {spark.key_file}"

    scan = observe.scan_files(
        spark.home, [secret.value], allowed=ALLOWED, limit=spark.settings.scan_limit, as_root=spark.reads_as_root()
    )

    assert scan.scanned > 0
    assert scan.hits == []
    assert scan.unreadable == []
    assert {path: oct(mode) for path, mode in scan.allowed.items() if mode != 0o600} == {}


def test_api_key_unchanged(spark: Spark) -> None:
    """The key file the session found at its start (or the first start wrote) is the one there now, mode 600."""
    first = spark.key_at_start
    now = observe.Secret.read(spark.key_file)

    assert first is not None and now is not None, f"no key file at {spark.key_file}"
    assert now.sha256 == first.sha256
    assert stat.S_IMODE(spark.key_file.stat().st_mode) == 0o600


def test_no_command_line_ever_held_the_key(spark: Spark) -> None:
    """The session's background scan of every process's command line, every 100 ms for the whole run."""
    watch = spark.watch

    assert watch.running
    assert watch.scans > 0
    assert [(hit.pid, hit.comm) for hit in watch.hits] == []


def test_no_tool_output_held_the_key_or_a_canary(spark: Spark) -> None:
    """The output of every command the session ran (both streams, read before it was redacted): the key and the
    canaries are in none of them (review of Task 29, F8)."""
    assert spark.leaks == []
