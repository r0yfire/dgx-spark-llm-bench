"""What a server exposes on the real Spark (design, Verification on the Spark, Exposure): every new listener is
BIND:PORT or on the loopback (Docker's [::]:PORT beside 0.0.0.0:PORT counts as BIND:PORT); the harness's own probes,
without a key and with a wrong key, to every new listener (and to PORT) through the Spark's LAN address get 401 or 403
(at BIND:PORT, which must answer) or a refused connection (anywhere else); and with BIND=127.0.0.1, once per key
mechanism (an engine's own key, the key proxy, vLLM's middleware), nothing listens on another address.

"New" is against the baseline the session took before its first start, with nothing running."""

import pytest

from tests.spark import observe, session
from tests.spark.session import Served, Spark, Target

TARGETS = session.tier_targets()


@pytest.mark.parametrize("target", TARGETS, ids=lambda target: target.id)
def test_new_listeners_only_on_bind_port_or_loopback(spark: Spark, served: Served, target: Target) -> None:
    """A native server always shows its own listener; Docker may publish a container's port without one (no
    userland proxy), and the LAN probes below try PORT whatever the listeners show."""
    problems = observe.exposure_problems(served.listeners, bind=served.bind, port=spark.port)

    assert problems == []
    assert served.listeners or target.kind == "docker", f"{target.id} started, and no new listener shows"


@pytest.mark.parametrize("target", TARGETS, ids=lambda target: target.id)
def test_lan_probes_without_a_key_are_refused(spark: Spark, served: Served, target: Target) -> None:
    lan = spark.lan()
    ports = session.lan_ports(served.listeners, spark.port)

    outcomes = session.wrong_and_missing_key_outcomes(lan, ports, session.key_routes(target.auth))

    assert outcomes
    assert session.lan_problems(lan, outcomes, bind=served.bind, port=spark.port) == []


@pytest.mark.parametrize("mechanism", session.MECHANISMS)
def test_loopback_bind_listens_on_the_loopback_only(spark: Spark, mechanism: str) -> None:
    """One build per key mechanism (session.loopback_targets) started with BIND=127.0.0.1: every new listener is on
    the loopback, and the LAN address refuses every probe (nothing answers there). Then stopped, leaving nothing
    running."""
    target = session.loopback_targets(spark.settings.env)[mechanism]
    served = spark.serve(target, bind=session.LOOPBACK)
    try:
        listeners = list(served.listeners)
        problems = observe.exposure_problems(listeners, bind=session.LOOPBACK, port=spark.port)
        ports = session.lan_ports(listeners, spark.port)
        outcomes = session.wrong_and_missing_key_outcomes(spark.lan(), ports, session.key_routes(target.auth))
    finally:
        stopped = spark.stop()
        left = spark.wait_nothing_running()

    assert served.up, str(served.start)
    assert problems == []
    assert listeners or target.kind == "docker", f"{target.id} started on the loopback, and no new listener shows"
    assert outcomes
    assert {probe: outcome for probe, outcome in outcomes.items() if outcome != "refused"} == {}
    assert stopped.returncode == 0, str(stopped)
    assert left == []
