"""SystemClock."""

from datetime import datetime

from spark_llm.adapters import SystemClock


def test_system_clock() -> None:
    clock = SystemClock()
    before = clock.monotonic()

    clock.sleep(0.05)

    assert clock.monotonic() - before >= 0.05
    now = clock.now()
    assert now.utcoffset() == datetime.now().astimezone().utcoffset()  # aware, in the local zone
    assert abs((now - datetime.now().astimezone()).total_seconds()) < 5
