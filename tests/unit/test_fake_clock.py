"""FakeClock: time that moves only when told to."""

from datetime import UTC, datetime, timedelta

import pytest

from tests.fakes import FakeClock


def test_fake_clock_sleep_advances() -> None:
    clock = FakeClock()

    assert clock.monotonic() == 0.0
    start = clock.now()
    clock.sleep(1.5)
    clock.sleep(2)

    assert clock.monotonic() == 3.5
    assert clock.now() - start == timedelta(seconds=3.5)
    assert clock.sleeps == [1.5, 2]


def test_fake_clock_now_is_timezone_aware() -> None:
    assert FakeClock().now().tzinfo is not None
    start = datetime(2026, 12, 3, 9, 30, tzinfo=UTC)
    assert FakeClock(start=start).now() == start
    with pytest.raises(ValueError, match="timezone"):
        FakeClock(start=datetime(2026, 12, 3, 9, 30))  # naive on purpose


def test_fake_clock_advance_is_not_a_sleep_and_time_never_goes_back() -> None:
    clock = FakeClock()

    clock.advance(10)

    assert clock.monotonic() == 10.0
    assert clock.sleeps == []
    with pytest.raises(ValueError):
        clock.sleep(-1)
    with pytest.raises(ValueError):
        clock.advance(-1)
