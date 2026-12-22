"""FakeClock: the Clock port, with time that moves only when told to."""

from datetime import UTC, datetime, timedelta

_CLOCK_START = datetime(2026, 1, 1, tzinfo=UTC)


class FakeClock:
    """Time that moves only when the code sleeps or the test calls `advance`. `monotonic()` starts at 0."""

    def __init__(self, *, start: datetime = _CLOCK_START) -> None:
        if start.utcoffset() is None:
            raise ValueError("FakeClock needs a timezone-aware start")
        self.sleeps: list[float] = []
        self._start = start
        self._elapsed = 0.0

    def advance(self, seconds: float) -> None:
        """Time passing without a sleep (a slow command, say)."""
        self._forward(seconds)

    def monotonic(self) -> float:
        return self._elapsed

    def sleep(self, seconds: float) -> None:
        self._forward(seconds)
        self.sleeps.append(seconds)

    def now(self) -> datetime:
        return self._start + timedelta(seconds=self._elapsed)

    def _forward(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError(f"time cannot go back ({seconds} s)")
        self._elapsed += seconds
