"""The system clock."""

import time
from datetime import datetime


class SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def now(self) -> datetime:
        return datetime.now().astimezone()  # aware, in the local zone, as `date` prints it
