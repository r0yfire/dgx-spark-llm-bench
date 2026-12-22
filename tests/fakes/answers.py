"""Scripted answers, shared by the fakes that answer queries."""

from collections.abc import Hashable


class Answers[K: Hashable, V]:
    """Answers scripted per key, given out in the order they were scripted; the last one may repeat for good."""

    def __init__(self) -> None:
        self._queued: dict[K, list[V]] = {}
        self._repeating: dict[K, V] = {}
        self._repeat_used: set[K] = set()
        self._scripted: dict[K, int] = {}  # also the order keys were first scripted in
        self._asked: dict[K, int] = {}

    def add(self, key: K, value: V, *, repeat: bool) -> None:
        if key in self._repeating:
            raise ValueError(f"{key!r} already has an answer that repeats, so no answer can come after it")
        if repeat:
            self._repeating[key] = value
        else:
            self._queued.setdefault(key, []).append(value)
        self._scripted[key] = self._scripted.get(key, 0) + 1

    def take(self, key: K) -> V | None:
        self._asked[key] = self._asked.get(key, 0) + 1
        queue = self._queued.get(key)
        if queue:
            return queue.pop(0)
        if key in self._repeating:
            self._repeat_used.add(key)
            return self._repeating[key]
        return None

    def why_none(self, key: K) -> str:
        """Said after the key when `take` found no answer."""
        scripted = self._scripted.get(key, 0)
        return f" (asked {self._asked[key]} times, {scripted} answers scripted)" if scripted else ""

    def scripted(self) -> list[K]:
        """Every key scripted so far, in the order first scripted."""
        return list(self._scripted)

    def unused(self) -> list[K]:
        left: list[K] = []
        for key in self._scripted:
            left += [key] * len(self._queued.get(key, []))
            if key in self._repeating and key not in self._repeat_used:
                left.append(key)
        return left
