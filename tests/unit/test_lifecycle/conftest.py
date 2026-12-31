"""The `steps` fixture: the package's shared steps of the Lifecycle replaced by ones that record their oracle names."""

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pytest

from spark_llm.core import lifecycle as lifecycle_module
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.schema import Build
from spark_llm.settings import Settings


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """The package's shared steps, replaced by ones that record their oracle names."""
    events: list[str] = []

    class Containers:
        def __init__(self, ctx: object) -> None: ...

        def need_docker(self) -> None:
            events.append("need_docker")

    class ApiKey:
        def __init__(self, ctx: object) -> None: ...

        def ensure(self) -> None:
            events.append("ensure_key")

        def check(self) -> None:
            events.append("check_key")

    class ActiveState:
        def __init__(self, ctx: object) -> None: ...

        def write(self, build: Build, context: str, run_config: Callable[[], object]) -> None:
            events.append("write_active")
            run_config()

    class Downloads:
        def __init__(self, ctx: object) -> None: ...

        def preflight(self, spec: object, need_gb: int) -> None:
            events.append("preflight")

        def ensure_hf_cli(self) -> None:
            events.append("hf_cli")

        def hf_fetch(
            self, repo: str, local_dir: Path, *, files: Sequence[str] = (), revision: str | None = None
        ) -> None:
            events.append("extra")

    def wait_ready(ctx: object, **kwargs: object) -> None:
        events.append("wait_ready")

    monkeypatch.setattr(lifecycle_module, "Containers", Containers)
    monkeypatch.setattr(lifecycle_module, "ApiKey", ApiKey)
    monkeypatch.setattr(lifecycle_module, "ActiveState", ActiveState)
    monkeypatch.setattr(lifecycle_module, "Downloads", Downloads)
    monkeypatch.setattr(lifecycle_module, "wait_ready", wait_ready)
    monkeypatch.setattr(lifecycle_module, "make_dirs", lambda ctx: events.append("make_dirs"))
    monkeypatch.setattr(Lifecycle, "stop_all", lambda self: events.append("stop_all"))
    monkeypatch.setattr(Settings, "check_bind", lambda self: events.append("check_bind"))
    yield events
