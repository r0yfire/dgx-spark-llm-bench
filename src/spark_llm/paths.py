"""The state folder: where spark-llm keeps its key, its markers, its downloads, logs and results."""

from dataclasses import dataclass
from pathlib import Path


# A frozen dataclass, not a pydantic model: it takes one Path from our own code, so there is nothing to parse or
# validate, and every name below is derived from that Path. Later tasks add the paths they need as more properties.
@dataclass(frozen=True, slots=True)
class StatePaths:
    """Every path under the state folder `home` (`SPARK_LLM_HOME`, default `~/spark-llm`), named as in spark-llm.sh."""

    home: Path

    @property
    def key_file(self) -> Path:
        return self.home / ".api_key"

    @property
    def active(self) -> Path:
        return self.home / ".active"

    @property
    def active_meta(self) -> Path:
        return self.home / ".active.json"

    @property
    def lock(self) -> Path:
        return self.home / ".bench.lock"

    @property
    def models(self) -> Path:
        return self.home / "models"

    @property
    def logs(self) -> Path:
        return self.home / "logs"

    @property
    def results(self) -> Path:
        return self.home / "results"

    @property
    def speed(self) -> Path:
        return self.home / "speed"

    @property
    def venv(self) -> Path:
        return self.home / "venv"

    def pid_file(self, name: str) -> Path:
        """The PID file of a background process, `.<name>.pid`, holding `PID START`."""
        return self.home / f".{name}.pid"
