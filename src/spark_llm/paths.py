"""The state folder: where spark-llm keeps its key, its markers, its downloads, logs and results."""

from dataclasses import dataclass
from pathlib import Path


# A frozen dataclass, not a pydantic model: it takes one Path from our own code, so there is nothing to parse or
# validate, and every name below is derived from that Path. Later tasks add the paths they need as more properties.
# An engine's own files (its folder, its PID files) are not here: its engine.toml declares them under [paths],
# relative to `home`, and that declaration is the only source of their names.
@dataclass(frozen=True, slots=True)
class StatePaths:
    """The shared paths under the state folder `home` (`SPARK_LLM_HOME`, default `~/spark-llm`), named as in
    spark-llm.sh, plus the package's lock."""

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
        """The package's own benchmark lock (not a spark-llm.sh name): tools/gate.sh takes it, and later the
        package's benchmarks."""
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
