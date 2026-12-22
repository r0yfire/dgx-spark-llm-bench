"""A build with half a DFlash2 drafter, as a model file can declare it, for the tests of the engines that draft with
one (TensorFold and vLLM): nothing in the schema ties the option drafter to drafter_repo, so the registry loads it."""

import shutil
from pathlib import Path

import spark_llm
from spark_llm.registry import Registry
from spark_llm.schema import Build
from tests.unit.machine import Machine

OPTION_LINES = {"drafter": 'drafter = "qwen27b-dflash2"\n', "drafter_repo": 'drafter_repo = "DRAFTER_27B_REPO"\n'}


def declarations(tmp_path: Path) -> Path:
    """A copy of the packaged declarations (engines, models, benchmarks, tools.toml) to edit."""
    package = Path(spark_llm.__file__).parent
    root = tmp_path / "declarations"
    for folder in ("models", "engines", "benchmarks"):
        if (package / folder).is_dir():
            shutil.copytree(package / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__", "*.py"))
    shutil.copy(package / "tools.toml", root / "tools.toml")
    return root


def half_a_drafter(m: Machine, tmp_path: Path, build: Build, kept: str) -> Build:
    """Give the machine the registry loaded from a copy of the model files in which `build` keeps only its option
    `kept` of the two a DFlash2 drafter needs (the other's line removed from its options); returns that build."""
    root = declarations(tmp_path)
    lacking = OPTION_LINES["drafter_repo" if kept == "drafter" else "drafter"]
    marker = f'folder = "{build.folder}"\n'
    path = next(path for path in sorted((root / "models").glob("*.toml")) if marker in path.read_text())
    text = path.read_text()
    at = text.index(lacking, text.index(marker))  # the next one is in the build's own options
    path.write_text(text[:at] + text[at + len(lacking) :])
    loaded = Registry.load(root)
    object.__setattr__(m.ctx, "registry", loaded)
    lone = loaded.resolve(build.model, build.engine)
    assert set(lone.options) & {"drafter", "drafter_repo"} == {kept}
    return lone


class Lock:
    """The benchmark lock as a flow takes it, counting how often."""

    def __init__(self) -> None:
        self.taken = 0

    def acquire(self) -> None:
        self.taken += 1
