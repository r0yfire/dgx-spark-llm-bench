"""The python3 the Bash script runs its standalone scripts with (auth-proxy.py, speedtest.py) and makes its virtual
environments with (the Hugging Face CLI's, PolyStrata's, Strata's): the first one on PATH outside the package's own
environment.

The package runs in a virtual environment of its own (uv tool install, or the project's .venv under uv run, which
puts .venv/bin first on PATH), so a plain `python3` lookup would find the package's interpreter instead of the one
the Bash script uses (design, Anti-goals: speedtest.py builds its prompts from that interpreter's standard library).
The key proxy, the speed benchmark (Task 21) and every `need python3` and `python3 -m venv` of the installs use this
one lookup (ruling R9-1), so the rule changes in one place (review of Task 19, F2). The oracle has no such rule: it
runs the first python3 on PATH and passes PATH on unchanged (listed: differences.toml, python3-outside-package-bin).
"""

import sys
from pathlib import Path

from spark_llm.core.context import Ctx
from spark_llm.environment import Environment
from spark_llm.errors import SparkLlmError

# The bin folder of the environment the package runs in; None when it runs on an interpreter outside any virtual
# environment, which then is the system's own and is not left out.
PACKAGE_BIN: Path | None = None if sys.prefix == sys.base_prefix else Path(sys.prefix) / "bin"


def system_path(ctx: Ctx, *, package_bin: Path | None = PACKAGE_BIN) -> str | None:
    """The run's PATH without `package_bin` (each entry naming it, through links or not), so that `python3` found
    through it is the one the Bash script would run; None when the run has no PATH. Every other entry stays as it
    is, in its place."""
    path = ctx.settings.env.get("PATH")
    if path is None or package_bin is None:
        return path
    own = ctx.files.resolve(package_bin)
    kept = [entry for entry in path.split(":") if not (entry.startswith("/") and ctx.files.resolve(Path(entry)) == own)]
    return ":".join(kept)


def system_python3(ctx: Ctx, *, package_bin: Path | None = PACKAGE_BIN) -> str | None:
    """`command -v python3` through system_path: the first executable file named python3 in an absolute folder of it,
    or None (a relative or empty entry, which names the current folder, is not searched)."""
    path = system_path(ctx, package_bin=package_bin)
    for entry in [] if path is None else path.split(":"):
        program = Path(entry) / "python3"
        if entry.startswith("/") and ctx.files.is_file(program) and ctx.files.is_executable(program):
            return str(program)
    return None


def need_python3(ctx: Ctx, *, package_bin: Path | None = PACKAGE_BIN) -> None:
    """`need python3` (spark-llm.sh hf_cli 236, ps_install 320, st_install 653): SparkLlmError `missing: python3` when
    there is no python3 the oracle would run (system_python3)."""
    if system_python3(ctx, package_bin=package_bin) is None:
        raise SparkLlmError("missing: python3")


def make_venv(ctx: Ctx, folder: Path, *, package_bin: Path | None = PACKAGE_BIN) -> None:
    """`run python3 -m venv <folder>` (spark-llm.sh 239, 326, 657): the environment made by the python3 the oracle's
    would be, the package's own bin folder left out of PATH (system_path) and the rest of the run's environment as it
    is; the run's own environment when it has no PATH."""
    path = system_path(ctx, package_bin=package_bin)
    env = None if path is None else Environment.inherit(ctx.settings.env).with_(PATH=path)
    ctx.cmd.run(["python3", "-m", "venv", str(folder)], env=env)
