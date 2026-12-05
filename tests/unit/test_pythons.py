"""The python3 the Bash script runs: the first one on PATH outside the package's own environment (design,
Anti-goals; ruling R9-1). `uv run` puts the project's .venv/bin first on PATH, so a plain lookup would find the
package's own interpreter."""

import sys
from pathlib import Path

import pytest

from spark_llm.core import pythons
from spark_llm.core.pythons import make_venv, need_python3, system_path, system_python3
from spark_llm.errors import SparkLlmError
from tests.unit.machine import HOME, machine

VENV_BIN = Path("/work/repo/.venv/bin")


def test_system_path_drops_the_package_environments_bin_folder() -> None:
    m = machine({"PATH": f"{VENV_BIN}:/usr/local/bin:/usr/bin:{VENV_BIN}/:/bin"})

    assert system_path(m.ctx, package_bin=VENV_BIN) == "/usr/local/bin:/usr/bin:/bin"


def test_system_path_finds_the_bin_folder_through_a_link() -> None:
    m = machine({"PATH": "/home/ada/proj/.venv/bin:/usr/bin"})
    m.files.add_dir(VENV_BIN)
    m.files.add_symlink(Path("/home/ada/proj"), Path("/work/repo"))

    assert system_path(m.ctx, package_bin=VENV_BIN) == "/usr/bin"


def test_system_path_keeps_path_as_it_is_outside_a_package_environment() -> None:
    path = "/usr/local/bin::/usr/bin:relative/bin"
    m = machine({"PATH": path})

    assert system_path(m.ctx, package_bin=None) == path
    assert system_path(m.ctx, package_bin=VENV_BIN) == path


def test_system_path_is_none_without_path() -> None:
    assert system_path(machine().ctx, package_bin=VENV_BIN) is None


def test_system_python3_is_the_first_executable_python3_outside_the_package_environment() -> None:
    m = machine({"PATH": f"{VENV_BIN}:/opt/empty:/opt/dir:/opt/plain:/usr/bin:/bin"})
    for folder in (VENV_BIN, Path("/usr/bin"), Path("/bin")):
        m.files.add_file(folder / "python3", "#!", mode=0o755)
    m.files.add_dir(Path("/opt/empty"))
    m.files.add_dir(Path("/opt/dir/python3"))  # a folder is not a program (command -v)
    m.files.add_file(Path("/opt/plain/python3"), "", mode=0o644)  # nor is a file that cannot run

    assert system_python3(m.ctx, package_bin=VENV_BIN) == "/usr/bin/python3"
    assert system_python3(m.ctx, package_bin=None) == f"{VENV_BIN}/python3"


def test_system_python3_is_none_when_only_the_package_has_one() -> None:
    m = machine({"PATH": f"{VENV_BIN}:/usr/bin:relative"})
    m.files.add_file(VENV_BIN / "python3", "#!", mode=0o755)

    assert system_python3(m.ctx, package_bin=VENV_BIN) is None
    assert system_python3(machine().ctx, package_bin=VENV_BIN) is None  # no PATH at all


def test_the_package_bin_is_this_interpreters_environment() -> None:
    expected = None if sys.prefix == sys.base_prefix else Path(sys.prefix) / "bin"

    assert expected == pythons.PACKAGE_BIN


# ---------------------------------------------------------------- need python3, and a venv on it (Task 19 review, F2)


def test_need_python3_is_the_oracles_need_python3() -> None:
    # `need python3` (spark-llm.sh 236, 320, 653): the python3 the oracle would run, not the package's own
    m = machine({"PATH": f"{VENV_BIN}:/usr/bin"})
    m.files.add_file(VENV_BIN / "python3", "#!", mode=0o755)

    with pytest.raises(SparkLlmError, match=r"^missing: python3$"):
        need_python3(m.ctx, package_bin=VENV_BIN)
    m.files.add_file(Path("/usr/bin/python3"), "#!", mode=0o755)
    need_python3(m.ctx, package_bin=VENV_BIN)


@pytest.mark.parametrize("path", [f"{VENV_BIN}:/usr/bin", None], ids=["path", "no path"])
def test_make_venv_runs_the_oracles_python3(path: str | None) -> None:
    # `run python3 -m venv <folder>` (239, 326, 657): with the package's bin folder left out of PATH, so python3 is
    # the one the oracle's would be; the rest of the run's environment as it is
    env = {"LANG": "C.UTF-8"} | ({} if path is None else {"PATH": path})
    m = machine(env)
    folder = HOME / "x" / ".venv"

    make_venv(m.ctx, folder, package_bin=VENV_BIN)

    [run] = m.commands.runs
    assert run.argv == ["python3", "-m", "venv", str(folder)]
    if path is None:
        assert run.env is None
    else:
        assert run.env is not None and run.env.as_dict() == {**m.ctx.settings.env, "PATH": "/usr/bin"}


def test_every_venv_is_made_by_make_venv() -> None:
    # one rule for the interpreter a venv gets (ruling R9-1): the Hugging Face CLI's, PolyStrata's and Strata's
    package = Path(pythons.__file__).parent.parent
    found = [path.relative_to(package) for path in sorted(package.rglob("*.py")) if '"-m", "venv"' in path.read_text()]

    assert found == [Path("core/pythons.py")]
