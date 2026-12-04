"""The python3 the Bash script runs: the first one on PATH outside the package's own environment (design,
Anti-goals; ruling R9-1). `uv run` puts the project's .venv/bin first on PATH, so a plain lookup would find the
package's own interpreter."""

import sys
from pathlib import Path

from spark_llm.core import pythons
from spark_llm.core.pythons import system_path, system_python3
from tests.unit.machine import machine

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
