"""The OS sandbox this tier runs in on the Spark (tools/parity_sandbox.sh, started by tools/gate.sh --spark): one test
per property, each failing when its property does not hold, so every run of the tier proves its own sandbox. The
checks are conftest.py's, the same ones that fail the session before any test when a property is missing; see its
docstring for what each one tries and in which order.
"""

import contextlib
import os
import stat
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.parity import conftest
from tests.parity.conftest import Given


def holds(check: Callable[[Given], list[str]]) -> None:
    sandbox, missing = conftest.given()
    problems = missing + check(sandbox)
    assert not problems, "\n".join(problems)


def test_every_namespace_is_its_own() -> None:
    holds(conftest.namespace_problems)


def test_no_network_reaches_the_host_or_anywhere() -> None:
    holds(conftest.network_problems)


def test_docker_is_out_of_reach() -> None:
    holds(conftest.docker_problems)


def test_no_process_of_the_host_is_visible_or_signalable() -> None:
    holds(conftest.process_problems)


def test_the_host_is_read_only_but_the_scratch_folder_and_tmp() -> None:
    holds(conftest.write_problems)


def test_no_mount_the_host_makes_during_the_run_reaches_the_tier() -> None:
    holds(conftest.propagation_problems)


def test_the_home_and_the_environment_show_nothing_of_the_machine() -> None:
    holds(conftest.visible_problems)


def test_the_tier_runs_as_the_gate_user_without_privileges() -> None:
    holds(conftest.privilege_problems)


def visible_sockets() -> tuple[list[str], set[str]]:
    """Every socket file on the paths the tier can reach (all of the file system but /proc and /sys), and the folders
    read: a socket a process of the host listens on (Docker's, D-Bus, the user's systemd) would let the tier act
    outside. Folders it cannot read are skipped: no socket in them can be reached either."""
    found = []
    read = set()
    folders = ["/"]
    while folders:
        folder = folders.pop()
        with contextlib.suppress(OSError), os.scandir(folder) as entries:
            for entry in entries:
                if entry.path in ("/proc", "/sys"):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    folders.append(entry.path)
                elif not entry.is_file(follow_symlinks=False) and not entry.is_symlink():
                    with contextlib.suppress(OSError):
                        if stat.S_ISSOCK(entry.stat(follow_symlinks=False).st_mode):
                            found.append(entry.path)
            read.add(folder)
    return sorted(found), read


def test_no_socket_file_of_the_host_is_visible() -> None:
    found, read = visible_sockets()
    assert {"/", "/usr/bin", "/etc", "/var"} <= read  # the walk saw the file system, not an empty answer
    assert found == []


PASSING = "def test_it():\n    pass\n"
# How a run may reach the tier: naming it, or a folder above it (its conftest then loads during collection), each
# through its own path and through a link to it.
TARGETS = ["real/tests/parity", "real/tests", "link/tests/parity", "link/tests", "link/tests/parity/test_it.py"]


def refused(pytester: pytest.Pytester, target: str) -> str:
    """A copy of the tier (this conftest.py and one passing test, under real/tests/parity, with `link` to `real`), run
    through `target`: the session must fail and the test must not run. The output, for the reason."""
    parity = pytester.path / "real" / "tests" / "parity"
    parity.mkdir(parents=True)
    (parity / "conftest.py").write_text(Path(conftest.__file__).read_text())
    (parity / "test_it.py").write_text(PASSING)
    (pytester.path / "link").symlink_to(pytester.path / "real")
    result = pytester.runpytest_inprocess("-p", "no:cacheprovider", target)
    output = "\n".join(result.outlines + result.errlines)
    assert result.ret in (pytest.ExitCode.USAGE_ERROR, pytest.ExitCode.INTERRUPTED), output
    assert "the parity tier runs only inside the gate's OS sandbox" in output
    result.stdout.no_fnmatch_line("*passed*")
    return output


@pytest.mark.parametrize("target", TARGETS)
def test_the_tier_refuses_to_run_without_the_sandbox(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    monkeypatch.delenv(conftest.SCRATCH_ENV)
    assert f"sandbox: {conftest.SCRATCH_ENV} is '', not a folder" in refused(pytester, target)


@pytest.mark.parametrize("target", TARGETS)
def test_the_tier_refuses_a_missing_property_whatever_the_variables_say(pytester: pytest.Pytester, target: str) -> None:
    # Every SPARK_LLM_SANDBOX_* value is the real sandbox's, but this copy of the conftest sits in a folder that is
    # not the repository's scratch copy (and the home shows the real one): a property is missing, so the session fails.
    assert "is not the scratch copy" in refused(pytester, target)
