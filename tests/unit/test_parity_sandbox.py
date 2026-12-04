"""The command line of the parity tier's OS sandbox (tools/parity_sandbox.sh --print) holds every flag its properties
need, and nothing that would weaken one. The first proof is in the tier itself (tests/parity/test_sandbox.py, run in
the sandbox on the Spark); this is the second, on the Mac.
"""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "parity_sandbox.sh"
HOME = ROOT.parent  # the repository sits in the home, as the gate's copy does on the Spark
PYTHON_DIR = HOME / ".local" / "share" / "uv" / "python"
SCRATCH = Path("/tmp/gate-run/scratch")
COMMAND = [str(ROOT / ".venv" / "bin" / "pytest"), "tests/parity", "-k", "a b"]

# bwrap's options and how many words each takes. One not listed here fails the test: a new option is a decision.
ARITY = {
    "--ro-bind": 2,
    "--bind": 2,
    "--setenv": 2,
    "--dev": 1,
    "--proc": 1,
    "--tmpfs": 1,
    "--remount-ro": 1,
    "--dir": 1,
    "--perms": 1,
    "--chdir": 1,
    "--unshare-net": 0,
    "--unshare-pid": 0,
    "--unshare-ipc": 0,
    "--unshare-uts": 0,
    "--unshare-cgroup": 0,
    "--new-session": 0,
    "--die-with-parent": 0,
    "--clearenv": 0,
}
SETPRIV = [
    "setpriv",
    f"--reuid={os.getuid()}",
    f"--regid={os.getgid()}",
    "--clear-groups",
    "--no-new-privs",
    "--inh-caps=-all",
    "--ambient-caps=-all",
    "--bounding-set=-all",
    "--",
]
ENV_NAMES = {
    "HOME",
    "USER",
    "LOGNAME",
    "PATH",
    "VIRTUAL_ENV",
    "TMPDIR",
    "SPARK_LLM_HOME",
    "SPARK_LLM_SANDBOX_SCRATCH",
    "SPARK_LLM_SANDBOX_CANARY",
    "SPARK_LLM_SANDBOX_HOST_ADDRS",
    "SPARK_LLM_SANDBOX_HOST_NS",
    "PORT",
    "VG_PORT",
    "SG_PORT",
    "LANG",
    "LANGUAGE",
    "TERM",
}


def printed(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/bash", str(SCRIPT), "--print", *args],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(HOME), **(env or {})},
        check=False,
    )


def sandbox_line(env: dict[str, str] | None = None) -> tuple[list[tuple[str, ...]], list[str]]:
    """The bwrap operations, each with its words, and what follows bwrap's `--` (setpriv and the command)."""
    done = printed(str(SCRATCH), str(PYTHON_DIR), "--", *COMMAND, env=env)
    assert done.returncode == 0, done.stderr
    words = done.stdout.splitlines()
    assert words[:3] == ["sudo", "-n", "bwrap"]
    operations, at = [], 3
    while words[at] != "--":
        option = words[at]
        assert option in ARITY, f"bwrap option {option} is not one this test knows"
        operations.append(tuple(words[at : at + 1 + ARITY[option]]))
        at += 1 + ARITY[option]
    return operations, words[at + 1 :]


def test_the_sandbox_starts_from_a_read_only_host_and_its_own_dev_proc_and_tmp() -> None:
    operations, _ = sandbox_line()
    assert operations[0] == ("--ro-bind", "/", "/")
    for operation in (("--dev", "/dev"), ("--proc", "/proc"), ("--tmpfs", "/run"), ("--remount-ro", "/run")):
        assert operation in operations
    tmp = operations.index(("--tmpfs", "/tmp"))
    assert operations[tmp - 1] == ("--perms", "1777")  # the private /tmp is everyone's, as the host's


def test_only_the_scratch_folder_is_bound_writable() -> None:
    operations, _ = sandbox_line()
    writable = [operation[1:] for operation in operations if operation[0] == "--bind"]
    assert writable == [(f"{SCRATCH}/repo", str(ROOT)), (str(SCRATCH), str(SCRATCH))]
    read_only = [operation[1:] for operation in operations if operation[0] == "--ro-bind"]
    assert read_only == [("/", "/"), (str(PYTHON_DIR), str(PYTHON_DIR)), (f"{ROOT}/.venv", f"{ROOT}/.venv")]


def test_the_home_is_hidden_and_read_only_with_only_the_repo_and_python_bound_back() -> None:
    operations, _ = sandbox_line()
    hidden = operations.index(("--tmpfs", str(HOME)))
    sealed = operations.index(("--remount-ro", str(HOME)))
    under_home = [
        index
        for index, operation in enumerate(operations)
        if operation[0] in ("--bind", "--ro-bind", "--dir") and Path(operation[-1]).is_relative_to(HOME)
    ]
    assert under_home and hidden < min(under_home) and max(under_home) < sealed
    bound = {operation[-1] for operation in operations if operation[0] in ("--bind", "--ro-bind")}
    assert {path for path in bound if Path(path).is_relative_to(HOME)} == {str(PYTHON_DIR), str(ROOT), f"{ROOT}/.venv"}


def test_every_namespace_is_its_own_and_the_session_is_new() -> None:
    operations, _ = sandbox_line()
    for flag in (
        "--unshare-net",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-cgroup",
        "--new-session",
        "--die-with-parent",
    ):
        assert (flag,) in operations


def test_the_environment_is_cleared_and_only_the_sandbox_values_are_set() -> None:
    operations, _ = sandbox_line({"LANG": "C", "LC_ALL": "C", "SSH_AUTH_SOCK": "/tmp/agent", "HF_TOKEN": "x"})
    cleared = operations.index(("--clearenv",))
    settings = [
        (index, operation[1], operation[2]) for index, operation in enumerate(operations) if operation[0] == "--setenv"
    ]
    assert settings and all(index > cleared for index, _, _ in settings)
    names = {name for _, name, _ in settings}
    assert names - ENV_NAMES == {"LC_ALL"}  # passed on from the caller, as LANG is; nothing else of its environment
    values = {name: value for _, name, value in settings}
    assert values["SPARK_LLM_SANDBOX_SCRATCH"] == str(SCRATCH)
    assert values["TMPDIR"] == f"{SCRATCH}/tmp"
    assert values["SPARK_LLM_HOME"] == f"{SCRATCH}/home"
    assert values["LANG"] == "C"


def test_the_command_runs_as_the_caller_without_groups_capabilities_or_new_privileges() -> None:
    _, rest = sandbox_line()
    assert rest == [*SETPRIV, *COMMAND]


@pytest.mark.parametrize(
    "args",
    [
        ["relative/scratch", str(PYTHON_DIR), "--", "true"],
        [str(SCRATCH), "relative/python", "--", "true"],
        [str(SCRATCH), str(PYTHON_DIR), "true"],
        [str(SCRATCH), str(PYTHON_DIR), "--"],
    ],
)
def test_a_malformed_call_is_a_usage_error(args: list[str]) -> None:
    done = printed(*args)
    assert done.returncode == 2
    assert done.stdout == ""
