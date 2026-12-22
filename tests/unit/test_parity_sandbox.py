"""The command line of the parity tier's OS sandbox (tools/parity_sandbox.sh --print) holds every flag its properties
need, and nothing that would weaken one. The first proof is in the tier itself (tests/parity/test_sandbox.py, run in
the sandbox on the Spark); this is the second, on the Mac.

And tools/gate.sh passes on only extra pytest args that select or report: the integration tier runs outside the
sandbox, so an arg that adds a path (a parity test, through a link or not), drops the conftests, loads or blocks a
plugin, or moves the rootdir or the config would let it run a parity test on the host. The gate refuses those on the
Mac before anything runs, and its Spark part refuses them again before anything runs there.
"""

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "parity_sandbox.sh"
GATE = ROOT / "tools" / "gate.sh"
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
# Between bwrap and setpriv, still as root: a mount namespace of its own whose mounts are all private, so a mount the
# host makes during the run does not reach the tier. Every program of this chain by its absolute path, never PATH.
SETPRIV = [
    "/usr/bin/unshare",
    "--mount",
    "--propagation",
    "private",
    "--",
    "/usr/bin/setpriv",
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
    assert words[:3] == ["/usr/bin/sudo", "-n", "/usr/bin/bwrap"]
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


# Extra pytest args that could make the gate's integration run, outside the sandbox, collect a parity test.
REFUSED = [
    ["--noconftest"],
    ["tests/parity/test_parity.py"],
    ["--noconftest", "tests/parity/test_parity.py"],
    ["/tmp/l/tests/parity/test_parity.py"],  # through a link to the gate's copy
    ["tests/integration/../parity"],
    ["-p", "no:cacheprovider"],
    ["-pno:cacheprovider"],
    ["-p", "tests.parity.conftest"],
    ["--rootdir=/tmp"],
    ["--rootdir", "/tmp"],
    ["-c", "/tmp/pytest.toml"],
    ["-c/tmp/pytest.toml"],
    ["--config-file=/tmp/pytest.toml"],
    ["--confcutdir=/"],
    ["-o", "testpaths=tests/parity"],
    ["--override-ini=testpaths=tests/parity"],
    ["--pyargs", "tests.parity"],
    ["@args.txt"],
    ["--continue-on-collection-errors"],
    ["--import-mode=importlib"],
    ["--keep-duplicates"],
    ["--deselect", "tests/integration"],
    ["-k"],
    ["-k", "--noconftest"],
    ["-m", "-p"],
    ["--maxfail=1x"],
    ["--tb=short", "--noconftest"],
    # pytest's parser reads any word starting with @ as a file of more args (fromfile_prefix_chars="@"), wherever it
    # stands, the value of an option included; so no value may start with @ (or -, an option).
    ["-k", "@args.txt"],
    ["-m", "@x"],
    ["-k", "@/tmp/x"],
    ["-k", "@"],
    ["-q", "-k", "@args.txt"],
    ["-k=@args.txt"],
    ["-m=@x"],
    ["-k@args.txt"],
    ["@x"],
    # An empty word is a path to pytest (the working folder: the whole copy).
    [""],
    ["-q", ""],
    ["-k", ""],
    ["-k", "x", "--", "tests/parity"],
    # Args that print values beyond what pytest prints by default, so a key a failing test holds could reach the gate's
    # log (Task 9, ruling R9-6): the locals of a failing test, every frame's arguments, the output of passing tests.
    ["-l"],
    ["--showlocals"],
    ["-q", "-l"],
    ["--tb=long"],
    ["-s"],
    ["-rP"],
    ["-rA"],
    ["-rfP"],
    ["-raA"],
    # Collection only: every tier collects, runs nothing and ends with status 0, a run the gate could count as passed
    # (checkpoint 5, F1).
    ["--co"],
    ["--collect-only"],
    ["-q", "--co"],
]
ALLOWED = ["-k", "installed-default-start", "-m", "not slow", "-x", "-q", "-v", "-vv", "-ra", "-rfE", "--tb=short"]
ALLOWED += ["--tb=native", "--tb=auto", "--maxfail=2", "--durations=5"]


def fakes(tmp_path: Path) -> dict[str, str]:
    """An environment whose ssh, rsync and uv only note that they ran (ssh keeps the script and command it got)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("rsync", "uv"):
        (bin_dir / name).write_text(f'#!/bin/sh\necho {name} >> "{tmp_path}/ran"\n')
    (bin_dir / "ssh").write_text(
        f'#!/bin/sh\necho ssh >> "{tmp_path}/ran"\ncat > "{tmp_path}/remote.sh"\n'
        f'for arg in "$@"; do last=$arg; done\nprintf "%s" "$last" > "{tmp_path}/remote.cmd"\n'
    )
    for path in bin_dir.iterdir():
        path.chmod(0o755)
    return {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path)}


def gate(tmp_path: Path, *args: str, host: str | None = None) -> subprocess.CompletedProcess[str]:
    env = fakes(tmp_path) if not (tmp_path / "bin").exists() else {"PATH": f"{tmp_path}/bin:/usr/bin:/bin"}
    if host is not None:
        env["SPARK_LLM_GATE_HOST"] = host
    return subprocess.run(["/bin/bash", str(GATE), *args], capture_output=True, text=True, env=env, check=False)


@pytest.mark.parametrize("args", REFUSED, ids=lambda args: " ".join(arg or "''" for arg in args))
def test_the_gate_refuses_pytest_args_that_could_reach_past_a_tier(tmp_path: Path, args: list[str]) -> None:
    for half in ("--spark", "--mac"):
        done = gate(tmp_path, half, "--", *args, host="user@spark.invalid")
        assert done.returncode == 2, done.stderr
        assert "gate: refused pytest argument" in done.stderr
        assert "== gate:" not in done.stdout  # no step ran
    assert not (tmp_path / "ran").exists()  # neither rsync, ssh nor uv


def test_the_gate_passes_on_args_that_select_or_report(tmp_path: Path) -> None:
    done = gate(tmp_path, "--spark", "--", *ALLOWED)
    assert done.returncode == 1
    assert "SPARK_LLM_GATE_HOST is not set" in done.stderr  # past the check, at the Spark half's first need
    assert not (tmp_path / "ran").exists()


def remote_part(tmp_path: Path) -> tuple[str, str]:
    """The script the gate's Spark half sends over ssh and the remote command, as the fake ssh received them."""
    done = gate(tmp_path, "--spark", "--", "-k", "a b", host="user@spark.invalid")
    assert done.returncode == 0, done.stderr
    return (tmp_path / "remote.sh").read_text(), (tmp_path / "remote.cmd").read_text()


def test_the_gate_sends_the_args_quoted_after_its_own_two(tmp_path: Path) -> None:
    _, command = remote_part(tmp_path)
    assert command == "bash -s -- spark-llm-pkg-test 0.13.12 -k a\\ b"


@pytest.mark.parametrize("args", REFUSED, ids=lambda args: " ".join(arg or "''" for arg in args))
def test_the_spark_part_refuses_them_before_anything_runs(tmp_path: Path, args: list[str]) -> None:
    script, _ = remote_part(tmp_path)
    home = tmp_path / "home"
    home.mkdir()
    done = subprocess.run(
        ["/bin/bash", "-s", "--", "spark-llm-pkg-test", "0.13.12", *args],
        input=script,
        capture_output=True,
        text=True,
        env={"PATH": f"{tmp_path}/bin:/usr/bin:/bin", "HOME": str(home)},
        check=False,
    )
    assert done.returncode == 2, done.stderr
    assert "gate: refused pytest argument" in done.stderr
    assert re.search(r"cannot run|No such file", done.stderr) is None  # refused before it looked for uv or the copy


@pytest.mark.parametrize("missing", ["tests/integration", "tests/parity"])
def test_the_spark_part_fails_when_a_tier_folder_is_missing(tmp_path: Path, missing: str) -> None:
    # Both tiers have landed: a tier folder the copied working tree lacks (moved, renamed or deleted) fails the gate
    # before anything runs there, never "no tests yet" (checkpoint 5, F7)
    script, _ = remote_part(tmp_path)
    home = tmp_path / "home"
    for tier in ("tests/integration", "tests/parity"):
        if tier != missing:
            (home / "spark-llm-pkg-test" / tier).mkdir(parents=True)
    done = subprocess.run(
        ["/bin/bash", "-s", "--", "spark-llm-pkg-test", "0.13.12"],
        input=script,
        capture_output=True,
        text=True,
        env={"PATH": f"{tmp_path}/bin:/usr/bin:/bin", "HOME": str(home)},
        check=False,
    )
    assert done.returncode == 1, done.stderr
    assert done.stderr == f"gate: {missing} is missing\n"  # before it looked for uv or took the lock
    assert done.stdout == ""


def test_the_mac_half_runs_its_tests_without_the_callers_pytest_variables(tmp_path: Path) -> None:
    # A PYTEST_ADDOPTS (or PYTEST_PLUGINS, or another PYTEST_ variable) in the caller's environment would narrow or
    # empty the unit run past check_pytest_args (`PYTEST_ADDOPTS=--co`: no test run, status 0). The Mac half drops
    # every PYTEST_ variable before anything runs, as the Spark part does (checkpoint 5, F1).
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(
        f'#!/bin/sh\ncase "$*" in *" pytest "*) echo ran >> "{tmp_path}/ran"; env | grep "^PYTEST_" >> '
        f'"{tmp_path}/pytest-env" ;; esac\nexit 0\n'
    )
    (bin_dir / "uv").chmod(0o755)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path), "PYTEST_ADDOPTS": "--co",
           "PYTEST_PLUGINS": "tests.parity.conftest", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "PYTEST_DEBUG": "1"}  # fmt: skip

    done = subprocess.run(["/bin/bash", str(GATE), "--mac"], capture_output=True, text=True, env=env, cwd=ROOT,
                          check=False)  # fmt: skip

    assert done.returncode == 0, done.stderr
    assert (tmp_path / "ran").read_text() == "ran\n"
    assert (tmp_path / "pytest-env").read_text() == ""


def test_both_halves_drop_the_pytest_variables_with_one_function() -> None:
    text = GATE.read_text()
    assert text.count("drop_injected_env\n") == 2  # in mac_half and in gate_remote, from the block sent to the Spark


# ---------------------------------------------------------------- what reaches the gate's pytest runs (ruling CP5-2)

INJECTED = {
    "UV_ENV_FILE": "/elsewhere/x.env", "UV_PROJECT": "/elsewhere", "UV_WORKING_DIR": "/elsewhere", "UV_NO_PROJECT": "1",
    "UV_ISOLATED": "1", "UV_PROJECT_ENVIRONMENT": "/elsewhere/venv", "UV_NO_SYNC": "1", "PYTHONPATH": "/elsewhere/site",
    "PYTEST_ADDOPTS": "--co",
}  # fmt: skip


def mac_gate(tmp_path: Path, report: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """`tools/gate.sh --mac` with a uv that notes each call's argv (and, for the test run, its PYTEST_, UV_ and
    PYTHON* variables, and whether a Python it starts with that environment runs an assert), writes `report` as the
    test run's JUnit report, runs tools/no_xfail.py for real and does nothing else."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(
        "#!/bin/sh\n"
        f'echo "$*" >> "{tmp_path}/calls"\n'
        'case "$*" in\n'
        "  *no_xfail.py*)\n"
        '    while [ "$1" != -I ]; do shift; done\n'
        f'    exec "{sys.executable}" "$@" ;;\n'
        '  *" pytest "*)\n'
        f'    env | grep -E "^(PYTEST_|UV_|PYTHON)" >> "{tmp_path}/pytest-env"\n'
        # whether the interpreter this run starts would run an assert: `assert False` fails (1), or is stripped (0)
        f'    "{sys.executable}" -c "assert False" </dev/null 2>/dev/null; echo $? >> "{tmp_path}/asserts"\n'
        '    for a in "$@"; do case $a in --junitxml=*) out=${a#--junitxml=} ;; esac; done\n'
        f"    printf '%s' '{report}' > \"$out\" ;;\n"
        "esac\n"
        "exit 0\n"
    )
    (bin_dir / "uv").chmod(0o755)
    full = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path), **(env or {})}
    return subprocess.run(["/bin/bash", str(GATE), "--mac"], capture_output=True, text=True, env=full, cwd=ROOT,
                          check=False)  # fmt: skip


RAN = '<testsuites><testsuite tests="1"><testcase classname="t" name="test_a"/></testsuite></testsuites>'


def test_the_mac_half_fails_when_its_test_run_ran_no_test(tmp_path: Path) -> None:
    # Whatever empties the unit run (an env file, a stray config file, a plugin), it ends with a report that holds no
    # test case: the gate fails there, as the Spark tiers do (no_xfail.py --ran-only; ruling CP5-2)
    done = mac_gate(tmp_path, '<testsuites><testsuite tests="0"/></testsuites>')

    assert done.returncode == 1, done.stdout + done.stderr
    assert "no_xfail: tests: the report holds no test that ran (pytest status 0)" in done.stderr
    assert "gate: FAILED: the tests ran (tools/no_xfail.py --ran-only)" in done.stderr


def test_the_mac_half_passes_when_its_test_run_ran_tests(tmp_path: Path) -> None:
    done = mac_gate(tmp_path, RAN)

    assert done.returncode == 0, done.stdout + done.stderr
    assert "no_xfail: tests: 1 of 1 tests ran" in done.stdout


def test_every_uv_run_of_the_gate_loads_no_env_file_and_gets_nothing_injected(tmp_path: Path) -> None:
    # `uv run` loads the variables of UV_ENV_FILE (PYTEST_ADDOPTS=--co among them: 3925 tests collected, none run,
    # `gate: passed (mac)`, re-review of the checkpoint 5 fix, N2) after drop_injected_env: each uv run of the gate
    # passes --no-env-file, and the variables that point uv at another project, environment or env file, or put
    # modules ahead of the venv's, are dropped
    done = mac_gate(tmp_path, RAN, INJECTED)

    assert done.returncode == 0, done.stdout + done.stderr
    runs = [line for line in (tmp_path / "calls").read_text().splitlines() if line.startswith("run ")]
    # ruff check, ruff format, mypy, pytest, no_xfail, the secret scan, the two docs tools, the oracle drift check
    assert len(runs) == 9 and all(line.startswith("run --frozen --no-env-file ") for line in runs), runs
    seen = (tmp_path / "pytest-env").read_text().splitlines()
    assert [line for line in seen if line.split("=")[0] in INJECTED] == []
    # and every uv run in the script, the Spark part's included
    code = [line for line in GATE.read_text().splitlines() if not line.lstrip().startswith("#")]
    calls = [call for line in code for call in re.findall(r'\buv"? run [^)]*', line)]
    assert len(calls) == 2 and all("--no-env-file" in call for call in calls), calls  # the Mac's `run`, the Spark's


# What changes how Python runs the tests (re-review of the checkpoint 5 fix 2, W1): PYTHONOPTIMIZE strips every assert
# outside a test module or conftest, which pytest does not rewrite (the shared oracle-comparison helpers:
# aider_settings_cases.py, shell_cases.py, oracle_shell.py, tests/fakes), so a real regression passed the Mac half;
# PYTHONWARNINGS, PYTHONINSPECT, PYTHONSTARTUP, PYTHONDEVMODE and the rest change warnings, exits or code run first.
# Every PYTHON* variable of the caller's environment is dropped on both halves.
PYTHON_RUN = {
    "PYTHONOPTIMIZE": "1", "PYTHONINSPECT": "1", "PYTHONWARNINGS": "ignore", "PYTHONSTARTUP": "/elsewhere/s.py",
    "PYTHONDEVMODE": "1", "PYTHONSAFEPATH": "1", "PYTHONNODEBUGRANGES": "1", "PYTHON_GIL": "0", "PYTHONPATH": "/x",
}  # fmt: skip


def test_pythonoptimize_does_not_strip_the_asserts_of_the_gates_test_run(tmp_path: Path) -> None:
    done = mac_gate(tmp_path, RAN, {"PYTHONOPTIMIZE": "1"})

    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "asserts").read_text() == "1\n"  # `assert False` failed: the test run's asserts run


def test_no_python_variable_of_the_caller_reaches_the_gates_test_run(tmp_path: Path) -> None:
    done = mac_gate(tmp_path, RAN, PYTHON_RUN)

    assert done.returncode == 0, done.stdout + done.stderr
    assert [line for line in (tmp_path / "pytest-env").read_text().splitlines() if line.startswith("PYTHON")] == []


def test_the_spark_part_drops_the_python_variables_too(tmp_path: Path) -> None:
    script, _ = remote_part(tmp_path)
    block = script[: script.index("set -euo pipefail\ngate_remote()")]  # the functions sent ahead of gate_remote
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "KEEP": "1", **PYTHON_RUN}

    done = subprocess.run(["/bin/bash", "-c", block + "\ndrop_injected_env\nenv"], capture_output=True, text=True,
                          env=env, check=False)  # fmt: skip

    assert done.returncode == 0, done.stderr
    names = [line.split("=", 1)[0] for line in done.stdout.splitlines()]
    assert "KEEP" in names
    assert [name for name in names if name.startswith("PYTHON")] == []


def test_every_pytest_run_of_the_gate_names_its_config_file() -> None:
    # pytest takes the first config file it finds from the tests' folder up: a stray tests/pytest.ini (untracked, or
    # copied to the Spark by the gate's rsync) would replace pyproject.toml's settings and add any option, --co among
    # them. Each of the gate's three pytest runs names pyproject.toml (-c), so no other file can (ruling CP5-2).
    text = GATE.read_text()
    assert text.count("pytest -c pyproject.toml tests ") == 1  # the Mac unit run
    assert text.count('pytest -c pyproject.toml "$tier" ') == 1  # the integration tier
    assert text.count('"$dir/.venv/bin/pytest" -c pyproject.toml "$tier" ') == 1  # the parity tier


def test_a_stray_config_file_changes_a_run_unless_the_config_file_is_named(pytester: pytest.Pytester) -> None:
    pytester.makepyprojecttoml('[tool.pytest.ini_options]\naddopts = "-q"\n')
    pytester.makepyfile(**{"tests/test_a": "def test_a():\n    pass\n"})
    (pytester.path / "tests" / "pytest.ini").write_text("[pytest]\naddopts = --co\n")

    stray = pytester.runpytest_subprocess("-p", "no:cacheprovider", "tests")
    named = pytester.runpytest_subprocess("-p", "no:cacheprovider", "-c", "pyproject.toml", "tests")

    stray.assert_outcomes()  # collected, not run
    assert "1 test collected" in stray.stdout.str()
    named.assert_outcomes(passed=1)


# pytest's config file names: pytest 9's own first (_pytest/config/findpaths.py), then the older ones
PYTEST_CONFIG_NAMES = frozenset(
    {"pytest.toml", ".pytest.toml", "pytest.ini", ".pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"}
)


def config_files(root: Path) -> list[str]:
    """Every file of one of pytest's config names under the checkout `root` that git tracks or would (untracked, not
    ignored), relative to it and sorted: the gate's rsync copies no ignored file, and -c pyproject.toml makes any
    other inert. The check of the committed tree and its self-test both call it (review of Task 24, F4)."""
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        capture_output=True, text=True, check=True,
    ).stdout.split("\0")  # fmt: skip
    return sorted(path for path in listed if path and Path(path).name in PYTEST_CONFIG_NAMES)


def test_the_committed_pytest_config_selects_by_marker_only_and_is_the_only_one() -> None:
    # pyproject.toml's own addopts is part of every gate run: it may only leave out tests/spark (-m 'not spark'), never
    # add an option that changes what runs (--co, -p, --deselect, ...); and no other pytest config file is in the tree
    found = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"]
    assert set(found) == {"ini_options"}
    assert found["ini_options"]["addopts"] == "-m 'not spark'"
    assert config_files(ROOT) == ["pyproject.toml"]


# written out, not PYTEST_CONFIG_NAMES: a name dropped from the check must fail its case here
@pytest.mark.parametrize("name", ["pytest.toml", ".pytest.toml", "pytest.ini", ".pytest.ini", "tox.ini", "setup.cfg",
                                  "pyproject.toml"])  # fmt: skip
def test_the_config_file_check_sees_a_new_config_file_but_not_an_ignored_one(tmp_path: Path, name: str) -> None:
    # The check above (config_files): a config file of any of pytest's names in a folder git keeps is seen, tracked
    # or not; one in an ignored folder (a state folder at the top of a checkout, /results/) is not
    root = tmp_path / "repo"
    (root / "tests").mkdir(parents=True)
    (root / "results").mkdir()
    (root / ".gitignore").write_text("/results/\n")
    (root / "tests" / name).write_text("")
    (root / "results" / name).write_text("")
    subprocess.run(["git", "init", "-q", str(root)], check=True)

    assert config_files(root) == [f"tests/{name}"]
    subprocess.run(["git", "-C", str(root), "add", f"tests/{name}"], check=True)
    assert config_files(root) == [f"tests/{name}"]  # tracked now: seen once
