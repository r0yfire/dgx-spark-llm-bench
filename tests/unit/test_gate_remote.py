"""The gate's Spark part (gate_remote in tools/gate.sh) run whole on the Mac, against stand-ins for what it calls on the
Spark: uv (its version, sync, `python dir`, and the integration tier's pytest run), flock, the venv's python (the
interpreter checks; tools/no_xfail.py runs for real) and tools/parity_sandbox.sh (the parity tier's run). Each stand-in
tier writes the JUnit report a real run would and ends with pytest's status, so what is checked is the gate's own
logic: which tier counts as run, which may select nothing, and what fails the gate (checkpoint 5, F1; ruling CP5-2).
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.test_parity_sandbox import ROOT, remote_part

ONE_CASE = (
    '<testsuites><testsuite name="pytest" tests="1"><testcase classname="t" name="test_a"/></testsuite></testsuites>'
)
NO_CASE = '<testsuites><testsuite name="pytest" tests="0"/></testsuites>'
# A tier that collected nothing: pytest's status 5 and a report with no test case
TIERS = {"ran": (ONE_CASE, 0), "empty": (NO_CASE, 5)}


def write(path: Path, text: str, *, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)


def report_writer(kind: str, log: Path) -> str:
    """A shell body that notes its arguments in `log`, writes the `kind` report at its `--junitxml=` path and ends
    with that kind's status."""
    text, status = TIERS[kind]
    return (
        f'echo "$*" >> "{log}"\n'
        'for a in "$@"; do case $a in --junitxml=*) report=${a#--junitxml=} ;; esac; done\n'
        f"printf '%s' '{text}' > \"$report\"\n"
        f"exit {status}\n"
    )


def spark(tmp_path: Path, integration: str, parity: str) -> tuple[dict[str, str], Path]:
    """A home on the "Spark" holding the copy (both tier folders, .python-version, tools/no_xfail.py, a stand-in
    parity_sandbox.sh and venv python), uv at ~/.local/bin/uv, the state folder for the lock, and a PATH with a
    stand-in flock: the environment to run the gate's Spark part in, and the log the stand-ins note their runs in."""
    home, log = tmp_path / "spark-home", tmp_path / "ran"
    copy = home / "spark-llm-pkg-test"
    for tier in ("tests/integration", "tests/parity"):
        (copy / tier).mkdir(parents=True)
    write(copy / ".python-version", "3.15\n")
    (copy / "tools").mkdir()
    shutil.copy(ROOT / "tools" / "no_xfail.py", copy / "tools" / "no_xfail.py")
    write(copy / "tools" / "parity_sandbox.sh", "#!/bin/sh\n" + report_writer(parity, log), mode=0o755)
    write(
        copy / ".venv" / "bin" / "python",
        "#!/bin/sh\n"
        'case "$*" in\n'
        "  *platform*) echo 3.15.2 ;;\n"
        f'  *base_prefix*) echo "{home}/pydir/cpython-3.15.2" ;;\n'
        f'  *) exec "{sys.executable}" "$@" ;;\n'
        "esac\n",
        mode=0o755,
    )
    write(
        home / ".local" / "bin" / "uv",
        "#!/bin/sh\n"
        'case "$1" in\n'
        "  --version) echo 'uv 0.13.12 (stand-in)'; exit 0 ;;\n"
        "  sync) exit 0 ;;\n"
        f'  python) echo "{home}/pydir"; exit 0 ;;\n'
        "esac\n" + report_writer(integration, log),
        mode=0o755,
    )
    (home / "spark-llm").mkdir()
    write(tmp_path / "spark-bin" / "flock", "#!/bin/sh\nexit 0\n", mode=0o755)
    env = {"PATH": f"{tmp_path / 'spark-bin'}:/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(tmp_path)}
    return env, log


def gate_remote(tmp_path: Path, integration: str, parity: str, *args: str) -> subprocess.CompletedProcess[str]:
    script, _ = remote_part(tmp_path)
    env, _ = spark(tmp_path, integration, parity)
    return subprocess.run(
        ["/bin/bash", "-s", "--", "spark-llm-pkg-test", "0.13.12", *args],
        input=script,
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=60,
    )


@pytest.mark.parametrize("args", [[], ["-q"], ["-v"], ["-x"], ["-ra"], ["--tb=short"], ["--maxfail=1"],
                                  ["--durations=5"], ["-q", "-v", "-x"]])  # fmt: skip
def test_a_tier_that_collects_nothing_fails_unless_the_args_select(tmp_path: Path, args: list[str]) -> None:
    # Args that only report or stop early (-q, -v, -x, -r, --tb, --maxfail, --durations) select no test: a tier that
    # collects none by itself (its tests renamed away, a hook that empties it) fails the gate with them as without
    # them, even when the other tier ran (re-review of the checkpoint 5 fix, N1)
    done = gate_remote(tmp_path, "ran", "empty", *args)

    assert done.returncode == 1, done.stdout + done.stderr
    assert "no_xfail: tests/parity: the report holds no test case: no test ran (pytest status 5)" in done.stderr
    assert "gate: tests/parity ran no test (pytest status 5)" in done.stderr


@pytest.mark.parametrize("args", [["-k", "harness"], ["-m", "not slow"], ["-q", "-k", "harness"]])
def test_a_tier_the_args_select_nothing_of_may_hold_no_test(tmp_path: Path, args: list[str]) -> None:
    # `-k`/`-m` select: a tier they select nothing of (pytest's status 5, no test case) is let through, as long as the
    # other tier ran a test
    done = gate_remote(tmp_path, "ran", "empty", *args)

    assert done.returncode == 0, done.stdout + done.stderr
    assert "gate: tests/parity: pytest status 5" in done.stdout


def test_both_tiers_selecting_nothing_fails_even_when_the_args_select(tmp_path: Path) -> None:
    done = gate_remote(tmp_path, "empty", "empty", "-k", "nothing")

    assert done.returncode == 5, done.stdout + done.stderr
    assert "no integration or parity test ran" in done.stderr


def test_both_tiers_running_pass_and_each_gets_its_report_checked(tmp_path: Path) -> None:
    done = gate_remote(tmp_path, "ran", "ran")

    assert done.returncode == 0, done.stdout + done.stderr
    for tier in ("tests/integration", "tests/parity"):
        assert f"no_xfail: {tier}: 1 tests, none expected to fail or skipped" in done.stdout


def test_the_integration_run_loads_no_env_file_and_no_injected_environment(tmp_path: Path) -> None:
    # uv run would load UV_ENV_FILE's variables (PYTEST_ADDOPTS among them) after the PYTEST_ ones are dropped; the
    # gate's uv run passes --no-env-file, and the variables that would point uv at another project or environment,
    # add an env file, or put modules ahead of the venv's are dropped too (ruling CP5-2)
    script, _ = remote_part(tmp_path)
    env, log = spark(tmp_path, "ran", "ran")
    (tmp_path / "spark-home" / ".local" / "bin" / "uv").write_text(
        (tmp_path / "spark-home" / ".local" / "bin" / "uv")
        .read_text()
        .replace('echo "$*" >> ', f'env | grep -E "^(PYTEST_|UV_|PYTHONPATH=)" >> "{tmp_path}/env"; echo "$*" >> ', 1)
    )
    injected = {"UV_ENV_FILE": str(tmp_path / "x.env"), "UV_PROJECT": "/elsewhere", "UV_WORKING_DIR": "/elsewhere",
                "UV_NO_PROJECT": "1", "UV_ISOLATED": "1", "UV_PROJECT_ENVIRONMENT": "/elsewhere/venv",
                "UV_NO_SYNC": "1", "PYTHONPATH": "/elsewhere/site", "PYTEST_ADDOPTS": "--co"}  # fmt: skip

    done = subprocess.run(["/bin/bash", "-s", "--", "spark-llm-pkg-test", "0.13.12"], input=script,
                          capture_output=True, text=True, env={**env, **injected}, check=False, timeout=60)  # fmt: skip

    assert done.returncode == 0, done.stdout + done.stderr
    [integration] = [line for line in log.read_text().splitlines() if "tests/integration" in line]
    assert integration.startswith("run --no-env-file --no-sync pytest -c pyproject.toml tests/integration ")
    seen = (tmp_path / "env").read_text().splitlines()
    assert [line for line in seen if line.split("=")[0] in injected] == []
