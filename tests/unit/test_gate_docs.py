"""The gate's documentation checks, in its Mac half: tools/check_links.py, tools/readme_numbers/, and a grep that
fails on any em dash in README.md, docs/, CONTRIBUTING.md or CHANGELOG.md. The gate runs here from a scratch copy
whose `uv` only notes its arguments, so the grep is the one step that reads the copy's files. Also what the gate says
around its runs: its last line, which tells a run the extra args narrowed from a full one, and, before the copy to the
Spark (whose `rsync` and `ssh` only note their calls here), the untracked files under tests/ that the copy takes."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EM_DASH = "—"
DOCS = {
    "README.md": "# Top\n\nSee [the engines](docs/engines/vllm.md).\n",
    "docs/engines/vllm.md": "# vLLM\n\nIt drafts with the model's MTP head - 4 tokens by default.\n",
    "CONTRIBUTING.md": "# Contributing\n",
    "CHANGELOG.md": "# Changelog\n\n## 2.0.0\n",
}


def copy(tmp_path: Path, files: dict[str, str]) -> tuple[Path, dict[str, str]]:
    """A scratch checkout holding the gate and `files`, and an environment whose uv notes its calls in uv-calls."""
    repo = tmp_path / "repo"
    (repo / "tools").mkdir(parents=True)
    shutil.copy(ROOT / "tools" / "gate.sh", repo / "tools" / "gate.sh")
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(f'#!/bin/sh\necho "$*" >> "{tmp_path}/uv-calls"\n')
    (bin_dir / "uv").chmod(0o755)
    return repo, {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path), "TMPDIR": str(tmp_path)}


def mac_half(repo: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/bash", str(repo / "tools" / "gate.sh"), "--mac", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=repo,
        check=False,
    )


def test_the_mac_half_runs_both_tools(tmp_path: Path) -> None:
    repo, env = copy(tmp_path, DOCS)

    done = mac_half(repo, env)

    assert done.returncode == 0, done.stderr
    calls = (tmp_path / "uv-calls").read_text().splitlines()
    assert "run --frozen --no-env-file python -I tools/check_links.py" in calls
    assert "run --frozen --no-env-file python -I tools/readme_numbers" in calls
    assert "== gate: no em dash in README.md, docs, CONTRIBUTING.md and CHANGELOG.md" in done.stdout


@pytest.mark.parametrize("name", list(DOCS))
def test_an_em_dash_in_any_of_the_docs_fails_the_gate_naming_where(tmp_path: Path, name: str) -> None:
    files = {**DOCS, name: DOCS[name] + f"\nOne thing {EM_DASH} and another.\n"}
    repo, env = copy(tmp_path, files)
    line = files[name].count("\n")

    done = mac_half(repo, env)

    assert done.returncode == 1
    assert f"{name}:{line}:One thing {EM_DASH} and another." in done.stdout + done.stderr
    assert "gate: FAILED: no em dash in README.md, docs, CONTRIBUTING.md and CHANGELOG.md" in done.stderr


def test_an_em_dash_outside_the_docs_is_not_their_check(tmp_path: Path) -> None:
    repo, env = copy(tmp_path, {**DOCS, "tests/parity/README.md": f"Quoted {EM_DASH} as recorded.\n"})

    done = mac_half(repo, env)

    assert done.returncode == 0, done.stderr


def test_a_missing_doc_fails_the_check(tmp_path: Path) -> None:
    files = dict(DOCS)
    del files["CHANGELOG.md"]
    repo, env = copy(tmp_path, files)

    done = mac_half(repo, env)

    assert done.returncode == 1
    assert "gate: FAILED: no em dash in README.md, docs, CONTRIBUTING.md and CHANGELOG.md" in done.stderr


def test_every_python_tool_of_the_mac_half_runs_isolated(tmp_path: Path) -> None:
    # `python -I`: the script's folder is not put first on sys.path, so an untracked tools/re.py (say) cannot replace
    # a standard module and turn a check into a pass
    repo, env = copy(tmp_path, DOCS)

    assert mac_half(repo, env).returncode == 0
    calls = (tmp_path / "uv-calls").read_text().splitlines()
    tools = [call for call in calls if " python " in call]
    assert [call.split(" python ")[1].split(" tools/")[1].split()[0] for call in tools] == [
        "no_xfail.py", "secret_scan.py", "check_links.py", "readme_numbers", "oracle_drift.py",
    ]  # fmt: skip
    assert all(" python -I tools/" in call for call in tools), tools
    assert "run --frozen --no-env-file python -I tools/oracle_drift.py --against origin/main" in calls


@pytest.mark.parametrize(
    ("args", "last"),
    [
        ([], "gate: passed (mac)"),
        (["--", "-q", "-x", "--tb=short"], "gate: passed (mac)"),  # args that only report or stop early
        (["--", "-k", "docs"], "gate: passed (mac, narrowed by -k/-m)"),
        (["--", "-q", "-m", "not slow"], "gate: passed (mac, narrowed by -k/-m)"),
    ],
)
def test_the_last_line_says_when_extra_args_narrowed_the_run(tmp_path: Path, args: list[str], last: str) -> None:
    repo, env = copy(tmp_path, DOCS)

    done = mac_half(repo, env, *args)

    assert done.returncode == 0, done.stderr
    assert done.stdout.endswith(f"\n{last}\n")


def spark_half(tmp_path: Path, repo: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """The gate's Spark half from the scratch copy, its rsync and ssh noting their calls in `calls`, the output with
    the errors in it, in order."""
    for name in ("rsync", "ssh"):
        drain = "cat > /dev/null\n" if name == "ssh" else ""  # ssh gets the Spark part's script on stdin
        (tmp_path / "bin" / name).write_text(f'#!/bin/sh\necho "{name}" >> "{tmp_path}/calls"\n{drain}')
        (tmp_path / "bin" / name).chmod(0o755)
    return subprocess.run(
        ["/bin/bash", str(repo / "tools" / "gate.sh"), "--spark"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**env, "SPARK_LLM_GATE_HOST": "user@spark.invalid"},
        cwd=repo,
        check=False,
    )


def test_the_untracked_files_under_tests_are_named_before_the_copy_to_the_spark(tmp_path: Path) -> None:
    untracked = {
        "tests/parity/conftest.py": "collect_ignore_glob = ['*']\n",
        "tests/unit/test_new.py": "",
        "tests/__pycache__/x.pyc": "",  # ignored: not named
        "tools/other.py": "",  # not under tests/
        ".gitignore": "__pycache__/\n",
    }
    repo, env = copy(tmp_path, {**DOCS, **untracked})
    subprocess.run(["git", "init", "-q", str(repo)], env=env, check=True)  # nothing is tracked yet

    done = spark_half(tmp_path, repo, env)

    assert done.returncode == 0, done.stdout
    assert (tmp_path / "calls").read_text().splitlines() == ["rsync", "ssh"]
    warning = (
        "gate: warning: untracked files under tests/, copied to the Spark with the working tree:\n"
        "  tests/parity/conftest.py\n"
        "  tests/unit/test_new.py\n"
    )
    assert warning in done.stdout
    assert done.stdout.index(warning) < done.stdout.index("== gate: copy the working tree to the Spark")
    assert done.stdout.endswith("\ngate: passed (spark)\n")


@pytest.mark.parametrize("checkout", [True, False])
def test_without_untracked_files_under_tests_the_copy_warns_of_nothing(tmp_path: Path, checkout: bool) -> None:
    repo, env = copy(tmp_path, {**DOCS, "tools/other.py": ""})
    if checkout:
        subprocess.run(["git", "init", "-q", str(repo)], env=env, check=True)

    done = spark_half(tmp_path, repo, env)

    assert done.returncode == 0, done.stdout
    assert "warning" not in done.stdout
    assert (tmp_path / "calls").read_text().splitlines() == ["rsync", "ssh"]
