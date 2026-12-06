"""The gate's documentation checks, in its Mac half: tools/check_links.py, tools/readme_numbers.py, and a grep that
fails on any em dash in README.md, docs/, CONTRIBUTING.md or CHANGELOG.md. The gate runs here from a scratch copy
whose `uv` only notes its arguments, so the grep is the one step that reads the copy's files."""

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


def mac_half(repo: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/bash", str(repo / "tools" / "gate.sh"), "--mac"],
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
    assert "run --frozen --no-env-file python -I tools/readme_numbers.py" in calls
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
