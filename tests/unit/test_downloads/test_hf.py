"""hf download and the Hugging Face CLI (spark-llm.sh download 270-280, hf_cli 235-242)."""

import dataclasses
import secrets
from pathlib import Path

import pytest

from spark_llm.core.downloads import GATED_NOTE, Downloads
from spark_llm.core.pythons import PACKAGE_BIN
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.schema import Build
from tests.unit import unpinned
from tests.unit.machine import HOME, USER, machine, registry
from tests.unit.oracle_shell import BASE as ORACLE_BASE
from tests.unit.oracle_shell import call, is_oracle_build
from tests.unit.test_downloads.helpers import (
    EMPTY_ARRAYS,
    HF,
    PYTHON3,
    build,
    oracle_machine,
    oracle_run,
    oracle_shown,
    shown,
)

# ---------------------------------------------------------------- hf download


def test_include_one_flag_per_pattern() -> None:
    # `hf download` reads a second pattern after one --include as a file name: one flag per pattern (spark-llm.sh 277).
    b = build("flashnext-abl", "llamacpp")
    m = machine()

    Downloads(m.ctx).hf_download(b.repo, b.revision, b.include, m.ctx.paths.models / b.folder)

    [run] = m.commands.runs
    assert len(b.include) == 2 and b.revision is not None
    assert run.argv == [
        HF, "download", b.repo,
        "--include", b.include[0], "--include", b.include[1], "--revision", b.revision,
        "--local-dir", str(HOME / "models" / b.folder),
    ]  # fmt: skip


def test_revision_passed_when_pinned() -> None:
    # every build is pinned since Task 24; a download without a revision (as the oracle's unpinned rows) passes none
    pinned = build("flashnext", "llamacpp")
    m = machine()

    Downloads(m.ctx).hf_download(pinned.repo, pinned.revision, pinned.include, m.ctx.paths.models / pinned.folder)
    Downloads(m.ctx).hf_download("org/repo", None, [], m.ctx.paths.models / "x")

    first, second = m.commands.runs
    assert pinned.revision is not None
    assert first.argv == [
        HF, "download", pinned.repo,
        "--include", pinned.include[0], "--revision", pinned.revision,
        "--local-dir", str(HOME / "models" / pinned.folder),
    ]  # fmt: skip
    assert second.argv == [HF, "download", "org/repo", "--local-dir", str(HOME / "models" / "x")]
    assert ("say", f"Downloading {pinned.repo} at {pinned.revision} ({pinned.include[0]})") in shown(m)
    assert ("say", "Downloading org/repo") in shown(m)


ORACLE_BUILDS = [b for b in registry().builds() if is_oracle_build(b)]


@pytest.mark.parametrize("b", ORACLE_BUILDS, ids=lambda b: f"{b.model}:{b.engine}")
def test_hf_download_prints_what_the_oracles_download_prints(b: Build) -> None:
    # Every build the oracle has a row for, dry run: the gated note (no token here), the say line and the
    # `+ hf download ...` line.
    m = oracle_machine()
    status, output = oracle_run(f"DRY=1; {EMPTY_ARRAYS}{call('download', b.model, b.engine)}")

    Downloads(m.ctx).hf_download(b.repo, b.revision, b.include, m.ctx.paths.models / b.folder)

    assert status == 0
    assert [(kind, unpinned.line(text)) for kind, text in shown(m)] == oracle_shown(output)  # Task 24's pins aside
    assert shown(m)[0] == ("say", GATED_NOTE)


@pytest.mark.parametrize(
    ("env", "token_files", "noted"),
    [
        ({}, {}, True),
        ({"HF_TOKEN": "<token>"}, {}, False),
        ({"HF_TOKEN": ""}, {}, True),  # set but empty: ${HF_TOKEN:-}
        ({}, {USER / ".cache/huggingface/token": "<token>"}, False),  # `hf auth login` writes it there
        ({}, {USER / ".cache/huggingface/token": ""}, True),  # [ -s ]: an empty file is no token
        ({"HF_HOME": "/data/hf"}, {Path("/data/hf/token"): "<token>"}, False),
        ({"HF_HOME": "/data/hf"}, {USER / ".cache/huggingface/token": "<token>"}, True),  # HF_HOME moves it
        ({"HF_HOME": ""}, {USER / ".cache/huggingface/token": "<token>"}, False),  # empty: the default
    ],
    ids=["none", "env", "env-empty", "login", "login-empty", "hf-home", "hf-home-elsewhere", "hf-home-empty"],
)
def test_gated_repo_note_without_token(env: dict[str, str], token_files: dict[Path, str], noted: bool) -> None:
    # spark-llm.sh 273-274: the note shows unless HF_TOKEN is set or a token file holds something. The token itself
    # is generated here and never goes on a command line: hf reads it from its environment or the file.
    token = "test-" + secrets.token_hex(8)
    m = machine({name: value.replace("<token>", token) for name, value in env.items()})
    for path, text in token_files.items():
        m.files.add_file(path, text.replace("<token>", token))
    b = build("cybertiel", "llamacpp")

    Downloads(m.ctx).hf_download(b.repo, b.revision, b.include, m.ctx.paths.models / b.folder)

    texts = m.console.texts("say")
    leaked = any(token in arg for run in m.commands.runs for arg in run.argv) or any(token in t for t in texts)
    assert (GATED_NOTE in texts) == noted
    assert texts[-1] == f"Downloading {b.repo} at {b.revision} ({b.include[0]})"
    assert not leaked


@pytest.mark.parametrize(
    ("env", "token"),
    [({}, None), ({"HF_TOKEN": "x"}, None), ({}, "x"), ({}, "")],
    ids=["none", "env", "token-file", "empty-token-file"],
)
def test_gated_note_rule_is_the_oracles(tmp_path: Path, env: dict[str, str], token: str | None) -> None:
    hf_home = tmp_path / "hf"
    hf_home.mkdir()
    if token is not None:
        (hf_home / "token").write_text(token)
    m = oracle_machine(env={**env, "HF_HOME": str(hf_home)})
    if token is not None:
        m.files.add_file(hf_home / "token", token)
    b = build("cybertiel", "llamacpp")
    status, output = oracle_run(f"DRY=1; {call('download', b.model, b.engine)}", env={**env, "HF_HOME": str(hf_home)})

    Downloads(m.ctx).hf_download(b.repo, b.revision, b.include, m.ctx.paths.models / b.folder)

    assert status == 0
    assert [(kind, unpinned.line(text)) for kind, text in shown(m)] == oracle_shown(output)  # Task 24's pins aside


def test_hf_fetch_is_the_bare_command() -> None:
    # What the drafter download (spark-llm.sh 290) and a pinned file (639) run: no note, no say of its own.
    m = machine()

    Downloads(m.ctx).hf_fetch("z-lab/Qwen3.8-27B-DFlash2", HOME / "models" / "qwen27b-dflash2")
    Downloads(m.ctx).hf_fetch("org/repo", HOME / "models" / "set", files=["a.gguf"], revision="abc")

    assert [run.argv for run in m.commands.runs] == [
        [HF, "download", "z-lab/Qwen3.8-27B-DFlash2", "--local-dir", str(HOME / "models" / "qwen27b-dflash2")],
        [HF, "download", "org/repo", "a.gguf", "--revision", "abc", "--local-dir", str(HOME / "models" / "set")],
    ]
    assert m.console.lines == []


def test_hf_download_skips_an_empty_pattern_as_the_oracle_does() -> None:
    # `for p in "${pats[@]}"; do [ -n "$p" ] && args+=(--include "$p")`: the say line shows the column as written.
    m = machine()

    Downloads(m.ctx).hf_download("org/repo", None, ["a*", "", "b*"], HOME / "models" / "x")

    [run] = m.commands.runs
    assert run.argv == [
        HF,
        "download",
        "org/repo",
        "--include",
        "a*",
        "--include",
        "b*",
        "--local-dir",
        f"{HOME}/models/x",
    ]
    assert m.console.texts("say")[-1] == "Downloading org/repo (a*,,b*)"


def test_gated_note_without_home_looks_for_no_token_file() -> None:
    # Only SPARK_LLM_HOME set: there is no default token file to look at, so the note shows (the oracle would stop on
    # `HOME: unbound variable` there).
    m = machine()
    ctx = dataclasses.replace(m.ctx, settings=m.ctx.settings.model_copy(update={"env": {"SPARK_LLM_HOME": str(HOME)}}))

    Downloads(ctx).hf_download("org/repo", None, [], HOME / "models" / "x")

    assert m.console.texts("say") == [GATED_NOTE, "Downloading org/repo"]


def test_hf_download_failure_ends_the_run() -> None:
    # A failed `run "$BASE/venv/bin/hf" download ...` ends the script with hf's status (set -e): CommandFailed.
    b = build("cybertiel", "llamacpp")
    m = machine()
    assert b.revision is not None
    argv = [HF, "download", b.repo, "--include", b.include[0], "--revision", b.revision, "--local-dir",
            str(HOME / "models" / b.folder)]  # fmt: skip
    m.commands.run_returns(argv, 1)

    with pytest.raises(CommandFailed) as raised:
        Downloads(m.ctx).hf_download(b.repo, b.revision, b.include, m.ctx.paths.models / b.folder)

    assert (raised.value.argv, raised.value.returncode) == (argv, 1)


# ---------------------------------------------------------------- the Hugging Face CLI


def test_ensure_hf_cli_prints_what_the_oracles_hf_cli_prints() -> None:
    m = oracle_machine()
    status, output = oracle_run("DRY=1; hf_cli")

    Downloads(m.ctx).ensure_hf_cli()

    assert status == 0
    assert [(kind, unpinned.line(text)) for kind, text in shown(m)] == oracle_shown(output)  # the pinned version aside
    assert shown(m)[0] == ("say", f"Installing the Hugging Face CLI into {ORACLE_BASE}/venv")
    assert shown(m)[-1][1].endswith(f" huggingface_hub[cli]=={registry().tools['huggingface_hub']}")


def test_ensure_hf_cli_builds_the_venv_on_the_system_python3() -> None:
    # The oracle's python3 is the first on PATH; under `uv run` that would be the package's own, so the venv is made
    # with the package's folder left out of PATH, as the key proxy's python3 is found (core.pythons).
    if PACKAGE_BIN is None:
        pytest.skip("the tests run outside a virtual environment")
    m = machine({"PATH": f"{PACKAGE_BIN}:/usr/bin"})
    m.files.add_file(PACKAGE_BIN / "python3", mode=0o755)
    m.files.add_file(PYTHON3, mode=0o755)

    Downloads(m.ctx).ensure_hf_cli()

    venv, pip = m.commands.runs
    assert venv.argv == ["python3", "-m", "venv", str(HOME / "venv")]
    assert venv.env is not None and venv.env.as_dict()["PATH"] == "/usr/bin"
    pinned = f"huggingface_hub[cli]=={registry().tools['huggingface_hub']}"  # the Spark's version (Task 24)
    assert pip.argv == [str(HOME / "venv" / "bin" / "pip"), "install", "-q", "-U", pinned]
    assert pip.env is None  # the run's own environment, as the oracle's pip gets


def test_ensure_hf_cli_installs_the_pinned_version() -> None:
    m = machine({"PATH": "/usr/bin"})
    m.files.add_file(PYTHON3, mode=0o755)
    pinned = dataclasses.replace(registry(), tools={**registry().tools, "huggingface_hub": "0.36.0"})
    ctx = dataclasses.replace(m.ctx, registry=pinned)

    Downloads(ctx).ensure_hf_cli()

    assert m.commands.runs[-1].argv[-1] == "huggingface_hub[cli]==0.36.0"


def test_ensure_hf_cli_does_nothing_when_hf_is_there() -> None:
    m = machine({"PATH": "/usr/bin"})
    m.files.add_file(PYTHON3, mode=0o755)
    m.files.add_file(HOME / "venv" / "bin" / "hf", mode=0o755)

    Downloads(m.ctx).ensure_hf_cli()

    assert (m.commands.runs, m.console.lines) == ([], [])


def test_ensure_hf_cli_needs_python3_first() -> None:
    # `need python3` comes before the check for hf: without python3 it fails even with hf in place.
    m = machine({"PATH": "/usr/bin"})
    m.files.add_file(HOME / "venv" / "bin" / "hf", mode=0o755)

    with pytest.raises(SparkLlmError, match=r"^missing: python3$"):
        Downloads(m.ctx).ensure_hf_cli()


def test_need_names_the_missing_program() -> None:
    m = machine(which={"curl": "/usr/bin/curl"})

    Downloads(m.ctx).need("curl")
    with pytest.raises(SparkLlmError, match=r"^missing: sha256sum$"):
        Downloads(m.ctx).need("curl", "sha256sum", "git")


def test_a_token_folder_is_a_token_for_the_gated_note() -> None:
    # `[ -s "${HF_HOME:-$HOME/.cache/huggingface}/token" ]` (spark-llm.sh 273) is true for a folder: no note
    m = machine({"HOME": str(USER)})
    m.files.add_dir(USER / ".cache" / "huggingface" / "token")

    Downloads(m.ctx).hf_download("org/repo", None, [], HOME / "models" / "x")

    assert GATED_NOTE not in m.console.texts("say")
