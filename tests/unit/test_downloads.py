"""Downloads: the Hugging Face CLI and `hf download`, resumable `curl` with a pinned size, SHA-256 checks remembered in
`.spark-llm-verified`, linking a file another set holds, pinned release tarballs, and the disk preflight
(spark-llm.sh hf_cli 235-242, make_dirs and preflight 249-256, download 270-280, st_ok/st_verify 590-612, st_curl
614-624, st_fetch 625-640, tf_install 851-870, vg_install 922-938).

Where the oracle can run here, its own functions are the reference (oracle_shell): their dry-run lines, their messages
and the verified-cache file they write are compared with the package's. Everything else runs on the fakes."""

import dataclasses
import hashlib
import os
import re
import secrets
import shlex
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from spark_llm.core.downloads import GATED_NOTE, VERIFIED, Downloads, make_dirs, split_source
from spark_llm.core.pythons import PACKAGE_BIN
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.schema import Build
from tests.fakes import MemoryFiles
from tests.unit.machine import HOME, USER, Machine, machine, registry
from tests.unit.oracle_shell import BASE as ORACLE_BASE
from tests.unit.oracle_shell import HOME as ORACLE_HOME
from tests.unit.oracle_shell import call, oracle_calls, oracle_variables, run_bash

HF = str(HOME / "venv" / "bin" / "hf")
SAY = re.compile(r"\x1b\[1m(.*)\x1b\[0m")
PYTHON3 = Path("/usr/bin/python3")
# GNU `stat -L -c '%s %Y'` and `stat -c %s` for the oracle's functions, on any machine (the Mac's stat is BSD's).
STAT = r"""stat(){ "$PY" -c 'import os, sys; s = os.stat(sys.argv[-1]); print(s.st_size, s.st_mtime_ns // 10**9)' "$@" \
  | { if [ "$2" = %s ] || [ "$3" = %s ]; then cut -d" " -f1; else cat; fi; }; }"""
STAT_ENV = {"PY": sys.executable}
# bash 3.2 (the Mac's) reads an empty array as unbound under `set -u` ("${pats[@]}" for a build without include
# patterns); bash 4.4 and later, the Spark's included, do not. Turned off only around the oracle's `download`.
EMPTY_ARRAYS = "set +u; "
SHA = "a" * 64
# A modification time whose float rounds up to the next second (review of Task 11, F1): `stat -c %Y` prints
# 1700000000 for it, int(st_mtime) gives 1700000001.
ROUNDS_UP_NS = 1_700_000_000_999_999_900


def shown(m: Machine) -> list[tuple[str, str]]:
    return [(line.kind, line.text) for line in m.console.lines]


def oracle_shown(output: str) -> list[tuple[str, str]]:
    """The oracle's output as console lines: a bold line is a `say`, any other an `info`."""
    lines: list[tuple[str, str]] = []
    for line in output.split("\n") if output else []:
        match = SAY.fullmatch(line)
        lines.append(("say", match[1]) if match else ("info", line))
    return lines


def oracle_run(body: str, env: dict[str, str] | None = None, prelude: str = "") -> tuple[int, str]:
    [(status, output)] = oracle_calls([body], env=env, prelude=prelude)
    return status, output


def oracle_machine(*, dry_run: bool = True, env: dict[str, str] | None = None) -> Machine:
    """A machine whose state folder is the one the oracle's functions use here (oracle_shell.BASE)."""
    m = machine(
        {"HOME": ORACLE_HOME, "SPARK_LLM_HOME": ORACLE_BASE, "PATH": "/usr/bin", **(env or {})}, dry_run=dry_run
    )
    m.files.add_file(PYTHON3, mode=0o755)
    return m


def build(model: str, engine: str) -> Build:
    return registry().resolve(model, engine)


def strata_files(model: str) -> list[tuple[str, int, str]]:
    """A DeepSeek set's pinned files, (SHA-256, size, name), from its declaration."""
    files = build(model, "strata").options["files"]
    assert isinstance(files, list)
    return [(sha, int(size), name) for sha, size, name in (line.split(" ", 2) for line in files)]


# ---------------------------------------------------------------- hf download


def test_include_one_flag_per_pattern() -> None:
    # `hf download` reads a second pattern after one --include as a file name: one flag per pattern (spark-llm.sh 277).
    b = build("flashnext-abl", "llamacpp")
    m = machine()

    Downloads(m.ctx).hf_download(b.repo, b.revision, b.include, m.ctx.paths.models / b.folder)

    [run] = m.commands.runs
    assert len(b.include) == 2
    assert run.argv == [
        HF, "download", b.repo,
        "--include", b.include[0], "--include", b.include[1],
        "--local-dir", str(HOME / "models" / b.folder),
    ]  # fmt: skip


def test_revision_passed_when_pinned() -> None:
    pinned, unpinned = build("flashnext", "llamacpp"), build("qwen27b-abl", "vllm")
    m = machine()

    for b in (pinned, unpinned):
        Downloads(m.ctx).hf_download(b.repo, b.revision, b.include, m.ctx.paths.models / b.folder)

    first, second = m.commands.runs
    assert pinned.revision is not None and unpinned.revision is None and unpinned.include == []
    assert first.argv == [
        HF, "download", pinned.repo,
        "--include", pinned.include[0], "--revision", pinned.revision,
        "--local-dir", str(HOME / "models" / pinned.folder),
    ]  # fmt: skip
    assert second.argv == [HF, "download", unpinned.repo, "--local-dir", str(HOME / "models" / unpinned.folder)]
    assert ("say", f"Downloading {pinned.repo} at {pinned.revision} ({pinned.include[0]})") in shown(m)
    assert ("say", f"Downloading {unpinned.repo}") in shown(m)


@pytest.mark.parametrize("b", registry().builds(), ids=lambda b: f"{b.model}:{b.engine}")
def test_hf_download_prints_what_the_oracles_download_prints(b: Build) -> None:
    # Every build, dry run: the gated note (no token here), the say line and the `+ hf download ...` line.
    m = oracle_machine()
    status, output = oracle_run(f"DRY=1; {EMPTY_ARRAYS}{call('download', b.model, b.engine)}")

    Downloads(m.ctx).hf_download(b.repo, b.revision, b.include, m.ctx.paths.models / b.folder)

    assert status == 0
    assert shown(m) == oracle_shown(output)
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
    assert texts[-1] == f"Downloading {b.repo} ({b.include[0]})"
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
    assert shown(m) == oracle_shown(output)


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
    argv = [HF, "download", b.repo, "--include", b.include[0], "--local-dir", str(HOME / "models" / b.folder)]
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
    assert shown(m) == oracle_shown(output)
    assert shown(m)[0] == ("say", f"Installing the Hugging Face CLI into {ORACLE_BASE}/venv")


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
    assert pip.argv == [str(HOME / "venv" / "bin" / "pip"), "install", "-q", "-U", "huggingface_hub[cli]"]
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


# ---------------------------------------------------------------- the verified cache


def _stamp_case(tmp_path: Path, linked: bool, mtime_ns: int) -> tuple[Path, Path, bytes, str]:
    """A file on real disk as the oracle needs it: (the folder it is named in, the file itself, its bytes, its
    SHA-256). With `linked`, the name is a link to a file of another name in another folder."""
    data = b"a pinned shard\n" * 7
    store = tmp_path / ("store" if linked else "set")
    store.mkdir()
    real = store / ("a-real.gguf" if linked else "a.gguf")
    real.write_bytes(data)
    os.utime(real, ns=(mtime_ns, mtime_ns))
    folder = store
    if linked:
        folder = tmp_path / "set"
        folder.mkdir()
        (folder / "a.gguf").symlink_to(Path("..") / "store" / "a-real.gguf")
    return folder, real, data, hashlib.sha256(data).hexdigest()


# Lines already in the file: the same name with older values (dropped), others kept as awk keeps them: a blank line, a
# line whose fourth field is the name followed by more (dropped: awk compares $4 only), the name inside another name
# or in another field (kept), spaces around fields, and a last line without its newline (awk ends it with one).
EARLIER = (
    "{zero} 105 1600000000 {name}\n{one} 5 1600000000 b.gguf\n\n"
    "   {two}  7  9  c.gguf\n{three} 1 2 {name} extra\n{one} 3 4 x{name}\n{name} 3 4 d.gguf\n{four} 1 2"
)


@pytest.mark.parametrize("mtime_ns", [1_700_000_000_500_000_000, ROUNDS_UP_NS], ids=["mtime", "mtime-rounds-up"])
@pytest.mark.parametrize("linked", [False, True], ids=["file", "link"])
def test_verified_cache_line_format_matches_oracle(tmp_path: Path, linked: bool, mtime_ns: int) -> None:
    folder, real, data, sha = _stamp_case(tmp_path, linked, mtime_ns)
    earlier = EARLIER.format(zero="0" * 64, one="1" * 64, two="2" * 64, three="3" * 64, four="4" * 64, name=real.name)
    stamp = real.parent / VERIFIED
    stamp.write_text(earlier)
    status, output = oracle_run(call("st_verify", str(folder), sha, str(len(data)), "a.gguf"), STAT_ENV, STAT)
    oracle_stamp = stamp.read_bytes()
    # The package, on a machine holding the same file, link and earlier lines.
    m = machine()
    m.files.add_file(real, data, mtime_ns=mtime_ns)
    if linked:
        m.files.add_symlink(folder / "a.gguf", Path("..") / "store" / "a-real.gguf")
    m.files.add_file(stamp, earlier)
    m.commands.answer(["sha256sum"], f"{sha}  -\n", input_file=real)

    hashed_now = not Downloads(m.ctx).verify(folder, "a.gguf", sha, len(data))

    assert (status, oracle_shown(output)) == (0, [("say", "Checking a.gguf against its pinned SHA-256")])
    assert hashed_now and shown(m) == oracle_shown(output)
    assert m.files.read_bytes(stamp) == oracle_stamp
    assert oracle_stamp.endswith(f"{sha} {len(data)} 1700000000 {real.name}\n".encode())
    assert not m.files.exists(Path(f"{stamp}.new"))
    # Each tool trusts the other's line: the oracle's st_ok accepts it, and so does the package's verified().
    ok_status, _ = oracle_run(call("st_ok", str(folder), sha, str(len(data)), "a.gguf"), STAT_ENV, STAT)
    assert ok_status == 0
    assert Downloads(m.ctx).verified(folder, "a.gguf", sha, len(data))


def test_verified_cache_takes_whole_seconds_as_stat_does() -> None:
    # The field is `stat -L -c %Y`: whole seconds of the nanoseconds, truncated, never a rounded float; otherwise the
    # two tools never accept each other's line for such a file (review of Task 11, F1).
    m = machine()
    shard = HOME / "models" / "set" / "a.gguf"
    m.files.add_file(shard, size=1000, mtime_ns=ROUNDS_UP_NS)
    m.files.add_file(shard.parent / VERIFIED, f"{SHA} 1000 1700000000 a.gguf\n")  # as the oracle writes it
    m.commands.answer(["sha256sum"], f"{SHA}  -\n", input_file=shard)
    downloads = Downloads(m.ctx)

    trusted = downloads.verified(shard.parent, "a.gguf", SHA, 1000)
    m.files.remove(shard.parent / VERIFIED)
    downloads.verify(shard.parent, "a.gguf", SHA, 1000)

    assert trusted
    assert m.files.read_text(shard.parent / VERIFIED) == f"{SHA} 1000 1700000000 a.gguf\n"


def test_verified_cache_rehashes_after_mtime_change() -> None:
    # The cache holds while the file keeps its size and modification time (spark-llm.sh 584-586): a touched file is
    # hashed again and its line replaced.
    m = machine()
    shard = HOME / "models" / "set" / "a.gguf"
    m.files.add_file(shard, size=1000, mtime=1_700_000_000.0)
    m.commands.answer(["sha256sum"], f"{SHA}  -\n", input_file=shard, repeat=True)
    downloads = Downloads(m.ctx)
    stamp = shard.parent / VERIFIED

    first = downloads.verify(shard.parent, "a.gguf", SHA, 1000)
    second = downloads.verify(shard.parent, "a.gguf", SHA, 1000)
    hashes_so_far = len(m.commands.queries)
    m.files.remove(shard)
    m.files.add_file(shard, size=1000, mtime=1_700_000_500.0)  # touched: same size, new time
    stale = downloads.verified(shard.parent, "a.gguf", SHA, 1000)
    third = downloads.verify(shard.parent, "a.gguf", SHA, 1000)

    assert (first, second, third) == (False, True, False)  # True: known good from the cache, nothing hashed
    assert (hashes_so_far, len(m.commands.queries), stale) == (1, 2, False)
    assert m.files.read_text(stamp) == f"{SHA} 1000 1700000500 a.gguf\n"
    assert m.console.texts("say") == ["Checking a.gguf against its pinned SHA-256"] * 2


@pytest.mark.parametrize(
    "case",
    ["missing", "wrong-size", "wrong-hash", "wrong-size-cached-line"],
)
def test_verify_refusals_are_the_oracles(tmp_path: Path, case: str) -> None:
    # The file is never deleted here (the message says to); a line for another size never vouches for it.
    folder = tmp_path / "set"
    folder.mkdir()
    data = b"twelve bytes"
    pinned_size = len(data) + (1 if case.startswith("wrong-size") else 0)
    if case != "missing":
        (folder / "a.gguf").write_bytes(data)
        os.utime(folder / "a.gguf", (1_700_000_000, 1_700_000_000))
    if case == "wrong-size-cached-line":
        (folder / VERIFIED).write_text(f"{SHA} {pinned_size} 1700000000 a.gguf\n")
    sha = hashlib.sha256(data).hexdigest() if case != "wrong-hash" else SHA
    status, output = oracle_run(call("st_verify", str(folder), sha, str(pinned_size), "a.gguf"), STAT_ENV, STAT)
    m = machine()
    m.files.add_dir(folder)
    if case != "missing":
        m.files.add_file(folder / "a.gguf", data, mtime=1_700_000_000.0)
    if case == "wrong-size-cached-line":
        m.files.add_file(folder / VERIFIED, f"{SHA} {pinned_size} 1700000000 a.gguf\n")
    m.commands.answer(["sha256sum"], f"{hashlib.sha256(data).hexdigest()}  -\n", input_file=folder / "a.gguf")

    with pytest.raises(SparkLlmError) as raised:
        Downloads(m.ctx).verify(folder, "a.gguf", sha, pinned_size)

    assert status == 1
    assert oracle_shown(output)[-1] == ("info", f"error: {raised.value}")
    assert shown(m) == oracle_shown(output)[:-1]  # what it said before failing (the Checking line, once hashed)
    assert m.files.exists(folder / "a.gguf") == (case != "missing")


def test_verify_a_failing_sha256sum_ends_the_run() -> None:
    # `got=$(sha256sum < "$f")` under set -e: sha256sum's own status and message end the script.
    m = machine()
    shard = HOME / "models" / "set" / "a.gguf"
    m.files.add_file(shard, size=10)
    m.commands.answer(["sha256sum"], stderr="sha256sum: -: Input/output error\n", returncode=1, input_file=shard)

    with pytest.raises(CommandFailed) as raised:
        Downloads(m.ctx).verify(shard.parent, "a.gguf", SHA, 10)

    assert (raised.value.argv, raised.value.returncode) == (["sha256sum"], 1)
    assert (raised.value.stderr, raised.value.shown) == ("sha256sum: -: Input/output error\n", False)
    assert not m.files.exists(shard.parent / VERIFIED)


def test_verify_under_dry_run_describes_the_check() -> None:
    # spark-llm.sh 599: `+ check sha256 of <dir>/<name> is <sha>`, nothing hashed; a file the cache vouches for
    # prints nothing at all.
    folder = Path(ORACLE_BASE) / "models" / "deepseek41" / "shared"
    m = oracle_machine()
    m.files.add_file(Path(f"{folder}/known.gguf"), size=4, mtime=1_700_000_000.0)
    m.files.add_file(folder / VERIFIED, f"{SHA} 4 1700000000 known.gguf\n")
    status, output = oracle_run(f"DRY=1; {call('st_verify', str(folder), SHA, '5', 'UD-Q8_K_XL/a.gguf')}")

    unknown = Downloads(m.ctx).verify(folder, "UD-Q8_K_XL/a.gguf", SHA, 5)
    known = Downloads(m.ctx).verify(folder, "known.gguf", SHA, 4)

    assert status == 0
    assert oracle_shown(output) == [("info", f"+ check sha256 of {folder}/UD-Q8_K_XL/a.gguf is {SHA}")]
    assert shown(m) == oracle_shown(output)
    assert (unknown, known) == (False, True)
    assert m.commands.queries == []


def test_verified_is_false_for_anything_but_a_vouched_file() -> None:
    m = machine()
    folder = HOME / "models" / "set"
    m.files.add_file(folder / "a.gguf", size=4, mtime=1_700_000_000.0)
    m.files.add_dir(folder / "dir.gguf")
    m.files.add_symlink(folder / "gone.gguf", folder / "nowhere.gguf")
    m.files.add_symlink(folder / "loop.gguf", folder / "loop.gguf")
    downloads = Downloads(m.ctx)

    assert not downloads.verified(folder, "a.gguf", SHA, 4)  # no .spark-llm-verified at all
    m.files.add_file(folder / VERIFIED, f"{SHA} 4 1700000000 a.gguf\r\n{SHA} 4 1700000000 dir.gguf\n")
    assert not downloads.verified(folder, "a.gguf", SHA, 4)  # grep -x: the CR is part of the line
    for name in ("dir.gguf", "gone.gguf", "loop.gguf", "missing.gguf"):
        assert not downloads.verified(folder, name, SHA, 4)
    m.files.write_text(folder / VERIFIED, f"x\n{SHA} 4 1700000000 a.gguf\n")
    assert downloads.verified(folder, "a.gguf", SHA, 4)
    assert not downloads.verified(folder, "a.gguf", SHA, 5)  # the pinned size first
    assert not downloads.verified(folder, "a.gguf", "b" * 64, 4)


# ---------------------------------------------------------------- curl, plain and resumable

PART_CURL = [
    "curl", "-fL", "--progress-bar", "--connect-timeout", "30", "--speed-limit", "100000", "--speed-time", "120",
]  # fmt: skip


def resumable_argv(dest: Path, url: str) -> list[str]:
    return [*PART_CURL, "-C", "-", "-o", f"{dest}.part", url]


def test_fetch_is_one_curl() -> None:
    m = machine()
    dest = HOME / "tensorfold" / "tf.tar.gz"
    m.commands.run_returns(["curl", "-fsSL", "-o", str(dest), "https://example.org/tf.tar.gz"], 22)

    failed = Downloads(m.ctx).fetch("https://example.org/tf.tar.gz", dest)
    fetched = Downloads(m.ctx).fetch("https://example.org/tf.tar.gz", dest)

    assert (failed, fetched) == (False, True)
    assert [run.check for run in m.commands.runs] == [False, False]


def test_fetch_with_a_size_is_st_curl_with_or_without_resume() -> None:
    # The Interfaces: `fetch(url, dest, *, resume=False, size=None)`, "with size: as st_curl" (review of Task 11, F2).
    m = machine()
    dest = HOME / "models" / "shared" / "engram.gguf"
    m.files.add_dir(dest.parent)
    url = "https://example.org/engram.gguf"
    part = Path(f"{dest}.part")
    m.commands.run_returns(resumable_argv(dest, url), 0, effect=_grow(m.files, part, 10))
    m.commands.run_returns(resumable_argv(dest, url), 0, effect=_grow(m.files, part, 20))

    by_size = Downloads(m.ctx).fetch(url, dest, size=10)
    m.files.remove(dest)
    by_both = Downloads(m.ctx).fetch(url, dest, resume=True, size=20)

    assert (by_size, by_both) == (True, True)
    assert [run.argv for run in m.commands.runs] == [resumable_argv(dest, url)] * 2
    assert m.files.size(dest) == 20 and not m.files.exists(part)


def test_fetch_refuses_resume_without_a_size() -> None:
    # The oracle's one resumable download is st_curl (`curl ... -C -`, spark-llm.sh 620), always with the pinned size;
    # its other downloads (679, 863, 933) are plain `curl -fsSL -o`. A resume without a size has no oracle form.
    m = machine()

    with pytest.raises(ValueError, match=r"pinned size.*spark-llm\.sh 614-624"):
        Downloads(m.ctx).fetch("https://example.org/a", HOME / "a", resume=True)
    assert m.commands.calls == []


def _grow(files: MemoryFiles, part: Path, size: int) -> Callable[[], None]:
    def effect() -> None:
        files.remove(part)
        files.add_file(part, size=size)

    return effect


def test_fetch_loops_until_the_pinned_size() -> None:
    # spark-llm.sh 618-623: curl -C - until the .part file has the pinned size, 20 s after each break, then mv.
    m = machine()
    dest = HOME / "models" / "shared" / "engram.gguf"
    part = Path(f"{dest}.part")
    m.files.add_dir(dest.parent)
    url = "https://huggingface.co/org/repo/resolve/abc/engram.gguf"
    m.commands.run_returns(resumable_argv(dest, url), 18, effect=_grow(m.files, part, 400))
    m.commands.run_returns(resumable_argv(dest, url), 56, effect=_grow(m.files, part, 700))
    m.commands.run_returns(resumable_argv(dest, url), 0, effect=_grow(m.files, part, 1000))

    fetched = Downloads(m.ctx).fetch(url, dest, resume=True, size=1000)

    assert fetched
    assert [run.argv for run in m.commands.runs] == [resumable_argv(dest, url)] * 3
    assert m.clock.sleeps == [20, 20]
    assert (m.files.size(dest), m.files.exists(part)) == (1000, False)
    assert m.commands.unused() == []


def test_fetch_resumes_without_a_curl_when_the_part_is_complete() -> None:
    m = machine()
    dest = HOME / "models" / "shared" / "engram.gguf"
    m.files.add_file(Path(f"{dest}.part"), size=1000)

    Downloads(m.ctx).fetch("https://example.org/engram.gguf", dest, resume=True, size=1000)

    assert m.commands.runs == []
    assert m.files.size(dest) == 1000


def test_fetch_gives_up_after_40_breaks() -> None:
    m = machine()
    dest = HOME / "models" / "shared" / "engram.gguf"
    m.files.add_dir(dest.parent)
    url = "https://example.org/engram.gguf"
    m.commands.run_returns(resumable_argv(dest, url), 56, repeat=True)

    with pytest.raises(SparkLlmError) as raised:
        Downloads(m.ctx).fetch(url, dest, resume=True, size=1000)

    assert str(raised.value) == "the download of engram.gguf broke off 40 times: run --install again to resume it"
    assert (len(m.commands.runs), m.clock.sleeps) == (40, [20] * 40)


def test_fetch_refuses_a_larger_part() -> None:
    m = machine()
    dest = HOME / "models" / "shared" / "engram.gguf"
    m.files.add_file(Path(f"{dest}.part"), size=1001)

    with pytest.raises(SparkLlmError) as raised:
        Downloads(m.ctx).fetch("https://example.org/engram.gguf", dest, resume=True, size=1000)

    assert str(raised.value) == (
        f"{dest}.part is larger than the pinned file (1000 bytes): delete it and run --install again"
    )
    assert m.commands.runs == []
    assert m.files.exists(Path(f"{dest}.part")) and not m.files.exists(dest)


def test_fetch_under_dry_run_prints_the_oracles_lines() -> None:
    # spark-llm.sh 617, verbatim (three spaces before the parenthesis); a plain fetch is its `run curl` line.
    m = oracle_machine()
    dest = Path(ORACLE_BASE) / "models" / "deepseek41" / "shared" / "engram.gguf"
    url = "https://huggingface.co/org/repo/resolve/abc/engram.gguf"

    Downloads(m.ctx).fetch(url, dest, resume=True, size=1000)
    Downloads(m.ctx).fetch(url, dest)

    assert shown(m) == [
        ("info", f"+ curl -fL -C - -o {dest}.part {url}   (until it has 1000 bytes; then mv {dest}.part {dest})"),
        ("info", f"+ curl -fsSL -o {dest} {url}"),
    ]
    assert m.clock.sleeps == []


# ---------------------------------------------------------------- one pinned file: link it or fetch it

SETS = Path(ORACLE_BASE) / "models" / "deepseek41"


def test_link_or_fetch_downloads_one_pinned_file_as_st_fetch_does() -> None:
    b = build("deepseek41", "strata")
    sha, size, name = strata_files("deepseek41")[0]
    m = oracle_machine()
    status, output = oracle_run(f"DRY=1; {call('st_fetch', b.model, str(SETS / 'ista-iq2xxs'), sha, str(size), name)}")

    Downloads(m.ctx).link_or_fetch(
        SETS / "ista-iq2xxs", name, sha, size, source=f"{b.repo}@{b.revision}", siblings=[], resume=False
    )

    assert status == 0
    assert shown(m) == oracle_shown(output)
    assert shown(m)[-1] == (
        "info",
        f"+ {ORACLE_BASE}/venv/bin/hf download {b.repo} {name} --revision {b.revision} --local-dir {SETS}/ista-iq2xxs",
    )


def test_link_or_fetch_with_resume_is_st_curl() -> None:
    # The Engram: above huggingface_hub's 50 GB limit for plain HTTP, so curl from the resolve URL (spark-llm.sh 637).
    b = build("deepseek41", "strata")
    engram, sources, shared_files = b.options["engram"], b.options["file_sources"], b.options["shared_files"]
    assert isinstance(engram, str) and isinstance(sources, dict) and isinstance(shared_files, list)
    [(sha, size, _)] = [line.split(" ", 2) for line in shared_files if line.endswith(f" {engram}")]
    folder = Path(ORACLE_BASE) / "models" / str(b.options["shared_folder"])
    m = oracle_machine()
    status, output = oracle_run(f"DRY=1; {call('st_fetch', b.model, str(folder), sha, size, engram)}")

    Downloads(m.ctx).link_or_fetch(folder, engram, sha, int(size), source=sources[engram], siblings=[], resume=True)

    assert status == 0
    assert shown(m) == oracle_shown(output)
    assert shown(m)[0][1].startswith(f"Downloading {engram} (110 GB) from ISTA-DASLab/")


def test_link_or_fetch_links_a_file_a_sibling_set_holds(tmp_path: Path) -> None:
    # spark-llm.sh 631-635: a shard both sets share, hashed in one set's folder, is linked into the other's.
    home = tmp_path / "home"
    sets = home / "spark-llm" / "models" / "deepseek41"
    sha_data = b"shard one\n"
    sha = hashlib.sha256(sha_data).hexdigest()
    name = "shard-00001.gguf"
    for folder in ("atomic-iq2xxs", "ista-iq2xxs", "zz-linked"):
        (sets / folder).mkdir(parents=True)
    (sets / "ista-iq2xxs" / name).write_bytes(sha_data)
    os.utime(sets / "ista-iq2xxs" / name, (1_700_000_000, 1_700_000_000))
    (sets / "ista-iq2xxs" / VERIFIED).write_text(f"{sha} {len(sha_data)} 1700000000 {name}\n")
    (sets / "zz-linked" / name).symlink_to(Path("..") / "ista-iq2xxs" / name)  # a link is never linked to
    env = {**STAT_ENV, "HOME": str(home)}
    target = sets / "atomic-iq2xxs"
    status, output = oracle_run(
        f"DRY=1; {call('st_fetch', 'deepseek41-abl', str(target), sha, str(len(sha_data)), name)}", env, STAT
    )
    m = machine({"HOME": str(home), "SPARK_LLM_HOME": str(home / "spark-llm")}, dry_run=True)
    m.files.add_file(sets / "ista-iq2xxs" / name, sha_data, mtime=1_700_000_000.0)
    m.files.add_file(sets / "ista-iq2xxs" / VERIFIED, f"{sha} {len(sha_data)} 1700000000 {name}\n")
    m.files.add_symlink(sets / "zz-linked" / name, Path("..") / "ista-iq2xxs" / name)
    m.files.add_dir(target)
    siblings = [sets / "atomic-iq2xxs", sets / "ista-iq2xxs", sets / "zz-linked"]  # the glob, this set included

    downloads = Downloads(m.ctx)
    downloads.link_or_fetch(target, name, sha, len(sha_data), source="org/x@abc", siblings=siblings, resume=False)

    assert status == 0
    assert shown(m) == oracle_shown(output)
    assert shown(m) == [
        ("say", f"Linking {name} from ista-iq2xxs (the same file)"),
        ("info", f"+ ln -s ../ista-iq2xxs/{name} {target}/{name}"),
    ]


def test_link_or_fetch_links_in_a_real_run() -> None:
    m = machine()
    sets = HOME / "models" / "deepseek41"
    m.files.add_file(sets / "ista" / "a.gguf", size=4, mtime=1_700_000_000.0)
    m.files.add_file(sets / "ista" / VERIFIED, f"{SHA} 4 1700000000 a.gguf\n")
    siblings = [sets / "atomic", sets / "ista"]

    Downloads(m.ctx).link_or_fetch(sets / "atomic", "a.gguf", SHA, 4, source="o/r@x", siblings=siblings, resume=False)

    [run] = m.commands.runs
    assert run.argv == ["ln", "-s", "../ista/a.gguf", f"{sets}/atomic/a.gguf"]
    assert m.files.is_dir(sets / "atomic")  # mkdir -p of the file's folder, in a real run


@pytest.mark.parametrize("sibling", ["unverified", "other-size", "none"])
def test_link_or_fetch_downloads_when_no_sibling_vouches_for_it(sibling: str) -> None:
    m = machine()
    sets = HOME / "models" / "deepseek41"
    if sibling != "none":
        m.files.add_file(sets / "ista" / "UD/a.gguf", size=4 if sibling == "unverified" else 5, mtime=1_700_000_000.0)
        if sibling == "other-size":
            m.files.add_file(sets / "ista" / "UD" / VERIFIED, f"{SHA} 5 1700000000 a.gguf\n")
    target = sets / "atomic"

    Downloads(m.ctx).link_or_fetch(
        target, "UD/a.gguf", SHA, 4, source="org/repo@rev", siblings=[sets / "ista"], resume=False
    )

    [run] = m.commands.runs
    assert run.argv == [HF, "download", "org/repo", "UD/a.gguf", "--revision", "rev", "--local-dir", str(target)]
    assert m.console.texts("say") == ["Downloading UD/a.gguf from org/repo at rev"]
    assert m.files.is_dir(target / "UD")  # dirname "$d/$n"


def test_link_or_fetch_never_links_to_a_sibling_that_holds_only_a_link() -> None:
    # `[ ! -L "$o/$n" ]`: a set that links the file from elsewhere is not a source, even when the file it reaches is
    # vouched for; nor is the set being filled.
    m = machine()
    sets = HOME / "models" / "deepseek41"
    m.files.add_file(sets / "store" / "a.gguf", size=4, mtime=1_700_000_000.0)
    m.files.add_file(sets / "store" / VERIFIED, f"{SHA} 4 1700000000 a.gguf\n")
    m.files.add_symlink(sets / "linked" / "a.gguf", Path("../store/a.gguf"))
    target = sets / "atomic"
    siblings = [target, sets / "linked"]

    Downloads(m.ctx).link_or_fetch(target, "a.gguf", SHA, 4, source="org/repo@rev", siblings=siblings, resume=False)

    [run] = m.commands.runs
    assert run.argv[:3] == [HF, "download", "org/repo"]
    assert Downloads(m.ctx).verified(sets / "linked", "a.gguf", SHA, 4)  # it would have qualified but for the link


def test_link_or_fetch_removes_a_dangling_link_then_fetches() -> None:
    m = machine(dry_run=True)
    target = HOME / "models" / "deepseek41" / "atomic"
    m.files.add_symlink(target / "a.gguf", Path("../ista/gone.gguf"))

    Downloads(m.ctx).link_or_fetch(target, "a.gguf", SHA, 4, source="org/repo@rev", siblings=[], resume=False)

    assert shown(m) == [
        ("info", f"+ rm -f {target}/a.gguf"),
        ("say", "Downloading a.gguf from org/repo at rev"),
        ("info", f"+ {HF} download org/repo a.gguf --revision rev --local-dir {target}"),
    ]


def test_link_or_fetch_leaves_a_file_that_is_there() -> None:
    m = machine()
    target = HOME / "models" / "deepseek41" / "atomic"
    m.files.add_file(target / "a.gguf", size=1)  # any size: st_verify checks it afterwards

    Downloads(m.ctx).link_or_fetch(target, "a.gguf", SHA, 4, source="org/repo@rev", siblings=[], resume=True)

    assert (m.commands.calls, m.console.lines) == ([], [])


def test_split_source_is_the_oracles_expansions() -> None:
    # ${spec%%@*} and ${spec#*@}: the repo before the first @, the revision after it (the whole text without one).
    for spec in ("org/repo@abc", "org/repo@a@b", "org/repo", "org/repo@"):
        status, output = oracle_run(f'spec={shlex.quote(spec)}; printf "%s|%s" "${{spec%%@*}}" "${{spec#*@}}"')
        assert status == 0
        assert split_source(spec) == tuple(output.split("|"))


# ---------------------------------------------------------------- pinned release tarballs

RELEASES = {
    "tensorfold": ("tf_install", "TF_DIR", "TF_VERSION", "TF_SHA256", "tensorfold-{v}-linux-aarch64.tar.gz",
                   "https://github.com/ashhart/TensorFold/releases/download/v{v}", "TensorFold"),
    "velogb10": ("vg_install", "VG_DIR", "VG_VERSION", "VG_SHA256", "{VG_TARBALL}",
                 "https://github.com/sf-stav/veloGB10/releases/download/{v}", "veloGB10"),
}  # fmt: skip


@pytest.mark.parametrize("engine", RELEASES)
def test_release_under_dry_run_prints_the_oracles_lines(engine: str) -> None:
    # spark-llm.sh 857-861 and 927-931: `run mkdir`, `run curl`, then the two described steps (859, 929), verbatim.
    function, folder_var, version_var, sha_var, tarball, url, label = RELEASES[engine]
    values = oracle_variables([folder_var, version_var, sha_var, "VG_TARBALL"])
    version = values[version_var]
    tarball_name = tarball.format(v=version, VG_TARBALL=values["VG_TARBALL"])
    folder = Path(values[folder_var])
    m = oracle_machine()
    status, output = oracle_run(f"DRY=1; {function}")

    Downloads(m.ctx).release(
        f"{url.format(v=version)}/{tarball_name}", values[sha_var], folder,
        expect=folder / "bin" / "x", name=label, version=version,
    )  # fmt: skip

    assert status == 0
    assert oracle_shown(output)[0][1].startswith(f"Installing {label} {version} (")  # the engine's own line
    assert shown(m) == oracle_shown(output)[1:]
    assert shown(m)[2:] == [
        ("info", f"+ check sha256 of {folder}/{tarball_name} is {values[sha_var]}"),
        ("info", f"+ tar -xzf {folder}/{tarball_name} -C {folder}"),
    ]


TF = HOME / "tensorfold"
TARBALL = TF / "tensorfold-1.3.6-linux-aarch64.tar.gz"
TF_URL = "https://github.com/ashhart/TensorFold/releases/download/v1.3.6/tensorfold-1.3.6-linux-aarch64.tar.gz"
TF_BIN = TF / "tensorfold-1.3.6-linux-aarch64" / "bin" / "tensorfold-native"
GET = ["curl", "-fsSL", "-o", str(TARBALL), TF_URL]
CHECK = ["sha256sum", "-c", "--quiet", "-"]
UNPACK = ["tar", "-xzf", str(TARBALL), "-C", str(TF)]


def release_machine(*, get: int = 0, check: int = 0, unpack: int = 0, binary: bool = True) -> Machine:
    """A real run's machine whose curl writes the tarball, whose `sha256sum -c` answers `check` and whose tar
    unpacks the engine (or a tarball without it)."""
    m = machine()
    m.commands.run_returns(GET, get, effect=lambda: m.files.add_file(TARBALL, b"tarball") if get == 0 else None)
    m.commands.run_returns(CHECK, check, cwd=TF, input=f"{SHA}  {TARBALL.name}\n")
    m.commands.run_returns(
        UNPACK, unpack, effect=lambda: m.files.add_file(TF_BIN, mode=0o755) if binary and unpack == 0 else None
    )
    return m


def release(m: Machine) -> None:
    Downloads(m.ctx).release(TF_URL, SHA, TF, expect=TF_BIN, name="TensorFold", version="1.3.6")


def test_release_fetches_checks_and_unpacks() -> None:
    m = release_machine()

    release(m)

    assert [(run.argv, run.cwd, run.input, run.check) for run in m.commands.runs] == [
        (GET, None, None, False),
        (CHECK, TF, f"{SHA}  {TARBALL.name}\n", False),  # ( cd "$TF_DIR" && printf ... | sha256sum -c --quiet - )
        (UNPACK, None, None, False),
    ]
    assert m.files.is_executable(TF_BIN) and m.files.exists(TARBALL)  # the tarball stays, as the oracle leaves it
    assert m.console.lines == []


def test_sha_mismatch_deletes_and_names_file() -> None:
    # spark-llm.sh 866-867: the expected hash is the pin, never the release's own; a tarball off its pin is deleted.
    m = release_machine(check=1)

    with pytest.raises(SparkLlmError) as raised:
        release(m)

    assert str(raised.value) == f"TensorFold 1.3.6 tarball does not match the pinned SHA-256 ({SHA}); deleted it"
    assert not m.files.exists(TARBALL)
    assert [run.argv for run in m.commands.runs] == [GET, CHECK]  # nothing unpacked


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ({"get": 22}, f"TensorFold download failed ({TF_URL})"),
        ({"unpack": 2}, f"could not unpack {TARBALL}"),
        ({"binary": False}, f"the TensorFold 1.3.6 tarball has no {TF_BIN}"),
    ],
    ids=["download", "unpack", "binary"],
)
def test_release_failures_name_the_engine_as_the_oracle_does(failure: dict[str, int], message: str) -> None:
    m = release_machine(**failure)

    with pytest.raises(SparkLlmError) as raised:
        release(m)

    assert str(raised.value) == message


def test_pin_matches_is_the_oracles_check() -> None:
    m = machine()
    m.files.add_dir(TF)
    m.commands.run_returns(CHECK, 1, cwd=TF, input=f"{SHA}  pkg.tar.gz\n")

    assert not Downloads(m.ctx).pin_matches(TF, "pkg.tar.gz", SHA)
    assert Downloads(m.ctx).pin_matches(TF, "pkg.tar.gz", SHA)


# ---------------------------------------------------------------- disk preflight and the state folders


def df_argv(folder: Path) -> list[str]:
    return ["df", "-BG", "--output=avail", str(folder)]


def test_preflight_measures_nearest_parent() -> None:
    # spark-llm.sh 253: a dry run creates nothing, so df measures the nearest existing parent of the state folder.
    new_home = USER / "new" / "spark-llm"
    m = machine({"SPARK_LLM_HOME": str(new_home)}, dry_run=True)
    m.commands.answer(df_argv(USER), "Avail\n   12G\n")

    with pytest.raises(SparkLlmError) as raised:
        Downloads(m.ctx).preflight(registry().engines["tensorfold"], 115)

    assert str(raised.value) == f"need ~115 GB free in {new_home} (have 12 GB)"
    assert not m.files.exists(new_home)
    assert [query.argv for query in m.commands.queries] == [df_argv(USER)]


def test_preflight_makes_the_state_folders_then_measures_them() -> None:
    m = machine()
    m.commands.answer(df_argv(HOME), "Avail\n  900G\n")

    Downloads(m.ctx).preflight(registry().engines["velogb10"], 75)

    assert all(m.files.is_dir(HOME / name) for name in ("models", "logs", "results", "speed"))
    assert m.commands.unused() == []


@pytest.mark.parametrize("engine", ["vllm", None])
def test_preflight_checks_docker_first_for_docker_engines_and_none(engine: str | None) -> None:
    m = machine({"USER": "ada"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "info"], returncode=1)

    with pytest.raises(SparkLlmError, match=r"^cannot talk to Docker \(is ada in the docker group\?\)$"):
        Downloads(m.ctx).preflight(None if engine is None else registry().engines[engine], 80)

    assert not m.files.exists(HOME / "models")  # before make_dirs and df


@pytest.mark.parametrize(
    "output",
    ["Avail\n 120G\n", "", "Avail\n", "Avail\n 007G\n", "Avail\n80G", "Avail\n80G\n\n", " Avail\n1.5T 80G\n"],
)
def test_preflight_reads_df_as_tail_and_tr_do(output: str) -> None:
    # free=$(df -BG --output=avail "$d" | tail -1 | tr -dc 0-9): the digits of the last line, "?" when it has none.
    result = run_bash('printf %s "$OUT" | tail -1 | tr -dc 0-9', {"OUT": output})
    free = result.stdout
    m = machine()
    m.commands.answer(df_argv(HOME), output)
    preflight = Downloads(m.ctx).preflight

    if free and int(free) >= 80:
        preflight(registry().engines["tensorfold"], 80)
    else:
        with pytest.raises(SparkLlmError) as raised:
            preflight(registry().engines["tensorfold"], 80)
        assert str(raised.value) == f"need ~80 GB free in {HOME} (have {free or '?'} GB)"


def test_preflight_ends_the_run_when_df_fails() -> None:
    # Under pipefail the assignment fails with df's status, and set -e ends the script with df's own message.
    m = machine()
    m.commands.answer(df_argv(HOME), stderr="df: /home/ada/spark-llm: Input/output error\n", returncode=1)

    with pytest.raises(CommandFailed) as raised:
        Downloads(m.ctx).preflight(registry().engines["tensorfold"], 80)

    assert (raised.value.argv, raised.value.returncode, raised.value.shown) == (df_argv(HOME), 1, False)


def test_make_dirs_skips_under_dry_run() -> None:
    real, dry = machine(), machine(dry_run=True)

    make_dirs(real.ctx)
    make_dirs(dry.ctx)

    assert [real.files.is_dir(HOME / n) for n in ("models", "logs", "results", "speed")] == [True] * 4
    assert [dry.files.is_dir(HOME / n) for n in ("models", "results", "speed")] == [False] * 3


def test_hashing_is_a_query_on_the_file_itself() -> None:
    # The hash comes from sha256sum reading the file (`< "$f"`), never from the package reading ~110 GB into memory.
    m = machine()
    shard = HOME / "models" / "shared" / "engram.gguf"
    m.files.add_file(shard, size=110_595_290_816)  # a placeholder: reading its bytes fails the test
    m.commands.answer(["sha256sum"], f"{SHA}  -\n", input_file=shard)

    Downloads(m.ctx).verify(shard.parent, "engram.gguf", SHA, 110_595_290_816)

    [query] = m.commands.queries
    assert (query.argv, query.input, query.input_file) == (["sha256sum"], None, shard)
