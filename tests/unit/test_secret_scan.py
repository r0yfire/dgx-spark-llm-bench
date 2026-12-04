"""Tests for tools/secret_scan.py.

Token-shaped strings are built at run time, so this file never matches a scan pattern itself.
"""

import os
import secrets
import subprocess
import sys
from pathlib import Path

import pytest

SCAN = Path(__file__).resolve().parents[2] / "tools" / "secret_scan.py"

HF_TOKEN = "hf_" + "aB3" * 10
API_KEY = "sk-local-" + "0123456789abcdef" * 2
GITHUB_TOKEN = "ghp_" + "aB3" * 12
GITHUB_PAT = "github_pat_" + "11AB" * 6 + "_" + "c" * 59
PRIVATE_KEY = "-" * 5 + "BEGIN OPENSSH PRIVATE KEY" + "-" * 5

# Keep the user's git configuration (hooks, global excludes) out of the repos these tests create.
GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def scan(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCAN), *args], cwd=cwd, env=GIT_ENV, capture_output=True, text=True, check=False
    )


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, env=GIT_ENV, check=True, capture_output=True)


def assert_not_printed(result: subprocess.CompletedProcess[str], *values: str) -> None:
    output = result.stdout + result.stderr
    for value in values:
        assert value not in output
        assert value[-12:] not in output


def test_secret_scan_finds_hf_token_and_api_key(tmp_path: Path) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text(f"first line\nexport HF_TOKEN={HF_TOKEN}\ncurl -H 'Authorization: Bearer {API_KEY}'\n")
    result = scan(str(notes))
    assert result.returncode == 1
    assert f"{notes}:2: Hugging Face token\n" in result.stdout
    assert f"{notes}:3: spark-llm API key\n" in result.stdout
    assert_not_printed(result, HF_TOKEN, API_KEY)


def test_secret_scan_ignores_placeholders(tmp_path: Path) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text(
        'curl -H "Authorization: Bearer {KEY}" http://{HOSTIP}:8000/v1/models\n'
        "export HF_TOKEN=hf_...\n"
        "the key file holds sk-local-<32 hex digits>\n"
    )
    result = scan(str(notes))
    assert (result.returncode, result.stdout) == (0, "secret scan: clean (1 file scanned)\n")


@pytest.mark.parametrize(
    ("value", "name"),
    [(GITHUB_TOKEN, "GitHub token"), (GITHUB_PAT, "GitHub fine-grained token"), (PRIVATE_KEY, "private key")],
    ids=["github-token", "github-pat", "private-key"],
)
def test_secret_scan_finds_github_tokens_and_private_keys(tmp_path: Path, value: str, name: str) -> None:
    leak = tmp_path / "leak.txt"
    leak.write_text(f"x = '{value}'\n")
    result = scan(str(leak))
    assert result.returncode == 1
    assert f"{leak}:1: {name}\n" in result.stdout
    assert_not_printed(result, value)


def test_secret_scan_literals_file(tmp_path: Path) -> None:
    literal = "lit-" + secrets.token_hex(8)
    literals = tmp_path / "literals.txt"
    literals.write_text(f"\n\n{literal}\n\n")
    recording = tmp_path / "recording.txt"
    recording.write_text(f"ok\nhost {literal} answered\n")
    result = scan("--literals-file", str(literals), str(recording))
    assert result.returncode == 1
    assert f"{recording}:2: literal from --literals-file line 3\n" in result.stdout
    assert_not_printed(result, literal)


def test_secret_scan_literals_file_ignores_blank_lines(tmp_path: Path) -> None:
    literals = tmp_path / "literals.txt"
    literals.write_text("\n  \n\n")
    clean = tmp_path / "clean.txt"
    clean.write_text("nothing to see\n\n")
    assert scan("--literals-file", str(literals), str(clean)).returncode == 0


def test_secret_scan_default_set_is_tracked_staged_and_untracked_not_ignored(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("ignored.txt\n")
    (tmp_path / "tracked.txt").write_text("clean\n")
    (tmp_path / "staged.txt").write_text(f"key {API_KEY}\n")
    git(tmp_path, "add", ".gitignore", "tracked.txt", "staged.txt")
    (tmp_path / "staged.txt").write_text("fixed in the working tree only\n")
    (tmp_path / "untracked.txt").write_text(f"token {HF_TOKEN}\n")
    (tmp_path / "ignored.txt").write_text(f"token {HF_TOKEN}\n")
    sub = tmp_path / "sub"
    sub.mkdir()

    result = scan(cwd=sub)

    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        "staged.txt:1: spark-llm API key (staged)",
        "untracked.txt:1: Hugging Face token",
        "secret scan: 2 findings (4 files scanned)",
    ]
    assert_not_printed(result, HF_TOKEN, API_KEY)


def test_secret_scan_finds_a_token_after_a_nul_byte(tmp_path: Path) -> None:
    cmdline = tmp_path / "cmdline"
    cmdline.write_bytes(b"python3\0-u\0serve.py\0--token\0" + HF_TOKEN.encode() + b"\0")
    result = scan(str(cmdline))
    assert (result.returncode, result.stdout) == (
        1,
        f"{cmdline}:1: Hugging Face token\nsecret scan: 1 finding (1 file scanned)\n",
    )
    assert_not_printed(result, HF_TOKEN)


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be"])
def test_secret_scan_finds_a_utf16_token(tmp_path: Path, encoding: str) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_bytes(f"first line\nkey {API_KEY}\n".encode(encoding))
    result = scan(str(notes))
    assert result.returncode == 1
    assert result.stdout.splitlines()[0] == f"{notes}:2: spark-llm API key (UTF-16)"
    assert_not_printed(result, API_KEY)


def test_secret_scan_finds_literals_in_nul_separated_and_utf16_files(tmp_path: Path) -> None:
    literal = "lit-" + secrets.token_hex(8)
    literals = tmp_path / "literals.txt"
    literals.write_text(f"{literal}\n")
    cmdline = tmp_path / "cmdline"
    cmdline.write_bytes(b"python3\0auth-proxy.py\0--listen\0" + literal.encode() + b":8000\0")
    wide = tmp_path / "wide.txt"
    wide.write_bytes(f"host {literal}\n".encode("utf-16"))
    result = scan("--literals-file", str(literals), str(cmdline), str(wide))
    assert result.returncode == 1
    assert result.stdout.splitlines()[:2] == [
        f"{cmdline}:1: literal from --literals-file line 1",
        f"{wide}:1: literal from --literals-file line 1 (UTF-16)",
    ]
    assert_not_printed(result, literal)


def test_secret_scan_searches_a_symbolic_link_as_its_target(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    (tmp_path / "link").symlink_to(f"/nowhere/{HF_TOKEN}")
    result = scan(cwd=tmp_path)
    assert result.stdout.splitlines() == ["link:1: Hugging Face token", "secret scan: 1 finding (1 file scanned)"]
    assert_not_printed(result, HF_TOKEN)


def test_secret_scan_missing_path_is_an_error(tmp_path: Path) -> None:
    result = scan(str(tmp_path / "absent.txt"))
    assert result.returncode == 2
    assert "absent.txt" in result.stderr


@pytest.mark.parametrize("encoding", ["utf-32", "utf-32-le", "utf-32-be"])
def test_secret_scan_finds_a_utf32_token_with_the_nul_bytes_removed(tmp_path: Path, encoding: str) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_bytes(f"first line\ntoken {HF_TOKEN}\n".encode(encoding))
    result = scan(str(notes))
    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        f"{notes}:2: Hugging Face token (NUL removed)",
        "secret scan: 1 finding (1 file scanned)",
    ]
    assert_not_printed(result, HF_TOKEN)


def test_secret_scan_finds_a_literal_split_by_nul_bytes(tmp_path: Path) -> None:
    literal = "lit-" + secrets.token_hex(8)
    literals = tmp_path / "literals.txt"
    literals.write_text(f"{literal}\n")
    interleaved = tmp_path / "interleaved.bin"
    interleaved.write_bytes(b"x\n" + b"\0".join(bytes([c]) for c in literal.encode()) + b"\0\0\n")
    result = scan("--literals-file", str(literals), str(interleaved))
    assert result.returncode == 1
    assert f"{interleaved}:2: literal from --literals-file line 1 (NUL removed)" in result.stdout.splitlines()
    assert_not_printed(result, literal)


def test_secret_scan_reports_a_find_once_when_an_earlier_reading_already_has_it(tmp_path: Path) -> None:
    cmdline = tmp_path / "cmdline"
    cmdline.write_bytes(b"serve.py\0--token\0" + HF_TOKEN.encode() + b"\0")
    wide = tmp_path / "wide.txt"
    wide.write_bytes(f"key {API_KEY}\n".encode("utf-16-le"))
    result = scan(str(cmdline), str(wide))
    assert result.stdout.splitlines() == [
        f"{cmdline}:1: Hugging Face token",
        f"{wide}:1: spark-llm API key (UTF-16)",
        "secret scan: 2 findings (2 files scanned)",
    ]


def test_secret_scan_refuses_a_literals_file_inside_the_repository_unignored(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    (tmp_path / "clean.txt").write_text("clean\n")
    literals = tmp_path / "literals.txt"
    literals.write_text("lit-" + secrets.token_hex(8) + "\n")
    for args in (["--literals-file", "literals.txt"], ["--literals-file", str(literals), str(tmp_path / "clean.txt")]):
        result = scan(*args, cwd=tmp_path)
        assert result.returncode == 2, result.stdout
        assert "the literals file literals.txt is inside the repository and not ignored" in result.stderr
        assert result.stdout == ""


def test_secret_scan_accepts_an_ignored_literals_file_inside_the_repository(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("secret/\n")
    (tmp_path / "secret").mkdir()
    literal = "lit-" + secrets.token_hex(8)
    (tmp_path / "secret" / "literals.txt").write_text(f"{literal}\n")
    (tmp_path / "notes.txt").write_text(f"a {literal}\n")
    result = scan("--literals-file", "secret/literals.txt", cwd=tmp_path)
    assert result.stdout.splitlines() == [
        "notes.txt:1: literal from --literals-file line 1",
        "secret scan: 1 finding (2 files scanned)",
    ]
    assert_not_printed(result, literal)


def test_secret_scan_accepts_a_literals_file_outside_any_repository(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    literals = outside / "literals.txt"
    literals.write_text("lit-" + secrets.token_hex(8) + "\n")
    clean = outside / "clean.txt"
    clean.write_text("clean\n")
    result = scan("--literals-file", str(literals), str(clean), cwd=outside)
    assert (result.returncode, result.stdout) == (0, "secret scan: clean (1 file scanned)\n")
