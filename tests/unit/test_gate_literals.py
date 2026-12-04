"""tools/gate.sh always has the secret scan look for the Spark's address and the forms of its user name that name the
machine (`/home/<user>`, `<user>@`), taken from SPARK_LLM_GATE_HOST, merged with the optional
SPARK_LLM_GATE_LITERALS_FILE, in a mode-600 file outside the repository that is gone when the gate ends. A bare user
name is not looked for: a short one (such as a first name) matches ordinary words.

The gate's Mac half runs here with a fake `uv` that only notes its arguments and, for the secret scan, copies the
literals file it was given.
"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / "tools" / "gate.sh"


def fake_uv(tmp_path: Path) -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(
        "#!/bin/sh\n"
        f'echo "$*" >> "{tmp_path}/uv-calls"\n'
        'case "$*" in *secret_scan.py*) ;; *) exit 0 ;; esac\n'
        "while [ $# -gt 0 ]; do\n"
        '  if [ "$1" = --literals-file ]; then\n'
        f'    printf "%s" "$2" > "{tmp_path}/literals-path"\n'
        f'    cp "$2" "{tmp_path}/literals-copy"\n'
        f'    ls -l "$2" | cut -c1-10 > "{tmp_path}/literals-mode"\n'
        "  fi\n"
        "  shift\n"
        "done\n"
    )
    (bin_dir / "uv").chmod(0o755)
    return {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path)}


def mac_half(tmp_path: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/bash", str(GATE), "--mac"],
        capture_output=True,
        text=True,
        env={**fake_uv(tmp_path), **env},
        cwd=ROOT,
        check=False,
    )


def literals(tmp_path: Path) -> list[str]:
    return (tmp_path / "literals-copy").read_text().splitlines()


def test_the_scan_looks_for_the_sparks_address_and_user_forms(tmp_path: Path) -> None:
    done = mac_half(tmp_path, SPARK_LLM_GATE_HOST="sparkuser@198.51.100.7")
    assert done.returncode == 0, done.stderr
    assert literals(tmp_path) == ["198.51.100.7", "/home/sparkuser", "sparkuser@"]
    assert (tmp_path / "literals-mode").read_text().strip() == "-rw-------"
    used = Path((tmp_path / "literals-path").read_text())
    assert not used.is_relative_to(ROOT)
    assert not used.exists()  # removed when the gate ended


def test_the_optional_literals_file_is_merged(tmp_path: Path) -> None:
    extra = tmp_path / "extra.txt"
    extra.write_text("first-value\n\nsecond-value\n")
    done = mac_half(tmp_path, SPARK_LLM_GATE_HOST="198.51.100.7", SPARK_LLM_GATE_LITERALS_FILE=str(extra))
    assert done.returncode == 0, done.stderr
    assert literals(tmp_path) == ["198.51.100.7", "first-value", "", "second-value"]
    assert extra.read_text() == "first-value\n\nsecond-value\n"  # the owner's file is only read


def test_an_ssh_url_with_a_port_gives_the_bare_address(tmp_path: Path) -> None:
    done = mac_half(tmp_path, SPARK_LLM_GATE_HOST="ssh://sparkuser@198.51.100.7:2222")
    assert done.returncode == 0, done.stderr
    assert literals(tmp_path) == ["198.51.100.7", "/home/sparkuser", "sparkuser@"]


def test_without_a_host_the_gate_warns_and_scans_with_the_optional_file_only(tmp_path: Path) -> None:
    extra = tmp_path / "extra.txt"
    extra.write_text("only-value\n")
    done = mac_half(tmp_path, SPARK_LLM_GATE_LITERALS_FILE=str(extra))
    assert done.returncode == 0, done.stderr
    assert "SPARK_LLM_GATE_HOST is not set: the secret scan does not look for the Spark's address" in done.stderr
    assert literals(tmp_path) == ["only-value"]


def test_an_unreadable_literals_file_stops_the_gate(tmp_path: Path) -> None:
    done = mac_half(tmp_path, SPARK_LLM_GATE_HOST="198.51.100.7", SPARK_LLM_GATE_LITERALS_FILE=str(tmp_path / "no"))
    assert done.returncode != 0
    assert "SPARK_LLM_GATE_LITERALS_FILE" in done.stderr
    assert not (tmp_path / "literals-copy").exists()
