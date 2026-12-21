"""The Spark tier's own observations and judgments (tests/spark/observe.py), checked against made-up machine output:
what ss, docker and /proc show, read and judged as the design's "Verification on the Spark" defines it. Nothing here
touches a real engine, server, container or state folder."""

import hashlib
import os
import socket
import stat
import threading
from pathlib import Path

import pytest

from tests.spark import observe
from tests.spark.observe import Container, Listener, Process, Snapshot

HOME = Path("/srv/state")

SS = """\
LISTEN 0      4096         0.0.0.0:8000       0.0.0.0:*    users:(("docker-proxy",pid=4100,fd=7))
LISTEN 0      2048       127.0.0.1:8001       0.0.0.0:*    users:(("gb10_inference",pid=4200,fd=12))
LISTEN 0      4096   127.0.0.53%lo:53         0.0.0.0:*
LISTEN 0      128             [::]:22            [::]:*    users:(("sshd",pid=900,fd=4))
LISTEN 0      511            [::1]:8002          [::]:*
LISTEN 0      511                *:9100             *:*    users:(("node_exporter",pid=950,fd=3))
LISTEN 0      511   [fe80::1]%eth0:5353          [::]:*
"""


# ---------------------------------------------------------------- listeners


def test_parse_ss_reads_address_port_and_process() -> None:
    listeners = observe.parse_ss(SS)

    assert [listener.endpoint for listener in listeners] == [
        "0.0.0.0:8000",
        "127.0.0.1:8001",
        "127.0.0.53:53",
        "[::]:22",
        "[::1]:8002",
        "*:9100",
        "[fe80::1]:5353",
    ]
    assert listeners[0].users == 'users:(("docker-proxy",pid=4100,fd=7))'
    assert listeners[2].users == ""


def test_parse_ss_skips_a_header_and_blank_lines() -> None:
    text = "State Recv-Q Send-Q Local Address:Port Peer Address:Port Process\n\n" + SS.splitlines()[0] + "\n"

    assert [listener.endpoint for listener in observe.parse_ss(text)] == ["0.0.0.0:8000"]


@pytest.mark.parametrize(
    ("address", "loopback"),
    [
        ("127.0.0.1", True),
        ("127.0.0.53", True),
        ("::1", True),
        ("::ffff:127.0.0.1", True),
        ("0.0.0.0", False),
        ("*", False),
        ("::", False),
        ("192.168.7.20", False),
        ("fe80::1", False),
    ],
)
def test_is_loopback(address: str, loopback: bool) -> None:
    assert observe.is_loopback(address) is loopback


def test_exposure_allows_bind_port_and_loopback_only() -> None:
    listeners = [
        Listener("0.0.0.0", 8000, "proxy"),
        Listener("127.0.0.1", 8001, "engine"),
        Listener("::1", 8002, "sglang"),
        Listener("0.0.0.0", 8003, "side port"),
        Listener("192.168.7.20", 8000, "lan only"),
        Listener("::", 8000, "every v6 interface"),
    ]

    problems = observe.exposure_problems(listeners, bind="0.0.0.0", port=8000)

    assert problems == [  # [::]:8000 sits beside 0.0.0.0:8000: Docker's publication on both stacks
        "0.0.0.0:8003 (side port) is neither 0.0.0.0:8000 (BIND:PORT) nor on the loopback",
        "192.168.7.20:8000 (lan only) is neither 0.0.0.0:8000 (BIND:PORT) nor on the loopback",
    ]


def test_exposure_reads_a_dual_stack_wildcard_as_every_interface() -> None:
    assert observe.exposure_problems([Listener("*", 8000)], bind="0.0.0.0", port=8000) == []
    assert observe.exposure_problems([Listener("*", 8000)], bind="127.0.0.1", port=8000) == [
        "*:8000 is neither 127.0.0.1:8000 (BIND:PORT) nor on the loopback"
    ]


def test_new_listeners_are_those_the_baseline_lacks() -> None:
    before = [Listener("::", 22), Listener("127.0.0.53", 53)]
    after = [Listener("::", 22, "sshd"), Listener("127.0.0.53", 53), Listener("0.0.0.0", 8000, "proxy")]

    assert observe.new_listeners(before, after) == [Listener("0.0.0.0", 8000, "proxy")]


def test_listening_on_finds_any_address_of_a_port() -> None:
    listeners = observe.parse_ss(SS)

    assert [listener.endpoint for listener in observe.listening_on(listeners, 8002)] == ["[::1]:8002"]
    assert observe.listening_on(listeners, 8010) == []


# ---------------------------------------------------------------- containers


def test_parse_containers_and_ours() -> None:
    text = "llm-qwen27b\t1\nqwen38-flash-next\t\nllm-old\t\nbuildkit\t\nlabeled-only\t1\n\n"

    containers = observe.parse_containers(text)

    assert containers == [
        Container("llm-qwen27b", "1"),
        Container("qwen38-flash-next", ""),
        Container("llm-old", ""),
        Container("buildkit", ""),
        Container("labeled-only", "1"),
    ]
    assert [c.name for c in containers if observe.is_ours(c)] == [
        "llm-qwen27b",
        "qwen38-flash-next",
        "llm-old",
        "labeled-only",
    ]


def test_container_listing_argv_reads_names_and_the_label() -> None:
    assert observe.CONTAINERS_ARGV == ["docker", "ps", "-a", "--format", '{{.Names}}\t{{.Label "spark-llm"}}']


# ---------------------------------------------------------------- the state's names


def test_state_names_are_the_oracles() -> None:
    names = observe.state_names(HOME)

    assert names.markers == (
        "/srv/state/polystrata-data/strata-",
        "/srv/state/strata-dsv41/spark-llm-",
        "/srv/state/tensorfold/",
        "/srv/state/velogb10/velogb10/gb10_inference",
        "auth-proxy.py --listen",
    )
    assert names.pid_files == tuple(
        HOME / name
        for name in (
            ".polystrata.pid",
            ".strata.pid",
            ".tensorfold.pid",
            ".velogb10.pid",
            ".velogb10-proxy.pid",
            ".sglang-proxy.pid",
        )
    )


def test_state_names_are_the_packages_identities(tmp_path: Path) -> None:
    """The harness spells the markers and PID files itself, from the oracle (spark-llm.sh 58-172, 784-785), and the
    package derives them from its declarations: they must agree, so "nothing running" means the same to both."""
    identities = observe.package_identities({"SPARK_LLM_HOME": str(tmp_path), "HOME": str(tmp_path)})
    names = observe.state_names(tmp_path)

    assert sorted({marker for _, marker in identities}) == sorted(names.markers)
    assert sorted({pid_file for pid_file, _ in identities}) == sorted(names.pid_files)


# ---------------------------------------------------------------- /proc


def write_process(proc: Path, pid: int, *, sid: int, comm: str, argv: list[str], environ: dict[str, str]) -> None:
    folder = proc / str(pid)
    folder.mkdir(parents=True)
    # pid (comm) state ppid pgrp session tty ... : 52 fields, field 22 the start time
    rest = ["S", "1", str(sid), str(sid), "0", *["0"] * 14, "777", *["0"] * 30]
    (folder / "stat").write_text(f"{pid} ({comm}) {' '.join(rest)}\n")
    (folder / "comm").write_text(comm + "\n")
    (folder / "cmdline").write_bytes(b"".join(arg.encode() + b"\0" for arg in argv))
    (folder / "environ").write_bytes(b"".join(f"{k}={v}".encode() + b"\0" for k, v in environ.items()))


def test_read_processes_parses_stat_and_cmdline(tmp_path: Path) -> None:
    write_process(
        tmp_path, 4200, sid=4200, comm="gb10 (inference)", argv=["/srv/x/gb10_inference", "--port"], environ={}
    )
    write_process(tmp_path, 4201, sid=4200, comm="worker", argv=["worker"], environ={})
    (tmp_path / "self").mkdir()
    (tmp_path / "meminfo").write_text("MemTotal: 1 kB\n")

    processes = observe.read_processes(tmp_path)

    assert processes == [
        Process(4200, 4200, "gb10 (inference)", ("/srv/x/gb10_inference", "--port")),
        Process(4201, 4200, "worker", ("worker",)),
    ]
    assert observe.session_members(processes, {4200}) == processes
    assert observe.session_members(processes, {1}) == []


def test_read_processes_skips_a_process_that_went_away(tmp_path: Path) -> None:
    (tmp_path / "4300").mkdir()  # no stat: gone between the listing and the read

    assert observe.read_processes(tmp_path) == []


def test_pid_file_fields() -> None:
    assert observe.pid_of_file(b"4200 98765\n") == 4200
    assert observe.pid_of_file(b"4200\n") == 4200
    assert observe.pid_of_file(b"") is None
    assert observe.pid_of_file(b"x 1\n") is None


def test_parse_meminfo_gives_available_bytes() -> None:
    assert observe.parse_meminfo("MemTotal:  128000000 kB\nMemAvailable:  100000000 kB\n") == 100000000 * 1024
    with pytest.raises(ValueError, match="MemAvailable"):
        observe.parse_meminfo("MemTotal: 1 kB\n")


# ---------------------------------------------------------------- nothing running


def quiet_snapshot(**changes: object) -> Snapshot:
    snapshot = Snapshot(
        processes=[Process(1, 1, "systemd", ("/sbin/init",))],
        containers=[Container("buildkit", "")],
        listeners=[Listener("::", 22, "sshd")],
        pid_files=[],
        mem_available=100 * observe.GIB,
    )
    return snapshot._replace(**changes)  # type: ignore[arg-type]


def problems(snapshot: Snapshot) -> list[str]:
    return observe.nothing_running_problems(
        snapshot,
        names=observe.state_names(HOME),
        ports=(8000, 8001, 8002),
        baseline_mem=101 * observe.GIB,
        tolerance=4 * observe.GIB,
    )


def test_nothing_running_when_nothing_is() -> None:
    assert problems(quiet_snapshot()) == []


def test_a_process_holding_a_marker_is_running() -> None:
    proxy = Process(4300, 4300, "python3", ("python3", "-I", "-u", "/x/auth-proxy.py", "--listen", "0.0.0.0:8000"))
    engine = Process(4200, 4200, "gb10_inference", ("/srv/state//velogb10/velogb10/gb10_inference", "--port", "8001"))

    assert problems(quiet_snapshot(processes=[proxy, engine])) == [
        "process 4300 (python3) holds the marker 'auth-proxy.py --listen'",
        "process 4200 (gb10_inference) holds the marker '/srv/state/velogb10/velogb10/gb10_inference'",
    ]


def test_our_containers_are_running() -> None:
    containers = [Container("llm-cybertiel", "1"), Container("qwen38-flash-next", ""), Container("other", "")]

    assert problems(quiet_snapshot(containers=containers)) == [
        "container llm-cybertiel is there (spark-llm=1, or named llm-* or qwen38-flash-next)",
        "container qwen38-flash-next is there (spark-llm=1, or named llm-* or qwen38-flash-next)",
    ]


def test_a_used_port_is_running() -> None:
    listeners = [Listener("::", 22), Listener("127.0.0.1", 8001, "engine"), Listener("0.0.0.0", 8000)]

    assert problems(quiet_snapshot(listeners=listeners)) == [
        "port 8000 is in use (0.0.0.0:8000)",
        "port 8001 is in use (127.0.0.1:8001 engine)",
    ]


def test_a_pid_file_left_is_running() -> None:
    assert problems(quiet_snapshot(pid_files=[HOME / ".velogb10.pid"])) == [
        "the PID file /srv/state/.velogb10.pid is there"
    ]


def test_memory_must_be_back_near_its_baseline() -> None:
    assert problems(quiet_snapshot(mem_available=97 * observe.GIB)) == []  # 4 GiB below: within the tolerance
    assert problems(quiet_snapshot(mem_available=96 * observe.GIB)) == [
        "MemAvailable is 96.0 GiB, 5.0 GiB below its baseline of 101.0 GiB (tolerance 4.0 GiB)"
    ]


def test_take_snapshot_reads_the_machine(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    write_process(proc, 4300, sid=4300, comm="python3", argv=["python3", "auth-proxy.py", "--listen", "x"], environ={})
    (proc / "meminfo").write_text("MemAvailable: 1048576 kB\n")
    home = tmp_path / "home"
    home.mkdir()
    (home / ".sglang-proxy.pid").write_text("4300 777\n")
    answers = {
        tuple(observe.CONTAINERS_ARGV): "llm-x\t1\n",
        tuple(observe.LISTENERS_ARGV): "LISTEN 0 5 0.0.0.0:8000 0.0.0.0:*\n",
    }

    snapshot = observe.take_snapshot(proc=proc, run=lambda argv: answers[tuple(argv)], names=observe.state_names(home))

    assert snapshot.processes == [Process(4300, 4300, "python3", ("python3", "auth-proxy.py", "--listen", "x"))]
    assert snapshot.containers == [Container("llm-x", "1")]
    assert snapshot.listeners == [Listener("0.0.0.0", 8000)]
    assert snapshot.pid_files == [home / ".sglang-proxy.pid"]
    assert snapshot.mem_available == observe.GIB


def test_listeners_argv_shows_the_process() -> None:
    assert observe.LISTENERS_ARGV == ["ss", "-ltnpH"]


# ---------------------------------------------------------------- the key and the canaries


def test_a_secret_never_shows_itself(tmp_path: Path) -> None:
    path = tmp_path / ".api_key"
    path.write_text("sk-local-" + "ab" * 16 + "\n")

    secret = observe.Secret.read(path)

    assert secret is not None
    shown = repr(secret) + str(secret)
    assert "abab" not in shown
    assert secret.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()  # of the file, as written
    assert secret.value.startswith(b"sk-local-") and not secret.value.endswith(b"\n")
    assert observe.Secret.read(tmp_path / "missing") is None


def test_env_names_and_canaries_present() -> None:
    environ = b"PATH=/usr/bin\0HOME=/home/x\0STRATA_API_KEY=k\0CC=canary-cc-1\0"
    canaries = {"HF_TOKEN": "canary-hf-1", "OPENAI_API_KEY": "canary-openai-1", "CC": "canary-cc-1"}

    assert observe.env_names(environ) == ["CC", "HOME", "PATH", "STRATA_API_KEY"]
    assert observe.canaries_present(environ, canaries) == ["CC"]
    assert observe.canaries_present(b"PATH=/usr/bin\0", canaries) == []


def test_canaries_are_new_each_time_and_name_their_variable() -> None:
    first, second = observe.make_canaries(), observe.make_canaries()

    assert sorted(first) == ["CC", "HF_TOKEN", "OPENAI_API_KEY"]
    assert first != second
    assert all(value.startswith(f"spark-llm-canary-{name.lower()}-") for name, value in first.items())


# ---------------------------------------------------------------- the file scan


def test_scan_files_finds_the_key_names_the_file_and_never_the_line(tmp_path: Path) -> None:
    secret = b"sk-local-" + b"cd" * 16
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "server.log").write_bytes(b"started\nkey " + secret + b"\n")
    (tmp_path / "logs" / "clean.log").write_bytes(b"started\n")
    (tmp_path / ".api_key").write_bytes(secret + b"\n")
    os.chmod(tmp_path / ".api_key", 0o600)
    (tmp_path / "cybench").mkdir()
    (tmp_path / "cybench" / ".env").write_bytes(b"OPENAI_API_KEY=" + secret + b"\n")
    os.chmod(tmp_path / "cybench" / ".env", 0o644)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "big.gguf").write_bytes(secret + b"\0" * 256)
    (tmp_path / "link").symlink_to(tmp_path / "logs" / "server.log")

    scan = observe.scan_files(tmp_path, [secret], allowed=(".api_key", "cybench/.env"), limit=128)

    assert scan.hits == ["logs/server.log"]
    assert scan.allowed == {".api_key": 0o600, "cybench/.env": 0o644}
    assert scan.large == ["models/big.gguf"]
    assert scan.scanned == 4  # the two logs and the two allowed files; the link is not followed
    assert "cdcd" not in repr(scan)


def test_scan_files_lists_what_it_cannot_read(tmp_path: Path) -> None:
    locked = tmp_path / "root-owned.log"
    locked.write_bytes(b"x")
    locked.chmod(0)
    try:
        if os.access(locked, os.R_OK):
            pytest.skip("running as root: every file is readable")
        scan = observe.scan_files(tmp_path, [b"secret"], allowed=(), limit=1024)
    finally:
        locked.chmod(0o600)

    assert scan.unreadable == ["root-owned.log"]


# ---------------------------------------------------------------- files this user cannot read, read as root (R29-9)

# The stand-in `sudo` on PATH: it records its argv and environment, then plays root for the scan's one read (dd by
# its absolute path, never following a link, at most `count=<N>B` bytes) of a file this user owns, giving read
# permission for the read and taking it back. A file listed in `deny`, beside it, is one even root cannot read; one
# listed in `grow` gains a byte just before the read, and one listed in `touch` a new mtime just after it.
STAND_IN_SUDO = r"""#!/bin/bash
here=$(cd "$(dirname "$0")" && pwd)
{ printf 'argv:'; printf ' %s' "$@"; printf '\nenv:\n'; env; printf 'end\n'; } >>"$here/calls.log"
[ "$1" = -n ] && [ "$2" = /usr/bin/dd ] || exit 2
file="" count=""
for word in "${@:3}"; do
  case $word in if=*) file=${word#if=} ;; count=*B) count=${word#count=}; count=${count%B} ;; esac
done
{ [ -n "$file" ] && [ -n "$count" ] && [ ! -L "$file" ]; } || exit 1
if grep -qxF -- "$file" "$here/deny" 2>/dev/null; then echo "dd: $file: Permission denied" >&2; exit 1; fi
mode=$(stat -f %Lp "$file" 2>/dev/null || stat -c %a "$file")
chmod u+rw "$file" || exit 1
if grep -qxF -- "$file" "$here/grow" 2>/dev/null; then printf 'x' >>"$file"; fi
head -c "$count" -- "$file"
rc=$?
if grep -qxF -- "$file" "$here/touch" 2>/dev/null; then touch -m -t 200001010000 "$file"; fi
chmod "$mode" "$file"
exit $rc
"""
KEY = b"sk-local-" + b"ab" * 16


@pytest.fixture
def stand_in_sudo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The stand-in `sudo`, first on PATH; returns its folder (calls.log, deny)."""
    folder = tmp_path / "bin"
    folder.mkdir()
    (folder / "sudo").write_text(STAND_IN_SUDO)
    (folder / "sudo").chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    return folder


def locked(path: Path, data: bytes) -> str:
    """A file this user cannot read (a container's, root's, mode 600; here this user's, mode 000)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(0)
    assert not os.access(path, os.R_OK), "this test needs a user the mode keeps out (not root)"
    return str(path)


def scanned_state(tmp_path: Path) -> Path:
    state = tmp_path / "state"
    locked(state / "myllmbox" / "cache" / "modelinfos" / "holds.json", b'{"key": "' + KEY + b'"}\n')
    locked(state / "myllmbox" / "cache" / "modelinfos" / "clean.json", b'{"arch": "Qwen4ExpMTP"}\n')
    (state / "logs").mkdir()
    (state / "logs" / "server.log").write_bytes(b"started\n")
    return state


def test_a_file_this_user_cannot_read_is_read_as_root_and_the_key_found(tmp_path: Path, stand_in_sudo: Path) -> None:
    """R29-9: the key scan covers every file. One this user cannot read is read through `sudo -n` and matched here;
    the one holding the key is a hit, the one without it passes; both are left as they were."""
    state = scanned_state(tmp_path)

    scan = observe.scan_files(state, [KEY], allowed=(), limit=1024, as_root=True)

    assert scan.hits == ["myllmbox/cache/modelinfos/holds.json"]
    assert scan.as_root == {
        "myllmbox/cache/modelinfos/clean.json": "not found",
        "myllmbox/cache/modelinfos/holds.json": "found",
    }
    assert (scan.unreadable, scan.scanned) == ([], 3)
    for name in ("holds.json", "clean.json"):
        assert stat.S_IMODE((state / "myllmbox" / "cache" / "modelinfos" / name).lstat().st_mode) == 0


def test_a_file_even_root_cannot_read_fails_the_scan(tmp_path: Path, stand_in_sudo: Path) -> None:
    state = scanned_state(tmp_path)
    (stand_in_sudo / "deny").write_text(str(state / "myllmbox" / "cache" / "modelinfos" / "clean.json") + "\n")

    scan = observe.scan_files(state, [KEY], allowed=(), limit=1024, as_root=True)

    assert scan.unreadable == ["myllmbox/cache/modelinfos/clean.json"]
    assert scan.as_root["myllmbox/cache/modelinfos/clean.json"] == "not read (exit 1)"
    assert scan.hits == ["myllmbox/cache/modelinfos/holds.json"]


def test_the_key_is_in_no_argv_environment_or_output_of_the_read_as_root(
    tmp_path: Path, stand_in_sudo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """The reader is handed a path, never the key: its argv is the fixed read, its environment PATH alone, and what it
    sends back is matched in this process. Nothing it or the scan records or prints holds the key."""
    state = scanned_state(tmp_path)

    scan = observe.scan_files(state, [KEY], allowed=(), limit=1024, as_root=True)

    calls = (stand_in_sudo / "calls.log").read_text()
    argvs = [line for line in calls.splitlines() if line.startswith("argv:")]
    modelinfos = state / "myllmbox" / "cache" / "modelinfos"
    assert argvs == [  # dd by its absolute path, at most one byte more than the file (verify/'s hardened reader)
        f"argv: -n /usr/bin/dd if={modelinfos / name} iflag=nofollow,nonblock,noctty bs=1M status=none "
        f"count={(modelinfos / name).lstat().st_size + 1}B"
        for name in ("clean.json", "holds.json")
    ]
    passed = {line.split("=", 1)[0] for line in calls.splitlines() if "=" in line and not line.startswith("argv:")}
    assert passed <= {"PATH", "PWD", "SHLVL", "_", "OLDPWD"}, passed  # bash adds the rest itself
    out, err = capfd.readouterr()
    holding = [name for name, text in (("calls.log", calls), ("stdout", out), ("stderr", err), ("scan", repr(scan)))
               if KEY.decode() in text or "abababab" in text]  # fmt: skip
    assert holding == []


def test_without_as_root_a_file_this_user_cannot_read_still_fails_and_sudo_is_not_run(
    tmp_path: Path, stand_in_sudo: Path
) -> None:
    """Reading as root is only asked for (the tier under SPARK_LLM_SPARK_TESTS=1, the harness under VERIFY_OWNER_OK=1);
    without it, such a file fails the scan, as before."""
    state = scanned_state(tmp_path)

    scan = observe.scan_files(state, [KEY], allowed=(), limit=1024)

    assert scan.unreadable == ["myllmbox/cache/modelinfos/clean.json", "myllmbox/cache/modelinfos/holds.json"]
    assert scan.as_root == {} and not (stand_in_sudo / "calls.log").exists()


# The root reader's hardening, ported from verify/'s (review of Task 30, F5; re-review N1): every folder on the file's
# way a plain folder, the file a regular one under the scan's root within its limit, both the same after the read as
# before, and exactly the file's size read. Anything else is "not read", with its own code, and sudo is not run when
# the check before the read already fails.


def reader_calls(stand_in_sudo: Path) -> list[str]:
    log = stand_in_sudo / "calls.log"
    return [line for line in log.read_text().splitlines() if line.startswith("argv:")] if log.exists() else []


def test_the_root_reader_refuses_a_file_over_the_scans_limit_without_running_sudo(
    tmp_path: Path, stand_in_sudo: Path
) -> None:
    state = tmp_path.resolve() / "state"
    big = Path(locked(state / "big.bin", b"x" * 64))

    assert observe.RootReader(state, limit=63)(big) == (None, observe.NOT_SAME_FILE)
    assert observe.RootReader(state, limit=64)(big) == (b"x" * 64, 0)
    assert len(reader_calls(stand_in_sudo)) == 1


def test_the_root_reader_refuses_a_path_through_a_linked_folder_or_outside_its_root(
    tmp_path: Path, stand_in_sudo: Path
) -> None:
    state = tmp_path.resolve() / "state"
    locked(state / "real" / "f.json", KEY)
    (state / "linked").symlink_to(state / "real")
    elsewhere = Path(locked(tmp_path.resolve() / "elsewhere" / "f.json", KEY))
    reader = observe.RootReader(state, limit=1024)

    assert reader(state / "linked" / "f.json") == (None, observe.NOT_PLAIN)
    assert reader(state / "real" / ".." / "real" / "f.json") == (None, observe.NOT_PLAIN)
    assert reader(elsewhere) == (None, observe.NOT_SAME_FILE)
    assert reader_calls(stand_in_sudo) == []


def test_the_root_reader_refuses_what_is_not_a_regular_file_without_running_sudo(
    tmp_path: Path, stand_in_sudo: Path
) -> None:
    state = tmp_path.resolve() / "state"
    state.mkdir()
    os.mkfifo(state / "fifo")
    (state / "link").symlink_to(state / "fifo")

    reader = observe.RootReader(state, limit=1024)

    assert reader(state / "fifo") == (None, observe.NOT_SAME_FILE)
    assert reader(state / "link") == (None, observe.NOT_SAME_FILE)
    assert reader(state / "gone") == (None, observe.NOT_SAME_FILE)
    assert reader_calls(stand_in_sudo) == []


def test_a_file_that_grows_or_changes_during_the_read_is_not_read(tmp_path: Path, stand_in_sudo: Path) -> None:
    state = tmp_path.resolve() / "state"
    grows = locked(state / "grows.json", KEY)
    touched = locked(state / "touched.json", KEY)
    (stand_in_sudo / "grow").write_text(grows + "\n")
    (stand_in_sudo / "touch").write_text(touched + "\n")

    scan = observe.scan_files(state, [KEY], allowed=(), limit=1024, as_root=True)

    assert scan.hits == []  # nothing a refused read gave is searched
    assert scan.as_root == {
        "grows.json": f"not read (exit {observe.NOT_SAME_FILE})",  # one byte more came, and the size changed
        "touched.json": f"not read (exit {observe.NOT_SAME_FILE})",
    }
    assert scan.unreadable == ["grows.json", "touched.json"]


def test_a_scan_whose_root_is_reached_through_a_link_reads_as_root(tmp_path: Path, stand_in_sudo: Path) -> None:
    # the root's own links are resolved once (as verify/'s scan does), so a state folder that is a link still scans
    state = scanned_state(tmp_path)
    (tmp_path / "state-link").symlink_to(state)

    scan = observe.scan_files(tmp_path / "state-link", [KEY], allowed=(), limit=1024, as_root=True)

    assert scan.hits == ["myllmbox/cache/modelinfos/holds.json"] and scan.unreadable == []


def test_a_read_shorter_or_longer_than_the_file_is_not_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state = tmp_path.resolve() / "state"
    path = Path(locked(state / "f.json", KEY))
    reader = observe.RootReader(state, limit=1024)
    for given in (KEY[:-1], KEY + b"x"):
        monkeypatch.setattr(observe.subprocess, "run", lambda *a, given=given, **k: CompletedRead(given))

        assert reader(path) == (None, observe.WRONG_LENGTH)


class CompletedRead:
    def __init__(self, stdout: bytes) -> None:
        self.stdout, self.returncode = stdout, 0


def test_a_reader_put_in_place_for_the_scans_is_the_one_they_use(
    tmp_path: Path, stand_in_sudo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # verify/'s harness puts its own hardened reader in observe.read_as_root for a scan (harness_root_reader): the
    # scan uses it, handed the path alone; without one, each scan uses a RootReader of its own root and limit
    state = scanned_state(tmp_path)
    asked: list[Path] = []

    def reader(path: Path) -> tuple[bytes | None, int]:
        asked.append(path)
        return None, 9

    assert observe.read_as_root is None
    monkeypatch.setattr(observe, "read_as_root", reader)
    scan = observe.scan_files(state, [KEY], allowed=(), limit=1024, as_root=True)

    assert [path.name for path in asked] == ["clean.json", "holds.json"]
    assert set(scan.as_root.values()) == {"not read (exit 9)"} and reader_calls(stand_in_sudo) == []


# ---------------------------------------------------------------- the command-line watch


def test_the_watch_records_the_process_never_its_command_line(tmp_path: Path) -> None:
    secret = b"sk-local-" + b"ef" * 16
    write_process(tmp_path, 10, sid=10, comm="bash", argv=["bash", "-c", "true"], environ={})
    write_process(tmp_path, 11, sid=11, comm="curl", argv=["curl", "-H", "Bearer " + secret.decode()], environ={})
    watch = observe.CmdlineWatch(lambda: secret, proc=tmp_path, interval=0.01)

    watch.scan_once()
    watch.scan_once()

    assert watch.scans == 2
    assert [(hit.pid, hit.comm) for hit in watch.hits] == [(11, "curl"), (11, "curl")]
    assert "efef" not in repr(watch.hits)


def test_the_watch_waits_for_the_key_and_runs_in_a_thread(tmp_path: Path) -> None:
    secret: list[bytes] = []
    write_process(tmp_path, 10, sid=10, comm="bash", argv=["bash"], environ={})
    watch = observe.CmdlineWatch(lambda: secret[0] if secret else None, proc=tmp_path, interval=0.005)

    watch.scan_once()
    assert watch.scans == 0  # no key yet: nothing to look for
    secret.append(b"sk-local-" + b"01" * 16)
    watch.start()
    try:
        done = threading.Event()
        for _ in range(400):
            if watch.scans >= 3:
                done.set()
                break
            done.wait(0.005)
    finally:
        watch.stop()

    assert watch.scans >= 3 and watch.hits == [] and not watch.running


# ---------------------------------------------------------------- probes


def test_refused_reads_401_403_and_a_refused_connection() -> None:
    assert observe.refused("HTTP 401") and observe.refused("HTTP 403") and observe.refused("refused")
    assert not observe.refused("HTTP 200")
    assert not observe.refused("HTTP 404")
    assert not observe.refused("timeout")


def test_probe_reports_a_refused_connection() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]  # free once closed: nothing listens there

    outcome = observe.probe("127.0.0.1", port, "/v1/chat/completions", bearer=None, timeout=2)

    assert outcome == "refused"


def test_probe_reports_the_status_and_sends_the_bearer(tmp_path: Path) -> None:
    import http.server

    seen: list[str | None] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen.append(self.headers.get("Authorization"))
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(401 if seen[-1] is None else 200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        keyless = observe.probe("127.0.0.1", port, "/v1/chat/completions", bearer=None, timeout=5)
        keyed = observe.probe("127.0.0.1", port, "/v1/chat/completions", bearer="spark-llm-probe-wrong-key", timeout=5)
    finally:
        server.shutdown()
        server.server_close()

    assert (keyless, keyed) == ("HTTP 401", "HTTP 200")
    assert seen == [None, "Bearer spark-llm-probe-wrong-key"]


# ---------------------------------------------------------------- nothing downloaded


def test_tree_state_and_its_changes(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "w.safetensors").write_bytes(b"x" * 10)
    (tmp_path / "config.json").write_text("{}")
    before = observe.tree_state(tmp_path)

    (tmp_path / "config.json").write_text("{} ")  # size changed
    (tmp_path / "new.bin").write_bytes(b"y")
    os.utime(tmp_path / "a" / "w.safetensors", ns=(1, 1))  # mtime changed
    after = observe.tree_state(tmp_path)

    assert sorted(before) == ["a/w.safetensors", "config.json"]
    assert observe.tree_changes(before, after) == [
        "a/w.safetensors: changed (size, mtime or inode)",
        "config.json: changed (size, mtime or inode)",
        "new.bin: added",
    ]
    assert observe.tree_changes(after, before) == [
        "a/w.safetensors: changed (size, mtime or inode)",
        "config.json: changed (size, mtime or inode)",
        "new.bin: removed",
    ]
    assert observe.tree_changes(before, before) == []


ROUTES = (
    "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"
    "docker0\t000011AC\t00000000\t0001\t0\t0\t0\t0000FFFF\t0\t0\t0\n"
    "enP7s7\t00000000\t0101A8C0\t0003\t0\t0\t100\t00000000\t0\t0\t0\n"
    "wlP9s9\t00000000\t0101A8C0\t0003\t0\t0\t600\t00000000\t0\t0\t0\n"
)


def interfaces(net: Path) -> None:
    for name, received in (("lo", 900), ("enP7s7", 1000), ("wlP9s9", 24), ("docker0", 77), ("veth1", 77)):
        (net / name / "statistics").mkdir(parents=True)
        (net / name / "statistics" / "rx_bytes").write_text(f"{received}\n")


def test_rx_bytes_counts_the_default_routes_interface_only(tmp_path: Path) -> None:
    """Container traffic crosses docker0 and a veth as well as the uplink, and a veth can vanish mid-measurement: only
    the interface of the default route (the lowest metric) counts (review of Task 29, F21)."""
    interfaces(tmp_path / "net")
    (tmp_path / "route").write_text(ROUTES)

    assert observe.default_interface(ROUTES) == "enP7s7"
    assert observe.rx_bytes(tmp_path / "net", tmp_path / "route") == 1000


def test_rx_bytes_without_a_default_route_sums_every_interface_but_the_loopback(tmp_path: Path) -> None:
    interfaces(tmp_path / "net")

    assert observe.default_interface(ROUTES.splitlines()[0]) is None
    assert observe.rx_bytes(tmp_path / "net", tmp_path / "no-route") == 1178


# ---------------------------------------------------------------- review of Task 29


def test_exposure_accepts_dockers_v6_wildcard_beside_its_v4_one() -> None:
    """Docker's `-p PORT:8000` publishes on 0.0.0.0:PORT and [::]:PORT; with BIND=0.0.0.0 the second is the same
    exposure on IPv6 (review of Task 29, F20). Alone, or on another port, or with a loopback BIND, it is not."""
    both = [Listener("0.0.0.0", 8000, "docker-proxy"), Listener("::", 8000, "docker-proxy")]

    assert observe.exposure_problems(both, bind="0.0.0.0", port=8000) == []
    assert observe.exposure_problems([Listener("::", 8000)], bind="0.0.0.0", port=8000) == [
        "[::]:8000 is neither 0.0.0.0:8000 (BIND:PORT) nor on the loopback"
    ]
    assert observe.exposure_problems([Listener("0.0.0.0", 8000), Listener("::", 8001)], bind="0.0.0.0", port=8000) == [
        "[::]:8001 is neither 0.0.0.0:8000 (BIND:PORT) nor on the loopback"
    ]
    assert observe.exposure_problems(
        [Listener("127.0.0.1", 8000), Listener("::", 8000)], bind="127.0.0.1", port=8000
    ) == ["[::]:8000 is neither 127.0.0.1:8000 (BIND:PORT) nor on the loopback"]


@pytest.mark.parametrize(
    ("port", "outcome", "bind", "ok"),
    [
        (8000, "HTTP 401", "0.0.0.0", True),
        (8000, "HTTP 403", "0.0.0.0", True),
        (8000, "refused", "0.0.0.0", False),  # nothing answers where the server must
        (8000, "timeout", "0.0.0.0", False),
        (8000, "HTTP 200", "0.0.0.0", False),
        (8001, "refused", "0.0.0.0", True),
        (8001, "HTTP 401", "0.0.0.0", True),
        (8001, "HTTP 200", "0.0.0.0", False),
        (8000, "refused", "127.0.0.1", True),
        (8000, "HTTP 200", "127.0.0.1", False),
    ],
)
def test_a_lan_probe_of_bind_port_must_reach_the_server(port: int, outcome: str, bind: str, ok: bool) -> None:
    """With BIND on a LAN address, BIND:PORT probed through the LAN must answer 401 or 403: a refused connection
    there means no server was probed (review of Task 29, F18). Any other port may refuse."""
    assert observe.lan_answer_ok(port, outcome, bind=bind, bind_port=8000) is ok


def test_lock_holders_reads_proc_locks() -> None:
    text = (
        "1: FLOCK  ADVISORY  WRITE 4242 103:02:5551212 0 EOF\n"
        "2: POSIX  ADVISORY  WRITE 99 103:02:777 0 EOF\n"
        "3: -> FLOCK  ADVISORY  WRITE 4343 103:02:5551212 0 EOF\n"
        "4: FLOCK  ADVISORY  WRITE 4444 103:02:12 0 EOF\n"
    )

    assert observe.lock_holders(text, 5551212) == [4242]
    assert observe.lock_holders(text, 1) == []


def test_benchmark_containers_are_aiders_and_cybenchs() -> None:
    text = (
        "affectionate_x\tspark-llm-aider-benchmark:5dc9490bb35f\n"
        "llm-cybertiel\tghcr.io/ggml-org/llama.cpp@sha256:0\n"
        "agent\tcybench/cybench@sha256:8a26\n"
        "other\tubuntu\n"
    )

    assert observe.benchmark_containers(text) == [
        "affectionate_x (spark-llm-aider-benchmark:5dc9490bb35f)",
        "agent (cybench/cybench@sha256:8a26)",
    ]
    assert observe.BENCHMARK_CONTAINERS_ARGV == ["docker", "ps", "--format", "{{.Names}}\t{{.Image}}"]


def test_leaks_names_the_key_and_each_canary_an_output_holds() -> None:
    secret = observe.Secret(b"sk-local-" + b"ab" * 16)
    canaries = {"HF_TOKEN": "canary-hf-1", "OPENAI_API_KEY": "canary-openai-1", "CC": "canary-cc-1"}

    found = observe.leaks(f"started {secret.text}; env CC=canary-cc-1", secret, canaries)

    assert found == ["the API key", "the CC canary"]
    assert observe.leaks("clean", secret, canaries) == []
    assert observe.leaks("canary-hf-1", None, canaries) == ["the HF_TOKEN canary"]


def test_large_changes_keep_only_files_at_or_over_the_size() -> None:
    """An engine release downloaded again under 256 MiB passes the bytes-received limit: a large file of an engine
    folder changed or added is the sign (review of Task 29, F17)."""
    before = {"bin/engine": (5_000_000, 1, 10), "cfg.json": (10, 1, 11), "gone.so": (2_000_000, 1, 16)}
    after = {
        "bin/engine": (5_000_000, 2, 12),
        "cfg.json": (12, 2, 13),
        "new.tar.gz": (3_000_000, 3, 14),
        "small.txt": (1, 1, 15),
    }

    assert observe.large_changes(before, after, 1 << 20) == [
        "bin/engine: changed (size, mtime or inode)",
        "gone.so: removed",
        "new.tar.gz: added",
    ]
