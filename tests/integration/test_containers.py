"""Containers for real: the Docker side of the model servers against the machine's Docker daemon, with containers of
the test's own.

The Spark serves a model in a container while the gate runs, so these tests act only on what they create: each
container has a name unique to the run (`spark-llm-it-<random>`), the label spark-llm=1 a model server gets, and runs
busybox at a pinned digest. It is removed afterwards, a failed test included, by the ID its own `docker run` printed,
so a run that failed (a container of that name already there) removes nothing (OwnContainers). ours() is read against
the real daemon, and only the test's own name is looked for in it: nothing else it lists is touched. The only image
pulled is that busybox."""

import os
import re
import secrets
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.adapters import LinuxProcesses, LocalFiles, SubprocessCommands, SystemClock, UrllibHttp
from spark_llm.core.containers import LABEL, Containers
from spark_llm.core.context import Ctx
from spark_llm.environment import Environment
from spark_llm.paths import StatePaths
from spark_llm.ports import Commands
from spark_llm.registry import Registry
from spark_llm.settings import Settings
from tests.fakes import ConsoleLine, FakeConsole

# busybox 1.38.0, the latest release (also `latest`), by the digest of its manifest list (linux/arm64/v8 among its
# platforms), as `docker buildx imagetools inspect busybox:1.38.0` showed it on 2026-12-04.
BUSYBOX = "busybox@sha256:a46257e06c82ad85242d0d38077d0a52d9896389ca60a1a59d3463db586e5fa4"
# What the run's programs get from the test's environment: enough for docker to find its daemon and its config.
PASSED = ("PATH", "HOME", "USER", "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT", "DOCKER_CERT_PATH")


def real_ctx(home: Path, console: FakeConsole, environ: dict[str, str]) -> Ctx:
    env = {name: environ[name] for name in PASSED if name in environ} | {"SPARK_LLM_HOME": str(home)}
    settings = Settings.from_env(env, yes=False, dry_run=False)
    commands, files, clock = SubprocessCommands(Environment.inherit(settings.env)), LocalFiles(), SystemClock()
    processes = LinuxProcesses(commands, files, clock, console, dry_run=False)
    ports = cli.Ports(commands, files, UrllibHttp(), clock, console, processes)
    return Ctx.build(settings, StatePaths(settings.home), ports, Registry.load())


@pytest.fixture
def docker(tmp_path: Path) -> tuple[Containers, Ctx, FakeConsole]:
    console = FakeConsole()
    ctx = real_ctx(tmp_path / "spark-llm", console, dict(os.environ))
    return Containers(ctx), ctx, console


class OwnContainers:
    """The containers a test started, known by the ID its own `docker run -d` printed: recorded only once that run
    succeeded, and removed afterwards by that ID, never by name. A run that fails (a container of that name already
    there: 125, nothing created) records nothing, so whatever was there is never removed (ruling R10-4)."""

    def __init__(self, commands: Commands) -> None:
        self._commands = commands
        self.ids: list[str] = []

    def start(self, name: str, script: str) -> str:
        """A container of the test's own, labeled as a model server is (docker run -d --name <name> --label
        spark-llm=1), running `script` in busybox; its ID."""
        argv = ["docker", "run", "-d", "--name", name, "--label", LABEL, BUSYBOX, "sh", "-c", script]
        result = self._commands.query(argv)
        if result.returncode != 0:
            raise AssertionError(f"docker run failed ({result.returncode}): {result.stderr.strip()}")
        printed = result.stdout.strip()
        if re.fullmatch(r"[0-9a-f]{64}", printed) is None:
            raise AssertionError(f"docker run printed no container ID: {printed!r}")
        self.ids.append(printed)
        return printed

    def remove_all(self) -> None:
        """Remove every container this test started, by its ID (`docker rm -f <id>`; one already gone is fine)."""
        for container_id in self.ids:
            self._commands.query(["docker", "rm", "-f", container_id], timeout=60)


@pytest.fixture
def own(docker: tuple[Containers, Ctx, FakeConsole]) -> Iterator[OwnContainers]:
    """The test's own containers, removed afterwards (a failed test included), and nothing else."""
    started = OwnContainers(docker[1].cmd)
    yield started
    started.remove_all()


def unique_name() -> str:
    """A container name unique to this run."""
    return f"spark-llm-it-{secrets.token_hex(6)}"


def eventually(check: Callable[[], bool], seconds: float = 30.0) -> bool:
    deadline = time.monotonic() + seconds
    while not check():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.2)
    return True


def oracle_logs(name: str, lines: int) -> str:
    """`docker logs --tail N "$c" 2>&1 || true`, as wait_ready runs it (spark-llm.sh 1435)."""
    script = 'docker logs --tail "$1" "$2" 2>&1 || true'
    return subprocess.run(["bash", "-c", script, "_", str(lines), name], capture_output=True, text=True).stdout


def shown_logs(containers: Containers, name: str, lines: int, capfd: pytest.CaptureFixture[str]) -> str:
    """What show_logs leaves on the terminal (both streams on stdout, nothing on stderr)."""
    capfd.readouterr()
    containers.show_logs(name, lines)
    out, err = capfd.readouterr()
    assert err == ""
    return out


def test_container_lifecycle(
    docker: tuple[Containers, Ctx, FakeConsole], own: OwnContainers, capfd: pytest.CaptureFixture[str]
) -> None:
    containers, _, console = docker
    name = unique_name()
    # Each line a second apart: stdout and stderr reach the daemon through pipes of their own, so lines written at
    # the same moment could be logged in either order.
    script = "echo one; sleep 1; echo two >&2; sleep 1; echo three; exec sleep 600"

    containers.need_docker()
    containers.pull(BUSYBOX)
    containers.pull(BUSYBOX, if_absent=True)
    own.start(name, script)

    assert containers.image_present(BUSYBOX)
    assert containers.image_id(BUSYBOX).startswith("sha256:")
    assert console.lines == [ConsoleLine("say", f"Image {BUSYBOX} already pulled")]
    assert eventually(lambda: oracle_logs(name, 60) == "one\ntwo\nthree\n")
    assert shown_logs(containers, name, 2, capfd) == "two\nthree\n" == oracle_logs(name, 2)
    assert shown_logs(containers, name, 60, capfd) == oracle_logs(name, 60)
    assert containers.running(name)
    assert containers.state(name) == "running 0"
    assert name in containers.ours()  # by its label; nothing else ours() lists is touched

    containers.remove(name)

    assert not containers.running(name)
    assert containers.state(name) == ""
    assert name not in containers.ours()


def test_exited_container_is_not_running_and_keeps_its_log(
    docker: tuple[Containers, Ctx, FakeConsole], own: OwnContainers, capfd: pytest.CaptureFixture[str]
) -> None:
    containers, _, _ = docker
    name = unique_name()
    containers.pull(BUSYBOX, if_absent=True)

    own.start(name, "echo loading; sleep 1; echo 'CUDA error: out of memory' >&2; exit 3")

    assert eventually(lambda: containers.state(name) == "exited 0")
    assert not containers.running(name)
    assert shown_logs(containers, name, 60, capfd) == "loading\nCUDA error: out of memory\n" == oracle_logs(name, 60)
    assert name in containers.ours()

    containers.remove(name, silent=True)  # a liveness check's cleanup

    assert containers.state(name) == ""
    assert not containers.image_present(f"spark-llm-it-no-such-image-{secrets.token_hex(6)}:1")
