"""Containers for real: the Docker side of the model servers against the machine's Docker daemon, with containers of
the test's own.

The Spark serves a model in a container while the gate runs, so these tests act only on what they create: each
container has a name unique to the run (`spark-llm-it-<random>`), the label spark-llm=1 a model server gets, and runs
busybox at a pinned digest; it is removed by that name afterwards, a failed test included. ours() is read against the
real daemon, and only the test's own name is looked for in it: nothing else it lists is touched. The only image
pulled is that busybox."""

import os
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
from spark_llm.ports import Quiet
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


@pytest.fixture
def own_names() -> Iterator[Callable[[], str]]:
    """New container names unique to this run; each one made is removed afterwards by its name, and nothing else."""
    made: list[str] = []

    def name() -> str:
        made.append(f"spark-llm-it-{secrets.token_hex(6)}")
        return made[-1]

    yield name
    for own in made:
        subprocess.run(["docker", "rm", "-f", own], capture_output=True, timeout=60, check=False)


def start(ctx: Ctx, name: str, script: str) -> None:
    """A container of the test's own, labeled as a model server is (docker run -d --name <name> --label spark-llm=1)."""
    argv = ["docker", "run", "-d", "--name", name, "--label", LABEL, BUSYBOX, "sh", "-c", script]
    ctx.cmd.run(argv, quiet=Quiet.STDOUT)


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


def test_container_lifecycle(docker: tuple[Containers, Ctx, FakeConsole], own_names: Callable[[], str]) -> None:
    containers, ctx, console = docker
    name = own_names()
    # Each line a second apart: stdout and stderr reach the daemon through pipes of their own, so lines written at
    # the same moment could be logged in either order.
    script = "echo one; sleep 1; echo two >&2; sleep 1; echo three; exec sleep 600"

    containers.need_docker()
    containers.pull(BUSYBOX)
    containers.pull(BUSYBOX, if_absent=True)
    start(ctx, name, script)

    assert containers.image_present(BUSYBOX)
    assert containers.image_id(BUSYBOX).startswith("sha256:")
    assert console.lines == [ConsoleLine("say", f"Image {BUSYBOX} already pulled")]
    assert eventually(lambda: containers.logs_tail(name, 60) == "one\ntwo\nthree\n")
    assert containers.logs_tail(name, 2) == "two\nthree\n" == oracle_logs(name, 2)
    assert containers.logs_tail(name, 60) == oracle_logs(name, 60)
    assert containers.running(name)
    assert containers.state(name) == "running 0"
    assert name in containers.ours()  # by its label; nothing else ours() lists is touched

    containers.remove(name)

    assert not containers.running(name)
    assert containers.state(name) == ""
    assert name not in containers.ours()


def test_exited_container_is_not_running_and_keeps_its_log(
    docker: tuple[Containers, Ctx, FakeConsole], own_names: Callable[[], str]
) -> None:
    containers, ctx, _ = docker
    name = own_names()
    containers.pull(BUSYBOX, if_absent=True)

    start(ctx, name, "echo loading; sleep 1; echo 'CUDA error: out of memory' >&2; exit 3")

    assert eventually(lambda: containers.state(name) == "exited 0")
    assert not containers.running(name)
    assert containers.logs_tail(name, 60) == "loading\nCUDA error: out of memory\n" == oracle_logs(name, 60)
    assert name in containers.ours()

    containers.remove(name, silent=True)  # a liveness check's cleanup

    assert containers.state(name) == ""
    assert not containers.image_present(f"spark-llm-it-no-such-image-{secrets.token_hex(6)}:1")
