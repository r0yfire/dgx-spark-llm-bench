"""The Lifecycle's status (spark-llm.sh 1629-1645)."""

from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.errors import CommandFailed
from tests.fakes import ConsoleLine
from tests.unit.machine import HOME, machine, registry
from tests.unit.oracle_shell import run_oracle
from tests.unit.test_lifecycle.helpers import (
    Spy,
    spies,
)

# ---------------------------------------------------------------- status


class Owning(Spy):
    """A spy whose engine has status lines and folders, as velogb10 and polystrata have."""

    def status_lines(self) -> list[str]:
        return [f"{self.name}: not running"] if self.name in ("polystrata", "velogb10") else []

    def owned_dirs(self) -> list[Path]:
        return [HOME / self.name] if self.name in ("polystrata", "velogb10") else []


def test_status_lists_containers_engine_lines_active_memory_and_disk() -> None:
    # status (spark-llm.sh 1629-1645): docker ps prints each container itself; the engines' lines in registry order;
    # one du over models/* and every engine's folders that exist; the key file.
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "llm-qwen\n")
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])
    m.commands.answer(["docker", "ps", "-a", "--filter", "name=^/?llm-qwen$", "--format",
                       "  {{.Names}}  {{.Status}}  {{.Image}}"], "  llm-qwen  Exited (0)  img\n")  # fmt: skip
    m.commands.answer(["free", "-g"], "  total used\nMem: 119 12\nSwap: 0 0\n")
    m.files.add_file(HOME / ".active", "cybertiel llamacpp 0.0.0.0\n\n")
    m.files.add_dir(HOME / "models" / "a")
    m.files.add_dir(HOME / "velogb10")
    du = ["du", "-sh", str(HOME / "models" / "a"), str(HOME / "velogb10")]
    m.commands.answer(du, f"4.0K\t{HOME}/models/a\n8.0K\t{HOME}/velogb10\n")

    Lifecycle(m.ctx, [Owning(m, name, []) for name in registry().engines]).status()

    assert m.console.lines == [
        ConsoleLine("say", "Containers"),
        ConsoleLine("out", "  llm-qwen  Exited (0)  img\n"),
        ConsoleLine("say", "polystrata: not running"),
        ConsoleLine("say", "velogb10: not running"),
        ConsoleLine("say", "Active: cybertiel llamacpp 0.0.0.0"),
        ConsoleLine("say", "Memory"),
        ConsoleLine("info", "  total used"),
        ConsoleLine("info", "Mem: 119 12"),
        ConsoleLine("say", "Disk"),
        ConsoleLine("out", f"4.0K\t{HOME}/models/a\n8.0K\t{HOME}/velogb10\n"),
        ConsoleLine("info", f"API key file: {HOME}/.api_key"),
    ]
    assert [(c.argv[:2], c.show_stdout, c.show_stderr) for c in m.commands.queries][2:] == [
        (["docker", "ps"], True, True), (["free", "-g"], False, True), (["du", "-sh"], True, False),
    ]  # fmt: skip


def test_status_without_docker_models_or_an_active_model() -> None:
    m = machine()
    m.commands.answer(["free", "-g"], "")

    Lifecycle(m.ctx, spies(m, [])).status()

    assert m.console.lines == [
        ConsoleLine("say", "Containers"),
        ConsoleLine("info", "  (docker is not installed)"),
        ConsoleLine("say", "Active: none"),
        ConsoleLine("say", "Memory"),
        ConsoleLine("say", "Disk"),
        ConsoleLine("info", "  no models installed"),
        ConsoleLine("info", f"API key file: {HOME}/.api_key"),
    ]


def test_status_with_docker_and_no_container_says_none() -> None:
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"])
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])
    m.commands.answer(["free", "-g"], "")

    Lifecycle(m.ctx, spies(m, [])).status()

    assert m.console.lines[1] == ConsoleLine("info", "  none")


# ---------------------------------------------------------------- status ends where the oracle's set -e ends it (F6)


def test_status_ends_with_frees_status_as_the_oracles_does() -> None:
    # `free -g | sed -n 1,2p` under set -euo pipefail (spark-llm.sh 1639): sed prints what free printed, then the
    # pipeline's status, free's, ends the run there (no Disk, no key file line)
    prelude = "\n".join(
        [
            "say(){ printf '%s\\n' \"$*\"; }",
            'command(){ if [ "$*" = "-v docker" ]; then return 1; fi; builtin command "$@"; }',
            "free(){ printf '  total used\\nMem: 119 12\\nSwap: 0 0\\n'; return 3; }",
        ]
    )
    oracle = run_oracle(f"{prelude}\nstatus")
    m = machine()
    m.commands.answer(["free", "-g"], "  total used\nMem: 119 12\nSwap: 0 0\n", returncode=3)

    with pytest.raises(CommandFailed) as raised:
        Lifecycle(m.ctx, app.engines(m.ctx)).status()

    assert (raised.value.returncode, raised.value.shown, raised.value.stderr) == (oracle.returncode, True, "") == (
        3, True, "")  # fmt: skip
    assert oracle.stdout.split("\n")[-4:] == ["Memory", "  total used", "Mem: 119 12", ""]
    assert [line.text for line in m.console.lines][-3:] == ["Memory", "  total used", "Mem: 119 12"]
    assert "Disk" not in m.console.texts("say")


def test_status_ends_with_a_failed_listings_status() -> None:
    # `docker ps -a --filter "name=^/?$c\$" ...` inside the loop over our containers, under set -e: a failure ends
    # the run there with docker's status, its message already on the terminal
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "llm-qwen\nllm-cybertiel\n")
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])
    listing = ["--format", "  {{.Names}}  {{.Status}}  {{.Image}}"]
    m.commands.answer(["docker", "ps", "-a", "--filter", "name=^/?llm-cybertiel$", *listing], returncode=125)

    with pytest.raises(CommandFailed) as raised:
        Lifecycle(m.ctx, app.engines(m.ctx)).status()

    assert (raised.value.returncode, raised.value.shown) == (125, True)
    assert m.console.texts("say") == ["Containers"]
