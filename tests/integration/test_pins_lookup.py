"""pins check's `git ls-remote` with the real git and the real Commands adapter (review of checkpoint 6, F2): it reads
no git configuration, a repository's included. git reads the config of a repository it finds in the folder it runs in or
any folder above it, so a checkout whose .git/config rewrites a URL (insteadOf), names a credential helper or adds a
header would change the lookup, or send credentials. pins check runs git in an empty folder of its own and stops git's
search for a repository there (GIT_CEILING_DIRECTORIES).

Nothing reaches the network: the pin's URL is https on 127.0.0.1 at a port nothing listens on, and the rewrite the
checkout's config holds leads to a repository in a temporary folder, so a lookup that reads that config finds its
commit and one that does not fails to connect."""

import os
import socket
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest

from spark_llm import pins
from spark_llm.adapters import SubprocessCommands
from spark_llm.environment import Environment
from tests.fakes import FakeHttp

PINNED = "0" * 40  # the pin's commit: never the upstream repository's


def closed_port() -> int:
    """A port on 127.0.0.1 nothing listens on (the system's pick, closed again)."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port: int = listener.getsockname()[1]
    return port


@dataclass(frozen=True)
class Checkout:
    """A checkout whose .git/config rewrites `url` to the local repository whose HEAD is `head`, and the environment
    the run has (no git configuration of the user's)."""

    folder: Path
    url: str
    head: str
    env: Mapping[str, str]


# The git variables pins check's lookup had before the fix (no global or system config, no prompt), as the review's
# reproduction ran git: they leave a repository's own config to be read
NO_USER_CONFIG = {"GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}


def git(env: Mapping[str, str], *args: str, cwd: Path) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, env={**env, **NO_USER_CONFIG}, capture_output=True, text=True,
                          check=True, timeout=60)  # fmt: skip
    return done.stdout


@pytest.fixture
def checkout(tmp_path: Path) -> Checkout:
    (tmp_path / "home").mkdir()
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path / "home")}
    upstream = tmp_path / "upstream"
    git(env, "init", "-q", str(upstream), cwd=tmp_path)
    git(env, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "--allow-empty", "-m", "one",
        cwd=upstream)  # fmt: skip
    head = git(env, "rev-parse", "HEAD", cwd=upstream).strip()
    url = f"https://127.0.0.1:{closed_port()}/org/repo.git"
    folder = tmp_path / "checkout"
    git(env, "init", "-q", str(folder), cwd=tmp_path)
    git(env, "config", f"url.file://{upstream}.insteadOf", url, cwd=folder)  # the review's reproduction
    return Checkout(folder, url, head, env)


def test_the_checkouts_config_rewrites_the_url_for_a_git_run_inside_it(checkout: Checkout) -> None:
    # the case F2 is about: git with no user or system config, run in (or below) the checkout, reads the checkout's
    (checkout.folder / "deep").mkdir()

    for where in (checkout.folder, checkout.folder / "deep"):
        assert git(checkout.env, "ls-remote", checkout.url, "HEAD", cwd=where) == f"{checkout.head}\tHEAD\n"


@pytest.mark.parametrize("inside", [False, True], ids=["folder-elsewhere", "folder-inside-the-checkout"])
def test_pins_check_reads_no_repositorys_config(
    checkout: Checkout, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inside: bool
) -> None:
    # run from the checkout, with git's folder elsewhere or (a TMPDIR inside a repository) below the checkout itself:
    # the rewrite is not read, so git asks the URL as written, where nothing listens
    folder = (checkout.folder if inside else tmp_path) / "spark-llm-pins-x"
    folder.mkdir()
    monkeypatch.chdir(checkout.folder)
    pin = pins.Pin("git", "o pins.ref", checkout.url, PINNED, "HEAD")
    commands = SubprocessCommands(Environment.inherit(checkout.env))

    [status] = pins.check([pin], FakeHttp(), commands, checkout.env, folder=folder)

    assert (status.state, status.latest) == ("unknown", None)
    assert status.reason == "git ls-remote failed (status 128)"
    assert list(folder.iterdir()) == []  # git left nothing there
