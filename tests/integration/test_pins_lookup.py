"""pins check's `git ls-remote` with the real git and the real Commands adapter (review of checkpoint 6, F2): it reads
no git configuration, a repository's included. git reads the config of a repository it finds in the folder it runs in or
any folder above it, so a checkout whose .git/config rewrites a URL (insteadOf), names a credential helper or adds a
header would change the lookup, or send credentials. pins check runs git in an empty folder of its own and stops git's
search for a repository there (GIT_CEILING_DIRECTORIES).

Nothing reaches the network: the pin's URL is https on 127.0.0.1 at a port nothing listens on, and the rewrite the
checkout's config holds leads to a repository in a temporary folder, so a lookup that reads that config finds its
commit and one that does not fails to connect.

Nor does it read the caller's ~/.netrc (checkpoint 6 re-review): git's HTTP transport lets libcurl answer a 401 with the
login a .netrc in $HOME names, so the lookup runs with HOME set to its own empty folder. A loopback server that answers
every request with 401 records whether a login came.

Nor does it follow a redirect (review of Task 31, M1): git follows a server's redirect by default
(http.followRedirects=initial), so a moved repository was read wherever the server sent git. A loopback server that
redirects every request records where git went."""

import contextlib
import os
import socket
import ssl
import subprocess
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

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


# ---------------------------------------------------------------- the caller's ~/.netrc (checkpoint 6 re-review)

NETRC_LOGIN = "netrc-canary-login"  # made up here: what a .netrc in the caller's home would send


class AskForLogin(BaseHTTPRequestHandler):
    """A git server that answers every request with 401 (Basic), recording each request's Authorization header (None
    when it has none)."""

    def do_GET(self) -> None:
        seen: list[str | None] = self.server.seen  # type: ignore[attr-defined]
        seen.append(self.headers.get("Authorization"))
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="git"')
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:  # quiet
        pass


@dataclass(frozen=True)
class LoginServer:
    """The server's repository URL, the Authorization header of each request it got, and the caller's environment:
    its home's .netrc names the server, and git trusts the server's certificate (GIT_SSL_CAINFO, which pins check's
    lookup passes on)."""

    url: str
    seen: list[str | None]
    env: Mapping[str, str]


@contextlib.contextmanager
def https_server(tmp_path: Path, handler: type[BaseHTTPRequestHandler]) -> Iterator[tuple[int, list[Any], Path]]:
    """`handler` serving https on 127.0.0.1 (pins check asks only https URLs), with a certificate made here for that
    address: its port, what its requests recorded (`server.seen`), and the certificate."""
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=127.0.0.1",
                    "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key), "-out", str(cert)],
                   capture_output=True, check=True, timeout=60)  # fmt: skip
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    seen: list[Any] = []
    server.seen = seen  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], seen, cert
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@pytest.fixture
def login_server(tmp_path: Path) -> Iterator[LoginServer]:
    home = tmp_path / "home"
    home.mkdir()
    netrc = home / ".netrc"
    netrc.write_text(f"machine 127.0.0.1 login {NETRC_LOGIN} password netrc-canary-password\n")
    netrc.chmod(0o600)
    with https_server(tmp_path, AskForLogin) as (port, seen, cert):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home), "GIT_SSL_CAINFO": str(cert)}
        yield LoginServer(f"https://127.0.0.1:{port}/org/repo.git", seen, env)


def test_git_with_the_callers_home_sends_its_netrc_login(login_server: LoginServer, tmp_path: Path) -> None:
    # the case the re-review reproduced: git with the caller's HOME and no git configuration answers the 401 with the
    # .netrc login
    env = {**login_server.env, **NO_USER_CONFIG}
    done = subprocess.run(["git", "ls-remote", login_server.url, "HEAD"], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=60)  # fmt: skip

    assert done.returncode != 0
    assert any(header is not None and header.startswith("Basic ") for header in login_server.seen), done.stderr


def test_pins_check_sends_no_netrc_login(login_server: LoginServer, tmp_path: Path) -> None:
    folder = tmp_path / "spark-llm-pins-x"
    folder.mkdir()
    pin = pins.Pin("git", "o pins.ref", login_server.url, PINNED, "HEAD")
    commands = SubprocessCommands(Environment.inherit(login_server.env))

    [status] = pins.check([pin], FakeHttp(), commands, login_server.env, folder=folder)

    assert (status.state, status.latest, status.reason) == ("unknown", None, "git ls-remote failed (status 128)")
    assert login_server.seen and all(header is None for header in login_server.seen)
    assert list(folder.iterdir()) == []  # git left nothing there


# ---------------------------------------------------------------- a repository that moved (review of Task 31, M1)


class Moved(BaseHTTPRequestHandler):
    """A git server whose repository moved: /org/old-name.git/... is redirected (301) to /org/new-name.git/..., which
    answers 404. It records each request's path."""

    def do_GET(self) -> None:
        seen: list[str] = self.server.seen  # type: ignore[attr-defined]
        seen.append(self.path)
        if self.path.startswith("/org/old-name.git/"):
            self.send_response(301)
            self.send_header("Location", self.path.replace("/old-name.git/", "/new-name.git/", 1))
        else:
            self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:  # quiet
        pass


def test_git_follows_a_redirect_by_default(tmp_path: Path) -> None:
    # the case M1 is about: git with no configuration asks the new location the server names
    (tmp_path / "home").mkdir()
    with https_server(tmp_path, Moved) as (port, seen, cert):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path / "home"),
               "GIT_SSL_CAINFO": str(cert), **NO_USER_CONFIG}  # fmt: skip
        done = subprocess.run(["git", "ls-remote", f"https://127.0.0.1:{port}/org/old-name.git", "HEAD"],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)  # fmt: skip

    assert done.returncode != 0
    assert any(path.startswith("/org/new-name.git/") for path in seen), done.stderr


def test_pins_check_follows_no_git_redirect_and_names_the_move(tmp_path: Path) -> None:
    folder = tmp_path / "spark-llm-pins-x"
    folder.mkdir()
    (tmp_path / "home").mkdir()
    with https_server(tmp_path, Moved) as (port, seen, cert):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path / "home"),
               "GIT_SSL_CAINFO": str(cert)}  # fmt: skip
        pin = pins.Pin("git", "o pins.ref", f"https://127.0.0.1:{port}/org/old-name.git", PINNED, "HEAD")
        commands = SubprocessCommands(Environment.inherit(env))

        [status] = pins.check([pin], FakeHttp(), commands, env, folder=folder)

    assert (status.state, status.latest) == ("unknown", None)
    assert status.reason == f"127.0.0.1 answered 301: {pins.MOVED}"
    assert seen and all(path.startswith("/org/old-name.git/") for path in seen)  # never where it was sent
    assert list(folder.iterdir()) == []
