"""Everything the package does to the machine goes through the ports (design, Dependency injection): only the real
adapters (adapters/) and the composition root (cli.py) touch it directly, and registry.py reads the package's own
declaration files. The parity harness records only what goes through the ports, so a side effect anywhere else would
escape it (Task 7, fix round 1, concern).

The scan reads each module's syntax tree (ast): the modules it imports, the names it calls or reads through them
(`os.environ`, `time.sleep`, `from os import kill`, an alias included), the builtins that do I/O (`open`, `print`,
`input`, and the same reached through `builtins`), dynamic imports and `getattr` on a module it watches, and Path's
methods that read or write the file system: on any path value, on a path another spark_llm module holds
(`from spark_llm.core.proxy import SCRIPT; SCRIPT.read_bytes()`), and through Path's unbound methods
(`Path.read_text(p)`). A call on the Files port is the way to do it and is left alone: a receiver named `files` or
`_files`, or a class whose name ends in `Files` (the port and its implementations). Each exception below names the
module, the rules it may break and why; an exception that no longer matches anything fails too, so the list stays
exact.

Limits, by choice: a value merely named `files` is trusted as the port; Path.replace, Path.copy, Path.move,
Path.owner and Path.group are not caught (their names are also str.replace, dict.copy and re.Match.group; os.replace
is caught); `getattr` is caught only on a module the scan watches, not on a value that holds one.
"""

import ast
import fnmatch
from dataclasses import dataclass
from pathlib import Path

import pytest

import spark_llm

SRC = Path(spark_llm.__file__).parent

# Modules whose use is a side effect, and the port that does it instead.
MODULES = {
    "subprocess": "runs programs: Commands, Processes",
    "socket": "the network: Http",
    "ssl": "the network: Http",
    "urllib": "the network: Http",
    # Only builds and splits URLs, but its package's urllib.request is the network: a rule of its own, so an exception
    # can name urllib.parse without covering urllib.request (review of Task 25, F2)
    "urllib.parse": "the urllib package (urllib.request is the network: Http)",
    "http": "the network: Http",
    "asyncio": "programs and the network: Commands, Http",
    "select": "file descriptors: the adapters",
    "selectors": "file descriptors: the adapters",
    "signal": "signals processes: Processes",
    "multiprocessing": "starts processes: Processes",
    "pty": "terminals: Console",
    "fcntl": "file locks: an adapter",
    "ctypes": "anything at all",
    "shutil": "copies, removes and finds files: Files, Commands.which",
    "tempfile": "makes files: Files",
    "glob": "reads folders: Files.glob",
    "importlib.resources": "reads package data: registry.py",
}
# Names reached through a module (os.kill, from os import environ), and the port for each.
_ENVIRONMENT = "environ environb getenv getenvb putenv unsetenv get_exec_path"
_PROGRAMS = "system popen fork forkpty kill killpg abort startfile"
_FILES = (
    "open fdopen remove unlink rename renames replace mkdir makedirs rmdir removedirs chmod fchmod lchmod chown lchown"
    " symlink link readlink listdir scandir walk fwalk stat lstat access truncate utime mkfifo mknod chdir getcwd umask"
)
_OS_PATH = "exists lexists isfile isdir islink ismount isjunction getsize getmtime getatime getctime realpath samefile"
_CLOCK = "sleep time time_ns monotonic monotonic_ns perf_counter perf_counter_ns"
CALLS = {
    **{f"os.{name}": "the process environment: Settings.env" for name in _ENVIRONMENT.split()},
    **{f"os.{name}": "runs or signals programs: Commands, Processes" for name in _PROGRAMS.split()},
    **{f"os.{name}": "the file system: Files" for name in _FILES.split()},
    **{f"os.path.{name}": "the file system: Files" for name in _OS_PATH.split()},
    "os.path.expanduser": "the process environment: Settings.env",
    "os.path.expandvars": "the process environment: Settings.env",
    "io.open": "the file system: Files",
    "io.FileIO": "the file system: Files",
    "codecs.open": "the file system: Files",
    **{f"time.{name}": "the clock: Clock" for name in _CLOCK.split()},
    "datetime.datetime.now": "the clock: Clock",
    "datetime.datetime.today": "the clock: Clock",
    "datetime.datetime.utcnow": "the clock: Clock",
    "datetime.date.today": "the clock: Clock",
    "sys.stdin": "the terminal: Console",
    "sys.stdout": "the terminal: Console",
    "sys.stderr": "the terminal: Console",
    "sys.exit": "the exit status: cli.main",
    "pathlib.Path.home": "the process environment: Settings.env",
    "pathlib.Path.cwd": "the current folder: an adapter",
    "builtins.open": "the file system: Files",
    "builtins.print": "the terminal: Console",
    "builtins.input": "the terminal: Console",
    "builtins.__import__": "imports a module by name, which the scan cannot read",
    "importlib.import_module": "imports a module by name, which the scan cannot read",
}
OS_PREFIXES = {
    "os.exec": "runs programs: Commands, Processes",
    "os.spawn": "runs programs: Commands, Processes",
    "os.posix_spawn": "runs programs: Commands, Processes",
    "os.wait": "waits for programs: Processes",
}
BUILTINS = {
    "open": "the file system: Files",
    "print": "the terminal: Console",
    "input": "the terminal: Console",
    "__import__": "imports a module by name, which the scan cannot read",
}
# Path's methods that read or write the file system (Files has its own methods for each).
_PATH_IO = (
    "read_text read_bytes write_text write_bytes open touch unlink rmdir mkdir symlink_to hardlink_to iterdir glob"
    " rglob walk exists is_file is_dir is_symlink is_mount is_fifo is_socket is_block_device is_char_device lstat chmod"
    " lchmod readlink rename expanduser samefile"
)
PATH_IO = frozenset(_PATH_IO.split())
# Path's methods that read the file system when called without an argument (Registry.resolve(name) takes one).
PATH_IO_NO_ARGS = frozenset({"resolve", "stat", "owner", "absolute"})
PORT_RECEIVERS = frozenset({"files", "_files"})  # the Files port, wherever it is held


def _is_port(name: str | None) -> bool:
    """A receiver that is the Files port: a value named files or _files, or the port's class or one implementing it."""
    return name is not None and (name in PORT_RECEIVERS or name.endswith("Files"))


@dataclass(frozen=True)
class Allowed:
    """Modules (a pattern under src/spark_llm/) that may break `rules` (None: all of them), and why."""

    modules: str
    rules: frozenset[str] | None
    reason: str


ALLOWED = (
    Allowed("adapters/*.py", None, "the real adapters: the one place the package touches the machine"),
    Allowed("cli.py", None, "the composition root: builds the adapters, takes os.environ once, prints `error:` lines"),
    Allowed("core/data/*.py", None, "standalone scripts the package runs as programs (auth-proxy.py), never imports"),
    Allowed(
        "benchmarks/*/speedtest.py",
        None,
        "the oracle's speedtest.py, byte for byte: a standalone script the package runs as a program, never imports",
    ),
    Allowed(
        "app.py",
        frozenset({"importlib.import_module"}),
        "finds each engine's and benchmark's class by its folder (spark_llm.engines.<folder>.engine, "
        "spark_llm.benchmarks.<folder>.plugin; design: discovery by folder): only modules under src/spark_llm/engines/ "
        "and src/spark_llm/benchmarks/, which this scan reads as files",
    ),
    Allowed(
        "registry.py",
        frozenset({"importlib.resources", "path-io"}),
        "reads the package's own declaration files (package data, through importlib.resources), never the machine",
    ),
    Allowed(
        "benchmarks/cybench/plugin.py",
        frozenset({"path-io"}),
        "reads its own package data, subset.txt (the ten tasks, as registry.py reads the declaration files), never "
        "the machine",
    ),
    Allowed(
        "pins.py",
        frozenset({"urllib.parse"}),
        "urllib.parse (quote, urlencode): pins check builds the URLs it asks; every request goes through the Http port",
    ),
    Allowed(
        "settings.py",
        frozenset({"os.getcwd"}),
        "a relative SPARK_LLM_HOME is taken from the current folder once, as the script's relative BASE is",
    ),
)


@dataclass(frozen=True)
class Violation:
    module: str  # relative to src/spark_llm/
    line: int
    rule: str  # a module, a dotted name, a builtin, or "path-io"
    why: str

    def __str__(self) -> str:
        return f"src/spark_llm/{self.module}:{self.line}: {self.rule} ({self.why})"


def _module_rule(name: str) -> tuple[str, str] | None:
    """The rule of the most specific module of MODULES that `name` is or is inside (urllib.parse, not urllib)."""
    found = [module for module in MODULES if name == module or name.startswith(f"{module}.")]
    if not found:
        return None
    module = max(found, key=len)
    return module, MODULES[module]


def _name_rule(dotted: str) -> tuple[str, str] | None:
    if dotted in CALLS:
        return dotted, CALLS[dotted]
    for prefix, why in OS_PREFIXES.items():
        if dotted.startswith(prefix) and dotted.count(".") == 1:
            return dotted, why
    return None


def _dotted(node: ast.expr, aliases: dict[str, str]) -> str | None:
    """`a.b.c` as the full dotted name its root was imported as; None when the root is not an imported name."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in aliases:
        return None
    return ".".join([aliases[node.id], *reversed(parts)])


def _receiver(node: ast.expr) -> str | None:
    """The last name of a method call's receiver: `files` for `self._ctx.files.read_text(...)`."""
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _watched() -> frozenset[str]:
    """The modules whose names the scan reads: getattr on one of them hides a name from it."""
    return frozenset(name.split(".")[0] for name in (*MODULES, *CALLS, *OS_PREFIXES))


def _path_io(call: ast.Call, function: ast.Attribute, dotted: str | None) -> bool:
    """Whether `call` reads or writes the file system through a Path method: on a value (dotted None), on a value of
    another spark_llm module, or through Path's unbound method (pathlib.Path.read_text(p))."""
    name = function.attr
    if dotted is not None and dotted.startswith("pathlib.Path."):
        return name in PATH_IO or name in PATH_IO_NO_ARGS
    if dotted is not None and not dotted.startswith("spark_llm."):
        return False  # a name of another module: _name_rule decides
    io = name in PATH_IO or (name in PATH_IO_NO_ARGS and not call.args)
    return io and not _is_port(_receiver(function.value))


def scan(source: str, module: str) -> list[Violation]:
    """The side effects outside the ports in one module's source, before any exception is applied."""
    tree = ast.parse(source)
    aliases: dict[str, str] = {}
    found: list[Violation] = []

    def add(node: ast.AST, rule: tuple[str, str] | None) -> None:
        if rule is not None:
            found.append(Violation(module, getattr(node, "lineno", 0), *rule))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:  # import os.path as p: p is os.path
                    aliases[alias.asname] = alias.name
                else:  # import os.path: os is os
                    aliases[alias.name.split(".")[0]] = alias.name.split(".")[0]
                add(node, _module_rule(alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            rules = []  # each name's: a name's own, else its module's or submodule's (`from urllib import parse`)
            for alias in node.names:
                dotted = f"{node.module}.{alias.name}"
                aliases[alias.asname or alias.name] = dotted
                rules.append(_name_rule(dotted) or _module_rule(dotted))
            for rule in dict.fromkeys(rules):  # each once
                add(node, rule)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            dotted = _dotted(node, aliases)  # a name, or a submodule reached through its package (urllib.request)
            if dotted is not None:
                add(node, _name_rule(dotted) or _module_rule(dotted))
        elif isinstance(node, ast.Call):
            function = node.func
            if isinstance(function, ast.Name) and function.id in BUILTINS and function.id not in aliases:
                add(node, (function.id, BUILTINS[function.id]))
            elif isinstance(function, ast.Name) and function.id == "getattr" and node.args:
                target = _dotted(node.args[0], aliases)
                if target is not None and target.split(".")[0] in _watched():
                    add(node, ("getattr", f"reads a name of {target} by string, which the scan cannot see"))
            elif isinstance(function, ast.Attribute) and _path_io(node, function, _dotted(function, aliases)):
                add(node, ("path-io", f"Path.{function.attr}: the file system, through Files"))
    return found


def allowed(violation: Violation) -> Allowed | None:
    for exception in ALLOWED:
        if fnmatch.fnmatchcase(violation.module, exception.modules) and (
            exception.rules is None or violation.rule in exception.rules
        ):
            return exception
    return None


def package_violations() -> list[Violation]:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        found += scan(path.read_text(), path.relative_to(SRC).as_posix())
    return found


def test_no_module_touches_the_machine_outside_the_ports() -> None:
    left = [str(violation) for violation in package_violations() if allowed(violation) is None]

    assert left == [], "side effects outside the ports (use the port named, or name an exception in ALLOWED):\n" + (
        "\n".join(left)
    )


def test_every_named_exception_is_still_needed() -> None:
    used = {allowed(violation) for violation in package_violations()}

    assert [exception.modules for exception in ALLOWED if exception not in used] == []


# The scan itself: each form it must catch, and the forms it must leave alone.
CAUGHT = [
    ("import subprocess", "subprocess"),
    ("import subprocess as sp", "subprocess"),
    ("from subprocess import run", "subprocess"),
    ("import urllib.request", "urllib"),
    ("from urllib import request", "urllib"),
    ("import urllib.parse", "urllib.parse"),  # a rule of its own: only an exception that names it covers it
    ("from urllib import parse", "urllib.parse"),
    ("from urllib.parse import quote", "urllib.parse"),
    ("import urllib.parse\nurllib.request.urlopen('https://x')", "urllib"),  # reached through the package
    ("from http import client", "http"),
    ("import http.client", "http"),
    ("import socket", "socket"),
    ("import signal", "signal"),
    ("import shutil", "shutil"),
    ("from importlib import resources", "importlib.resources"),
    ("from importlib.resources import files", "importlib.resources"),
    ("import os\nos.system('ls')", "os.system"),
    ("import os\nos.execvp('ls', ['ls'])", "os.execvp"),
    ("import os\nos.kill(1, 9)", "os.kill"),
    ("import os\nx = os.environ['HOME']", "os.environ"),
    ("import os\nos.environ.get('HOME')", "os.environ"),
    ("import os as o\no.getenv('HOME')", "os.getenv"),
    ("from os import environ", "os.environ"),
    ("from os import path\npath.exists('/x')", "os.path.exists"),
    ("import os.path\nos.path.isfile('/x')", "os.path.isfile"),
    ("import os\nos.remove('/x')", "os.remove"),
    ("open('/x')", "open"),
    ("print('hello')", "print"),
    ("input('? ')", "input"),
    ("from pathlib import Path\nPath('/x').read_text()", "path-io"),
    ("from pathlib import Path\nPath('/x').write_text('y')", "path-io"),
    ("def f(p):\n    p.mkdir(parents=True)", "path-io"),
    ("def f(p):\n    return p.resolve()", "path-io"),
    ("def f(p):\n    return p.exists()", "path-io"),
    ("from pathlib import Path\nPath.home()", "pathlib.Path.home"),
    ("import time\ntime.sleep(1)", "time.sleep"),
    ("from time import monotonic", "time.monotonic"),
    ("from datetime import datetime\ndatetime.now()", "datetime.datetime.now"),
    ("import sys\nsys.stdout.write('x')", "sys.stdout"),
    # Path I/O on a path another spark_llm module holds, or through Path's unbound methods (review of Task 9, F2)
    ("from spark_llm.core.proxy import SCRIPT\nSCRIPT.read_bytes()", "path-io"),
    ("from spark_llm.core import proxy\nproxy.SCRIPT.read_text()", "path-io"),
    ("import spark_llm.core.proxy\nspark_llm.core.proxy.SCRIPT.read_text()", "path-io"),
    ("from spark_llm.core.pythons import PACKAGE_BIN\nPACKAGE_BIN.exists()", "path-io"),
    ("from spark_llm.core.proxy import SCRIPT as S\nS.write_bytes(b'x')", "path-io"),
    ("from pathlib import Path\nPath.read_text(p)", "path-io"),
    ("import pathlib\npathlib.Path.write_text(p, 'x')", "path-io"),
    # the builtins and the modules reached by name rather than by an import the scan can read
    ("import builtins\nbuiltins.open('/x')", "builtins.open"),
    ("from builtins import open", "builtins.open"),
    ("import importlib\nimportlib.import_module('subprocess')", "importlib.import_module"),
    ("__import__('subprocess')", "__import__"),
    ("import os\ngetattr(os, 'environ')", "getattr"),
]
LEFT_ALONE = [
    "import os\nos.path.join('/a', 'b')",
    "import os\nos.pathsep",
    "import sys\nsys.prefix",
    "from pathlib import Path\nPath('/a') / 'b'",
    "def f(ctx, p):\n    return ctx.files.read_text(p)",
    "def f(self, p):\n    self._files.write_text(p, 'x', mode=0o600)",
    "def f(self, p):\n    return self._ctx.files.exists(p) and self._ctx.files.resolve(p)",
    "def f(registry, name):\n    return registry.resolve(name)",
    "def f(text):\n    return text.replace('a', 'b')",
    "import hashlib\nhashlib.sha256(b'x').hexdigest()",
    "import re\nre.compile('x')",
    "from datetime import datetime\ndatetime(2026, 1, 1)",
    "def f(p):\n    return p.is_absolute() and p.parent.name",
    "from spark_llm.core.proxy import SCRIPT\nSCRIPT.name, SCRIPT.parent / 'x', SCRIPT.with_name('y')",
    "from spark_llm.core import proxy\nproxy.KeyProxySidecar.MARKER",
    "from spark_llm.ports import Files\ndef f(files: Files, p):\n    return Files.read_text(files, p)",
    "from spark_llm.registry import Registry\nRegistry.load().resolve('qwen')",
    "def f(thing):\n    return getattr(thing, 'name', None)",
]


@pytest.mark.parametrize(("source", "rule"), CAUGHT)
def test_scan_catches(source: str, rule: str) -> None:
    assert rule in [violation.rule for violation in scan(source, "core/x.py")]


@pytest.mark.parametrize("source", LEFT_ALONE)
def test_scan_leaves_alone(source: str) -> None:
    assert scan(source, "core/x.py") == []


def test_exceptions_cover_only_what_they_name() -> None:
    [subprocess] = scan("import subprocess", "registry.py")
    [resources] = scan("from importlib.resources import files", "registry.py")
    [getcwd] = scan("import os\nos.getcwd()", "settings.py")
    [environ] = scan("import os\nos.environ", "settings.py")

    assert allowed(subprocess) is None  # registry.py reads package data only
    assert allowed(resources) is not None
    assert allowed(getcwd) is not None
    assert allowed(environ) is None  # settings.py gets the environment from cli.py
    assert allowed(scan("import subprocess", "adapters/commands.py")[0]) is not None
    assert allowed(scan("import subprocess", "core/serving.py")[0]) is None


@pytest.mark.parametrize(
    "source", ["import urllib.parse", "from urllib.parse import quote, urlencode", "from urllib import parse"]
)
def test_the_pins_exception_covers_urllib_parse(source: str) -> None:
    assert [violation.rule for violation in scan(source, "pins.py")] == ["urllib.parse"]
    assert all(allowed(violation) is not None for violation in scan(source, "pins.py"))


@pytest.mark.parametrize(
    "source",
    [
        "import urllib.request",
        "from urllib import request",
        "from urllib.request import urlopen",
        "import urllib",
        "import urllib.parse\nurllib.request.urlopen('https://x').read()",
        "import urllib.parse, urllib.request",
    ],
)
def test_the_pins_exception_does_not_cover_urllib_request(source: str) -> None:
    # review of Task 25, F2: pins.py may build URLs (urllib.parse), never make a request outside the Http port
    left = [violation for violation in scan(source, "pins.py") if allowed(violation) is None]

    assert [violation.rule for violation in left][:1] == ["urllib"]
