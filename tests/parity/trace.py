"""What a run left behind, normalized so the two sides compare: the trace records, the tree's changes, the output.

Record kinds (canonical form, every value normalized):

  exec    {"kind", "argv", "cwd", "env" (names), "env_values" (allow-listed: stubs/helpers.py), "stdin", "stdout",
           "stderr"} and "stdin_data" when something came in on a pipe. stdout/stderr are where the program's output
           went:
           "terminal" (the run's own stdout or stderr), "terminal-stdout" (stderr into the run's stdout, 2>&1),
           "hidden" (a pipe the tool reads, or /dev/null), or "file:<path>" / "file+:<path>" (a log, appended).
           stdin is "terminal" (the run's own), "none" (/dev/null), "data" (a pipe or here-document: see
           stdin_data) or "file:<path>".
  launch  {"kind", "argv", "cwd", "env", "env_values", "pid_file", "log"}: a native server started.
  http    {"kind", "method", "url", "auth", "content_type", "body", "timeout", "proxy"}: a request to the model server.
  sleep   {"kind", "seconds"}.

Placeholders: {BASE} {HOME} {WORK} {REPO} {SIDE} (the side's folders), {STUBS} (the harness's stub core folder,
tests/parity/stubs, which the stub nodes a world effect writes name), {KEY} (its API key), {HOSTIP} (the host's address
in the world), {TS} (the world's clock in any of the oracle's formats), {PID:token} and {START:token} (the harness's
dummy processes). The package's own copies of auth-proxy.py (spark_llm/core/data/auth-proxy.py) and speedtest.py
(spark_llm/benchmarks/speed/speedtest.py) show as the oracle's, {REPO}/auth-proxy.py and {REPO}/speedtest.py: the two
paths where the two tools name the same file differently.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from spark_llm.benchmarks.speed.plugin import SCRIPT as PACKAGE_SPEEDTEST
from spark_llm.core.proxy import SCRIPT as PACKAGE_PROXY
from tests.parity import materialize
from tests.parity import scenario as scenarios
from tests.parity.stubs import helpers

# A timestamp a heredoc of the oracle takes from the real clock (Python's time.strftime("%Y-%m-%dT%H:%M:%S%z")),
# where the package takes the world's: masked like the world's own instant.
_ISO_TIME = re.compile(r"\b20[0-9]{2}-[01][0-9]-[0-3][0-9]T[0-2][0-9]:[0-5][0-9]:[0-6][0-9][+-][0-9]{4}\b")


# A line `du -sh` prints for a path of the state folder (status: `<size>\t{BASE}/...`; cleanup's usage, indented by its
# sed: `  <size>\t{BASE}...`), its placeholders already in place. Its size is the blocks the materialized tree holds,
# which the file system decides: the same tree, written in the same order, sometimes has a folder of 5 blocks with one
# block more, a block of its extent tree (its blocks fell in more pieces than the inode's own 4 extents hold), on
# either side (checkpoint 4, ruling CP4-3). Its number is masked as {DU} on both sides; its unit (`K`, `M`, or none)
# and the path stay, so a du run with other options shows (`du -s` prints no unit; checkpoint 4 re-review, N-1), and
# every file a run changes is compared with its size by the tree comparison (README, "How a case runs").
_DU_LINE = re.compile(r"^( *)[0-9]+(?:\.[0-9])?([KMGTPEZY]?\t\{BASE\}(?:/|$))", re.MULTILINE)


def du_sizes_masked(stdout: str) -> str:
    """`stdout` (normalized) with the number of each du line naming a path of the state folder as {DU}, its unit
    kept: `80K\t{BASE}/x` is `{DU}K\t{BASE}/x`, `80\t{BASE}/x` is `{DU}\t{BASE}/x`."""
    return _DU_LINE.sub(r"\1{DU}\2", stdout)


class HarnessError(Exception):
    """The harness or a scenario is wrong (an unlisted command, a query the world cannot answer, a dummy that did
    not start): a failure even for a case that is expected to fail."""


@dataclass(frozen=True)
class Tokens:
    """One side's values and the placeholders that replace them."""

    plain: tuple[tuple[str, str], ...]  # (value, placeholder), longest value first
    pids: Mapping[str, str] = field(default_factory=dict)  # PID -> token
    starts: Mapping[str, str] = field(default_factory=dict)  # start time -> token
    # The paths that differ between the sides by construction (their folders, the harness's stub core, the package's
    # copies of auth-proxy.py and speedtest.py), as bytes, longest first: what a file's size is measured after (sized).
    folders: tuple[tuple[bytes, bytes], ...] = ()

    @classmethod
    def of(
        cls,
        side: materialize.Side,
        *,
        key: str | None = None,
        pids: Mapping[str, str] | None = None,
        starts: Mapping[str, str] | None = None,
    ) -> Tokens:
        values = {value: name for name, value in side.placeholders().items()}
        values[str(side.root / "machine")] = ""  # the machine overlay (bash_runner.sh): its paths are the machine's
        # The stub core a stub node sources: under the package side's {REPO} (the repository root) but not the oracle
        # side's (tests/oracle), so it gets a placeholder of its own on both sides; longest first, it wins over {REPO}.
        values[str(materialize.STUB_CORE.parent)] = "{STUBS}"
        values[str(PACKAGE_PROXY)] = "{REPO}/auth-proxy.py"  # the package's copies, named as the oracle names its own
        values[str(PACKAGE_SPEEDTEST)] = "{REPO}/speedtest.py"
        folders = tuple(
            (value.encode(), name.encode()) for value, name in sorted(values.items(), key=lambda item: -len(item[0]))
        )
        if key:
            values[key] = "{KEY}"
        values[scenarios.HOSTIP] = "{HOSTIP}"
        values[scenarios.NOW] = "{TS}"
        values[scenarios.NOW_STAMP] = "{TS}"
        plain = tuple(sorted(values.items(), key=lambda item: -len(item[0])))
        return cls(plain, dict(pids or {}), dict(starts or {}), folders)

    def sized(self, data: bytes, *, pid_file: bool = False) -> int:
        """The size of a file's bytes with only the paths that differ by construction replaced (its folders), on the
        bytes themselves: what a key, a time or bytes that are not UTF-8 add to it still counts. In a PID file the
        harness's dummy PID and start time are replaced too: each side's dummy has its own."""
        for value, name in self.folders:
            data = data.replace(value, name)
        if pid_file:
            data = self.pid_file(data.decode("utf-8", "surrogateescape")).encode("utf-8", "surrogateescape")
        return len(data)

    def normalize(self, text: str) -> str:
        """`text` with this side's values as placeholders. A dummy's PID only where the tools print a PID (`pid N`,
        `session N`, `-s N`): it may equal any other number of the run (a port, a size), which stays as it is."""
        for value, name in self.plain:
            text = text.replace(value, name)
        text = _ISO_TIME.sub("{TS}", text)
        for pid, token in self.pids.items():
            pattern = re.compile(rf"(?<![\w-])(pid|session|-s) {re.escape(pid)}(?![0-9])")
            text = pattern.sub(lambda match, token=token: f"{match.group(1)} {{PID:{token}}}", text)
        return text

    def argv(self, argv: list[str]) -> list[str]:
        """An argv, normalized: a dummy's PID as an element of its own after `-s` (pgrep -s, pkill -s), as the stubs'
        lookups see it."""
        found = []
        for index, arg in enumerate(argv):
            if index > 0 and argv[index - 1] == "-s" and arg in self.pids:
                found.append(f"{{PID:{self.pids[arg]}}}")
            else:
                found.append(self.normalize(arg))
        return found

    def pid_file(self, text: str) -> str:
        """A PID file's text, "PID START" (native_launch's wrapper writes it): the dummy's PID and start time as
        tokens."""
        fields = text.split(" ", 1)
        if len(fields) == 2 and fields[0] in self.pids:
            start = fields[1].rstrip("\n")
            token = self.pids[fields[0]]
            shown = f"{{START:{self.starts[start]}}}" if start in self.starts else start
            return f"{{PID:{token}}} {shown}" + fields[1][len(start) :]
        return self.normalize(text)


def _disposition(raw: str, fd: int, tokens: Tokens) -> str:
    if raw in ("pipe", "null", "closed"):
        return "hidden"
    if raw == ("stdout" if fd == 1 else "stderr"):
        return "terminal"
    if raw == "stdout" and fd == 2:
        return "terminal-stdout"
    if raw.startswith(("file:", "file+:")):
        kind, _, path = raw.partition(":")
        return f"{kind}:{tokens.normalize(path)}"
    return raw


def _stdin(raw: str, tokens: Tokens) -> str:
    if raw in ("pipe", "heredoc"):
        return "data"
    if raw.startswith("file:"):
        return "file:" + tokens.normalize(raw[5:])
    return raw


def _seconds(text: str) -> str:
    try:
        return f"{float(text):g}"
    except ValueError:
        return text


def canonical(fields: Mapping[str, list[str]], tokens: Tokens) -> dict[str, object]:
    """A raw record (helpers.read_record) in its canonical, normalized form."""
    kind = fields["kind"][0]
    if kind == "http":
        return {
            "kind": "http",
            **{name: tokens.normalize(fields[name][0]) for name in ("method", "url", "auth", "content_type", "body")},
            "timeout": fields["timeout"][0],
            "proxy": fields["proxy"][0],
        }
    if kind == "sleep" or (kind == "exec" and fields["argv"][0] == "sleep"):
        seconds = fields["seconds"][0] if kind == "sleep" else " ".join(fields["argv"][1:])
        return {"kind": "sleep", "seconds": _seconds(seconds)}
    pairs = fields.get("envv", [])
    values = {pairs[i]: tokens.normalize(pairs[i + 1]) for i in range(0, len(pairs), 2)}
    record: dict[str, object] = {
        "kind": kind,
        "argv": tokens.argv(fields["argv"]),
        "cwd": tokens.normalize(fields["cwd"][0]),
        "env": sorted(fields.get("env", [])),
        "env_values": dict(sorted(values.items())),
    }
    if kind == "launch":
        record["pid_file"] = tokens.normalize(fields["pid_file"][0])
        record["log"] = tokens.normalize(fields["log"][0])
        return record
    record["stdin"] = _stdin(fields["stdin"][0], tokens)
    if "stdin_data" in fields:
        record["stdin_data"] = tokens.normalize(fields["stdin_data"][0])
    record["stdout"] = _disposition(fields["stdout"][0], 1, tokens)
    record["stderr"] = _disposition(fields["stderr"][0], 2, tokens)
    return record


def describe(record: Mapping[str, object]) -> str:
    """One line for a report."""
    kind = record["kind"]
    if kind == "http":
        return f"http {record['method']} {record['url']} (auth {record['auth']})"
    if kind == "sleep":
        return f"sleep {record['seconds']}"
    argv = record["argv"]
    assert isinstance(argv, list)
    return f"{kind} {' '.join(str(arg) for arg in argv)}"


@dataclass
class Result:
    """One side's run, normalized: its trace, its tree's changes, its output and exit status."""

    side: str
    records: list[dict[str, object]]
    stdout: str
    stderr: str
    status: int
    tree: dict[str, dict[str, object]] = field(default_factory=dict)  # path -> {"change", ...item}
    errors: list[str] = field(default_factory=list)  # harness errors (bash side) / unanswered calls (package side)
    key: str | None = None
    dummies: list[tuple[int, str]] = field(default_factory=list)
    # What each path the run changed was before it (as `tree` shows a path, less "change"): never compared; a `pins`
    # tolerance (compare.py) drops a change that, mapped back to the oracle's form, is no change.
    before: dict[str, dict[str, object]] = field(default_factory=dict)

    def check(self) -> Result:
        """Raise HarnessError when the run hit a harness problem: on the oracle's side every one is (the scenario or
        the harness is wrong); on the package's side only a broken harness is (an unanswered call is a difference)."""
        problems = self.errors if self.side == "bash" else [e for e in self.errors if e.startswith("harness:")]
        if problems:
            raise HarnessError(f"{self.side} side: " + "; ".join(problems) + "\n" + self.describe())
        return self

    def describe(self) -> str:
        lines = [f"[{self.side}] exit status {self.status}"]
        lines += [f"  {describe(record)}" for record in self.records]
        lines += [f"  stdout| {line}" for line in self.stdout.splitlines()]
        lines += [f"  stderr| {line}" for line in self.stderr.splitlines()]
        lines += [f"  tree  | {path}: {item}" for path, item in self.tree.items()]
        lines += [f"  error | {error}" for error in self.errors]
        return "\n".join(lines)


def read_key(side: materialize.Side) -> str | None:
    path = side.base / ".api_key"
    try:
        text = path.read_text()
    except OSError:
        return None
    return text.split()[0] if text.split() else None


def started_key(before: Mapping[str, materialize.Item]) -> str | None:
    """The key the run started with: the first word of the key file in the snapshot taken before it (None without
    one). A run that removed the file (`cleanup all` removes the whole state folder) still shows it, in the content of
    the file it removed; read_key no longer finds it there."""
    item = before.get("{BASE}/.api_key")
    words = item.content.decode("utf-8", "replace").split() if item is not None and item.content is not None else []
    return words[0] if words else None


def tokens_for(side: materialize.Side, before: Mapping[str, materialize.Item] | None = None) -> Tokens:
    """The side's tokens: its folders, its dummies, and its key, the one in the state folder now or, when the run
    removed it, the one it started with (`before`, the snapshot taken before the run)."""
    pids = {str(pid): token for pid, _, token in helpers.dummies(side.root)}
    starts = {start: token for _, start, token in helpers.dummies(side.root)}
    key = read_key(side) or (started_key(before) if before is not None else None)
    return Tokens.of(side, key=key, pids=pids, starts=starts)


def collect(side_name: str, side: materialize.Side, before: Mapping[str, materialize.Item], status: int) -> Result:
    """Read what a run left in `side`'s case folder (after it ended, before the dummies are killed)."""
    tokens = tokens_for(side, before)
    records = [canonical(helpers.read_record(path), tokens) for path in helpers.record_names(side.trace)]
    changes = materialize.diff(before, materialize.snapshot(side))
    tree: dict[str, dict[str, object]] = {}
    for path, item in changes.added.items():
        tree[tokens.normalize(path)] = {"change": "added", **_shown(path, item, tokens)}
    for path, item in changes.removed.items():
        tree[tokens.normalize(path)] = {"change": "removed", **_shown(path, item, tokens)}
    before_run: dict[str, dict[str, object]] = {}
    for path, (old, item) in changes.changed.items():
        tree[tokens.normalize(path)] = {"change": "changed", **_shown(path, item, tokens)}
        before_run[tokens.normalize(path)] = _shown(path, old, tokens)
    errors = side.errors.read_text().splitlines() if side.errors.exists() else []
    return Result(
        side=side_name,
        records=records,
        stdout=du_sizes_masked(tokens.normalize(side.out.read_text(errors="replace"))),
        stderr=tokens.normalize(side.err.read_text(errors="replace")),
        status=status,
        tree=dict(sorted(tree.items())),
        errors=[tokens.normalize(error) for error in errors],
        key=read_key(side) or started_key(before),
        before=before_run,
    )


def _shown(path: str, item: materialize.Item, tokens: Tokens) -> dict[str, object]:
    shown = item.shown()
    for name in ("content", "target"):
        value = shown.get(name)
        if isinstance(value, str):
            shown[name] = (
                tokens.pid_file(value) if name == "content" and path.endswith(".pid") else tokens.normalize(value)
            )
    if item.content is not None:
        # The content is normalized many to one ({KEY}, {TS}, U+FFFD for any run of bytes that are not UTF-8), so the
        # size still counts; but not the raw size, which differs by construction for a file naming the case folder
        # (`package` is longer than the oracle's `bash`): the size after only the folders are replaced. A file too
        # large to read (materialize.SMALL) has no content and keeps its raw size.
        shown["size"] = tokens.sized(item.content, pid_file=path.endswith(".pid"))
    return shown
