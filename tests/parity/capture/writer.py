"""The scenario writer: what record_spark.sh (and stub_fidelity.sh) wrote into OUT, as a recorded scenario folder that
scenario.py loads (tests/parity/scenarios/<name>/):

  scenario.json   the facts: when, the environment (allow-listed by the plan; a credential only by name, env_set), the
                  tools found and those missing, the plan's paths that do not exist, each glob's number of matches,
                  whether there is a key file
  tree.jsonl      one scenario.Entry per line, sorted by path (a link also says what it leads to: file, dir or none)
  answers.jsonl   one recorded query per line: argv, mode, stdout, stderr, status
  fidelity.jsonl  one line per query stub_fidelity.sh asked again: argv, same (true or false), the fields that differ

    uv run python -m tests.parity.capture.writer OUT tests/parity/scenarios/spark [--repo DIR]

Nothing in it names the machine: the state folder is {BASE}, the home {HOME}, the Bash tool's checkout (--repo,
default ~/spark-llm-main) {REPO}, the host's address {HOSTIP}, the gateway in `ip route get`'s answer 192.0.2.1
(TEST-NET-1); /usr/local/cuda becomes the case's machine folder ({SIDE}/machine/...). The writer refuses (ValueError)
an output that still holds the home, the user name's machine forms (/home/<user>, <user>@), the host name (step A's
meta, never written) or any address step A saw but the host's (the route's `src`, which the oracle reads as the
host's address, is never rewritten: one that is not the host's is refused), and two listings of one path that
disagree. It never reads the bytes of a file the plan calls a secret: the key file is left out (the harness writes a
fresh key), any other secret file gets a dummy text.
"""

import json
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

FORMAT = "spark-llm recording 1"
SECRET_DUMMY = "# recorded by spark-llm's step A: a secret file, its bytes were not read\n"
GATEWAY = "192.0.2.1"
TYPES = {"f": "file", "d": "dir", "l": "symlink"}
LEADS_TO = {"f": "file", "d": "dir"}


def fields(data: bytes) -> list[str]:
    """NUL-terminated fields (surrogateescape: any byte survives)."""
    parts = data.split(b"\0")
    if parts and parts[-1] == b"":
        parts.pop()
    return [part.decode("utf-8", "surrogateescape") for part in parts]


def pairs(data: bytes) -> dict[str, str]:
    found = fields(data)
    return {found[i]: found[i + 1] for i in range(0, len(found) - 1, 2)}


@dataclass(frozen=True)
class Normalizer:
    """The machine's own values and the placeholders that replace them."""

    home: str
    base: str
    repo: str
    host: str
    machine: str
    host_name: str = ""  # the machine's name (`hostname`): never written, and refused wherever it is
    addresses: tuple[str, ...] = ()  # every other address step A saw (`machine_addresses`): refused wherever it is

    def replacements(self) -> list[tuple[str, str]]:
        found = [(self.base, "{BASE}"), (self.repo, "{REPO}"), (self.home, "{HOME}")]
        return sorted((pair for pair in found if pair[0]), key=lambda pair: -len(pair[0]))

    def text(self, text: str) -> str:
        for value, name in self.replacements():
            text = text.replace(value, name)
        if self.host:  # the address as an address of its own, never inside a longer number (198.51.100.70)
            text = _address_re(self.host).sub("{HOSTIP}", text)
        return text

    def path(self, path: str) -> str:
        cuda = self.machine + "/usr/local/cuda"
        if path == cuda or path.startswith(cuda + "/"):
            return "{SIDE}/machine" + path[len(self.machine) :]
        return self.text(path)

    def forbidden(self) -> list[str]:
        """What must not be left anywhere in the recording as text: the home and the user name's machine forms."""
        user = Path(self.home).name
        found = [self.home, f"/home/{user}", f"{user}@"] if user else [self.home]
        return [value for value in found if value]

    def names_machine(self, line: str) -> bool:
        """Whether a line still names the machine: a `forbidden` value anywhere; the host's address or any other
        address step A saw (the route's `src` and gateway, a listener's address, every word of `hostname -I`), each as
        an address of its own; or the host name as a name of its own (any case; not inside a longer name, such as an
        image tag that happens to hold it)."""
        if any(value in line for value in self.forbidden()):
            return True
        if any(_address_re(address).search(line) for address in (self.host, *self.addresses) if address):
            return True
        if not self.host_name:
            return False
        name = re.escape(self.host_name)
        return re.search(rf"(?<![A-Za-z0-9-]){name}(?![A-Za-z0-9-])", line, re.I) is not None


def _address_re(address: str) -> re.Pattern[str]:
    """An address as an address of its own: not inside a longer address or number."""
    if ":" in address:  # IPv6
        return re.compile(rf"(?<![0-9A-Fa-f:]){re.escape(address)}(?![0-9A-Fa-f:])", re.I)
    return re.compile(rf"(?<![0-9.]){re.escape(address)}(?![0-9])(?!\.[0-9])")


def _not_the_machines(address: str) -> bool:
    """A wildcard or loopback address (or none): it names no machine."""
    return address in ("", "*", "0.0.0.0", "::", "::1") or address.startswith(("127.", "::ffff:127."))


def machine_addresses(out: Path, meta: dict[str, str]) -> set[str]:
    """Every address step A saw, as the machine answered (before any rewriting): the route's `src` and gateway (`ip
    -4 route get`), the local address of every listener `ss -ltn` showed, and every word of `hostname -I` (step A's
    meta `host_addresses`, when the plan asks it); less the wildcard and loopback ones."""
    found = set(meta.get("host_addresses", "").split())
    for folder in (out / "queries").iterdir():
        argv = fields((folder / "argv").read_bytes())
        stdout = (folder / "stdout").read_bytes().decode("utf-8", "replace")
        if argv[:2] == ["ip", "-4"]:
            found |= set(re.findall(r"\b(?:src|via) (\S+)", stdout))
        if argv[:1] == ["ss"]:
            for line in stdout.splitlines()[1:]:
                words = line.split()
                if len(words) >= 4:
                    local = words[3]
                    found.add(local[1 : local.index("]")] if local.startswith("[") else local.rsplit(":", 1)[0])
    return {address.split("%", 1)[0] for address in found if not _not_the_machines(address.split("%", 1)[0])}


def _secret(path: str, patterns: list[str]) -> bool:
    return any(_bash_match(path, pattern) for pattern in patterns)


def _bash_match(text: str, pattern: str) -> bool:
    """`[[ $text == $pattern ]]`: `*` matches anything, `/` included."""
    regex = "".join(
        ".*" if part == "*" else "." if part == "?" else re.escape(part) for part in re.split(r"(\*|\?)", pattern)
    )
    return re.fullmatch(regex, text, re.S) is not None


def _resolve(pattern: str, meta: dict[str, str]) -> str:
    for name, key in (("{BASE}", "base"), ("{HF_HOME}", "hf_home"), ("{HOME}", "home"), ("{MACHINE}", "machine")):
        pattern = pattern.replace(name, meta[key])
    return pattern


def _text(data: bytes) -> str | None:
    """A file's bytes as text, or None when they are not UTF-8 text (a NUL, an invalid sequence)."""
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def read_entries(out: Path) -> Iterator[list[str]]:
    found = fields((out / "entries").read_bytes())
    for i in range(0, len(found) - 6, 7):
        yield found[i : i + 7]


def tree(out: Path, meta: dict[str, str], norm: Normalizer, secrets: list[str]) -> tuple[list[dict[str, object]], bool]:
    """The recorded entries as scenario.Entry dicts (and a link's `leads_to`), and whether there is a key file."""
    index = pairs((out / "contents.index").read_bytes())
    contents = {path: (out / "contents" / number).read_bytes() for number, path in index.items()}
    key_file = meta["base"] + "/.api_key"
    found: dict[str, dict[str, object]] = {}
    listed: dict[str, list[str]] = {}
    has_key = False
    for raw in read_entries(out):
        path, kind, leads, size, mtime, mode, target = raw
        if path in listed:  # listed again (a folder of one plan line under another's): it must agree
            if listed[path] != raw:
                raise ValueError(f"listed twice, differently: {norm.path(path)} (the machine changed under step A?)")
            continue
        listed[path] = raw
        if path == key_file:
            has_key = kind == "f"
            continue
        if kind not in TYPES:
            continue  # a socket, a FIFO, a device: nothing the oracle reads
        entry: dict[str, object] = {"path": norm.path(path), "type": TYPES[kind], "mtime": int(float(mtime))}
        if kind == "l":
            entry["target"] = norm.text(target)
            entry["leads_to"] = LEADS_TO.get(leads, "none")
        else:
            entry["mode"] = mode
        if kind == "f":
            if _secret(path, secrets):
                entry["content"] = SECRET_DUMMY
            elif path in contents and (text := _text(contents[path])) is not None and len(contents[path]) == int(size):
                entry["content"] = norm.text(text)
            else:
                entry["size"] = int(size)
        found[str(entry["path"])] = entry
    return [found[path] for path in sorted(found)], has_key


def answers(out: Path, norm: Normalizer) -> list[dict[str, object]]:
    found = []
    folders = sorted((out / "queries").iterdir(), key=lambda p: int(p.name))
    for folder in folders:
        argv = [norm.text(arg) for arg in fields((folder / "argv").read_bytes())]
        stdout = norm.text((folder / "stdout").read_bytes().decode("utf-8", "replace"))
        if argv[:2] == ["ip", "-4"]:
            stdout = re.sub(r"\bvia \S+", f"via {GATEWAY}", stdout)
        found.append(
            {
                "argv": argv,
                "mode": (folder / "mode").read_text().strip(),
                "stdout": stdout,
                "stderr": norm.text((folder / "stderr").read_bytes().decode("utf-8", "replace")),
                "status": int((folder / "status").read_text()),
            }
        )
    return found


def fidelity(out: Path, recorded: list[dict[str, object]]) -> list[dict[str, object]]:
    """stub_fidelity.sh's results (fidelity: `N same` or `N differs FIELD...` lines), by the query's argv."""
    path = out / "fidelity"
    if not path.exists():
        return []
    found = []
    for line in path.read_text().splitlines():
        number, verdict, *differs = line.split()
        found.append({"argv": recorded[int(number) - 1]["argv"], "same": verdict == "same", "differs": differs})
    return found


def write(out: Path, target: Path, *, repo: str | None = None, description: str = "") -> None:
    """Turn step A's OUT into the recorded scenario folder `target` (made or replaced file by file)."""
    if (out / "format").read_text().strip() != FORMAT:
        raise ValueError(f"{out} is not a recording of format {FORMAT!r}")
    meta = pairs((out / "meta").read_bytes())
    host = meta["host"].split()[0] if meta["host"].split() else ""
    norm = Normalizer(
        meta["home"],
        meta["base"],
        repo or meta["home"] + "/spark-llm-main",
        host,
        meta["machine"],
        meta.get("host_name", ""),
        tuple(sorted(machine_addresses(out, meta) - {host, GATEWAY})),  # (GATEWAY: the writer's own stand-in)
    )
    plan_secrets = [_resolve(line.split("\t", 1)[1], meta) for line in _plan_lines(out) if line.startswith("secret\t")]
    entries, has_key = tree(out, meta, norm, plan_secrets)
    recorded = answers(out, norm)
    plan = _plan_lines(out)
    credentials = {line.split("\t", 1)[1] for line in plan if line.startswith("envset\t")}
    asked = [line.split("\t", 1)[1] for line in plan if line.startswith("tool\t")]
    env = {name: norm.text(value) for name, value in pairs((out / "env").read_bytes()).items()}
    tools = pairs((out / "tools").read_bytes())
    facts = {
        "format": 1,
        "description": description or "The Spark as step A recorded it (tests/parity/capture/record_spark.sh).",
        "recorded_at": meta["recorded_at"],
        "env": {name: value for name, value in sorted(env.items()) if name not in credentials},
        "env_set": sorted(name for name in env if name in credentials),  # a credential: only that it is set
        "tools": dict(sorted(tools.items())),
        "tools_missing": sorted(name for name in asked if name not in tools),
        "absent": sorted({norm.path(path) for path in fields((out / "absent").read_bytes())}),
        "globs": [
            {"pattern": norm.path(pattern), "matches": int(count)}
            for pattern, count in pairs((out / "globs").read_bytes()).items()
        ],
        "api_key": has_key,
    }
    texts = {
        "scenario.json": json.dumps(facts, indent=1, ensure_ascii=False) + "\n",
        "tree.jsonl": "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries),
        "answers.jsonl": "".join(json.dumps(answer, ensure_ascii=False) + "\n" for answer in recorded),
        "fidelity.jsonl": "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in fidelity(out, recorded)),
    }
    leaks = [
        f"{name}:{number}"
        for name, text in texts.items()
        for number, line in enumerate(text.splitlines(), start=1)
        if norm.names_machine(line)
    ]
    if leaks:
        raise ValueError(f"the recording still names the machine (its address, home or user) at: {', '.join(leaks)}")
    target.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (target / name).write_text(text, encoding="utf-8")


def _plan_lines(out: Path) -> list[str]:
    """The plan step A ran with: record_spark.sh copies it into OUT as plan.tsv."""
    return (out / "plan.tsv").read_text().splitlines()


def main(args: list[str]) -> int:
    repo = None
    if "--repo" in args:
        at = args.index("--repo")
        repo = args[at + 1]
        args = args[:at] + args[at + 2 :]
    if len(args) != 2:
        print("usage: writer.py OUT TARGET [--repo DIR]", file=sys.stderr)
        return 2
    write(Path(args[0]), Path(args[1]), repo=repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
