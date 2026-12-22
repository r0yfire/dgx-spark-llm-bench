"""What the Strata tests share: the builds of the model files, a machine whose state folder is the oracle's BASE here,
the engine's files laid out on disk (for the oracle) and in the fakes (for the package) at the same paths, and the
oracle's stand-ins for the programs it runs (PRELUDE, and the interpreter of Strata's environment and the Hugging Face
CLI as small scripts on disk). The model files are sparse files of their pinned sizes, each with the line of the
verified cache an install leaves (`SHA-256 size mtime name`); nothing is ever hashed. Every stand-in of the oracle's
appends the call it got to the file $CALLS, so a test compares the oracle's calls with the package's."""

import os
from collections.abc import Iterable
from pathlib import Path

from spark_llm import app
from spark_llm.engines.strata.engine import Strata
from spark_llm.schema import Build
from tests.fakes import QueryCall, RunCall
from tests.unit.machine import Machine, machine, registry
from tests.unit.oracle_shell import definitions, is_oracle_build, run_bash
from tests.unit.test_downloads.helpers import STAT, STAT_ENV
from tests.unit.test_engine_polystrata.helpers import outcome, rendered

__all__ = ["outcome", "rendered"]

# The oracle's builds (the 1017 sets), which the tests compare with the oracle, and the builds added since (Task 32,
# ruling R32-8: DeepSeek-V4.1-Flash-1214), which test_added.py tests on their own terms.
BUILDS = [build for build in registry().builds() if build.engine == "strata" and is_oracle_build(build)]
IDS = [build.model for build in BUILDS]
ADDED = [build for build in registry().builds() if build.engine == "strata" and not is_oracle_build(build)]
SPEC = registry().engines["strata"]
TAG, REF, REPO = SPEC.pins["tag"], SPEC.pins["ref"], SPEC.pins["repo"]
VERSION, PKG_SHA = SPEC.pins["engine_version"], SPEC.pins["package_sha256"]
PKG = f"strata-dsv41-{VERSION}-linux-aarch64-cuda-cuda13.tar.gz"
PKG_URL = f"{SPEC.pins['releases']}/{TAG}/{PKG}"
ENGINE_SUBDIR = f"{VERSION}-linux-aarch64-cuda-cuda13"
MTIME = 1_700_000_000  # every model file's modification time, on disk and in the fakes
PREVIEW = '{\n "exe": "the engine"\n}\n'  # what the interpreter stand-in prints for a preview
PIECES = ("set", "shared", "checkout", "venv", "engine", "pack")
PACK_INFO = "pack: every tensor all present\n"


def other(build: Build) -> Build:
    """The other DeepSeek set (its shards 1-3 are this one's, byte for byte)."""
    return next(each for each in BUILDS if each != build)


def pinned(build: Build, option: str = "files") -> list[tuple[str, int, str]]:
    """A build's pinned files (`files`) or the shared files (`shared_files`): (SHA-256, size, name)."""
    lines = build.options[option]
    assert isinstance(lines, list)
    return [(sha, int(size), name) for sha, size, name in (str(line).split(" ", 2) for line in lines)]


# ---------------------------------------------------------------- the folders


def base(tmp_path: Path) -> Path:
    return tmp_path / "spark-llm"


def st_dir(tmp_path: Path) -> Path:
    return base(tmp_path) / "strata-dsv41"


def st_src(tmp_path: Path) -> Path:
    return st_dir(tmp_path) / "strata-0.2.13"


def st_py(tmp_path: Path) -> Path:
    return st_src(tmp_path) / ".venv" / "bin" / "python"


def st_exe(tmp_path: Path) -> Path:
    return st_dir(tmp_path) / "engine-dsv41" / ENGINE_SUBDIR / "strata-dsv41"


def model_dir(tmp_path: Path, build: Build) -> Path:
    return base(tmp_path) / "models" / build.folder


def shared(tmp_path: Path, build: Build) -> Path:
    return base(tmp_path) / "models" / str(build.options["shared_folder"])


def pack_dir(tmp_path: Path, build: Build) -> Path:
    return model_dir(tmp_path, build) / "pack"


def config_path(tmp_path: Path, build: Build) -> Path:
    return st_dir(tmp_path) / f"spark-llm-{build.model}.json"


def pack_want(build: Build) -> str:
    """st_pack_want: `strata <ref>`, then the set's files and the shared files, one line each."""
    lines = [f"strata {REF}", *map(str, build.options["files"]), *map(str, build.options["shared_files"])]  # type: ignore[call-overload]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- laying files out (on disk, in the fakes or both)


def put(m: Machine, path: Path, data: bytes | str = b"", mode: int = 0o644, *, disk: bool = True) -> None:
    """A file in the fakes (for the package) and, unless `disk` is False, on disk (for the oracle)."""
    raw = data.encode() if isinstance(data, str) else data
    if disk:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        path.chmod(mode)
    if m.files.is_file(path) or m.files.is_symlink(path):
        m.files.remove(path)
    m.files.add_file(path, raw, mode=mode)


def put_sized(m: Machine, path: Path, size: int, *, disk: bool = True) -> None:
    """A model file of `size` bytes (sparse on disk, a placeholder in the fakes), modified at MTIME."""
    if disk:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            file.truncate(size)
        os.utime(path, (MTIME, MTIME))
    if m.files.is_file(path):
        m.files.remove(path)
    m.files.add_file(path, size=size, mtime_ns=MTIME * 1_000_000_000)


def put_link(m: Machine, link: Path, target: str) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    m.files.add_symlink(link, Path(target))


def vouch(m: Machine, path: Path, sha: str, size: int, *, disk: bool = True) -> None:
    """The verified cache's line for the file `path` (st_verify's record), beside it."""
    stamp = path.parent / ".spark-llm-verified"
    before = m.files.read_text(stamp) if m.files.is_file(stamp) else ""
    put(m, stamp, f"{before}{sha} {size} {MTIME} {path.name}\n", disk=disk)


def put_pinned(m: Machine, folder: Path, sha: str, size: int, name: str, *, verified: bool = True) -> None:
    put_sized(m, folder / name, size)
    if verified:
        vouch(m, folder / name, sha, size)


def lay_out(m: Machine, tmp_path: Path, build: Build, pieces: Iterable[str]) -> None:
    """The pieces of an installed `build` named in `pieces` (PIECES), each where the oracle looks for it."""
    pieces = set(pieces)
    if "set" in pieces:
        for sha, size, name in pinned(build):
            put_pinned(m, model_dir(tmp_path, build), sha, size, name)
    if "shared" in pieces:
        for sha, size, name in pinned(build, "shared_files"):
            put_pinned(m, shared(tmp_path, build), sha, size, name)
    if "checkout" in pieces:
        checkout(m, tmp_path)
    if "venv" in pieces:
        put(m, st_py(tmp_path), INTERPRETER, 0o755)
    if "engine" in pieces:
        put(m, st_exe(tmp_path), b"elf", 0o755)
    if "pack" in pieces:
        put(m, pack_dir(tmp_path, build) / "tensor-map.json", '{"tensors": 1}')
        put(m, pack_dir(tmp_path, build) / ".spark-llm-pack", pack_want(build))


def checkout(m: Machine, tmp_path: Path, *, disk: bool = True) -> None:
    """Strata's checkout at its tag: what the install and the start read in it."""
    src = st_src(tmp_path)
    put(m, src / ".git" / "HEAD", f"{REF}\n", disk=disk)
    put(m, src / "requirements.txt", "numpy\n", disk=disk)
    put(m, src / "serve" / "server.py", "# serve/server.py\n", disk=disk)
    put(m, src / "data" / "dsv41" / "profile-2.00.bin", "profile", disk=disk)


def installed(m: Machine, tmp_path: Path, build: Build, *, without: Iterable[str] = ()) -> None:
    lay_out(m, tmp_path, build, set(PIECES) - set(without))


def home_machine(
    tmp_path: Path, env: dict[str, str] | None = None, *, dry_run: bool = False, which: dict[str, str] | None = None
) -> Machine:
    """A machine whose state folder is `tmp_path`/spark-llm, the oracle's BASE here (its logs/ folder made on disk and
    in the fakes), with python3 on its PATH and, unless `which` says otherwise, git, curl and sha256sum installed."""
    (base(tmp_path) / "logs").mkdir(parents=True, exist_ok=True)
    tools = {"git": "/usr/bin/git", "curl": "/usr/bin/curl", "sha256sum": "/usr/bin/sha256sum"}
    m = machine({"SPARK_LLM_HOME": str(base(tmp_path)), "PATH": "/usr/bin", **(env or {})}, dry_run=dry_run,
                which=tools if which is None else which)  # fmt: skip
    m.files.add_file(Path("/usr/bin/python3"), mode=0o755)
    m.files.add_file(base(tmp_path) / "venv" / "bin" / "hf", mode=0o755)  # the oracle's has its stand-in there
    m.files.add_dir(base(tmp_path) / "logs")
    return m


def engine(m: Machine) -> Strata:
    found = app.engine_class(SPEC)(m.ctx, SPEC)
    assert isinstance(found, Strata)
    return found


# ---------------------------------------------------------------- the oracle's stand-ins

# The interpreter of Strata's environment, as the oracle runs it. A here-document's call (`-B -`) is recorded with its
# folder and its text kept in $CALLS.stdin: `write <cfg> <exe> <pack> ...` writes a run config naming the engine and
# the pack, `preview - ...` prints PREVIEW, both failing with PY_FAIL's text and PY_STATUS when PY_FAIL is set; the
# engine installer (`-B - <engine dir> <package>`) installs the engine there unless INSTALLER_REFUSES (or NO_EXE:
# it then succeeds and installs nothing). Any other call
# (pip) is recorded without its folder. What the programs print on the terminal is left out (the package's fakes print
# nothing for a run).
INTERPRETER = rf"""#!/bin/bash
if [ "$1 $2" = "-B -" ]; then
  {{ printf 'py %s' "$PWD"; printf ' <%s>' "$@"; printf '\n'; }} >> "$CALLS"
  cat > "$CALLS.stdin"
  if [ -n "${{PY_FAIL:-}}" ]; then printf '%s\n' "$PY_FAIL" >&2; exit "${{PY_STATUS:-1}}"; fi
  case "$3" in
    preview) printf '{{\n "exe": "the engine"\n}}\n' ;;
    write) printf '{{"exe": "%s", "args": ["--pack", "%s", "--experts", "6"], ' "$5" "$6" > "$4"
           printf '"env": {{"DS4_ASYNC_T": "4"}}}}\n' >> "$4" ;;
    *) [ -z "${{INSTALLER_REFUSES:-}}" ] || exit 1
       [ -n "${{NO_EXE:-}}" ] || {{ mkdir -p "$3/{ENGINE_SUBDIR}"; printf elf > "$3/{ENGINE_SUBDIR}/strata-dsv41"
                                   chmod +x "$3/{ENGINE_SUBDIR}/strata-dsv41"; }} ;;
  esac
  exit 0
fi
{{ printf 'py'; printf ' <%s>' "$@"; printf '\n'; }} >> "$CALLS"
"""

# The Hugging Face CLI at $BASE/venv/bin/hf (`hf download <repo> <name> --revision <rev> --local-dir <dir>`): makes
# the file, of the size $SIZES gives its name, modified at MTIME.
HF = rf"""#!/bin/bash
{{ printf 'hf'; printf ' <%s>' "$@"; printf '\n'; }} >> "$CALLS"
f="$7/$3"; mkdir -p "$(dirname "$f")"
"$PY" -c 'import os, sys
f = open(sys.argv[1], "wb"); f.truncate(int(sys.argv[2])); f.close(); os.utime(sys.argv[1], ({MTIME}, {MTIME}))' \
  "$f" "$(awk -v n="$3" '$2 == n {{print $1}}' "$SIZES")"
"""

# The oracle's programs, replaced: each records its call in $CALLS (but stat, readlink, awk, mkdir and mv, which the
# package does with its Files port). native_launch records the launch with its folder; need passes; docker is not
# there; df has 900 GB free; git answers rev-parse with HEAD_SHA and its clone makes the checkout; python3 -m venv
# makes the environment (the interpreter above); curl makes the file it is asked for (the engine package, or a .part
# of the size $SIZES gives), failing with CURL_STATUS; `sha256sum -c` (the package's pin) passes unless PIN_FAILS, and
# `sha256sum < f` prints the SHA-256 $SIZES gives the file's size; env runs the packer (it makes its --out folder)
# and the engine's --pack-info (PACK_INFO's text, PACK_INFO_STATUS its status); stat is GNU's (the Mac's is BSD's).
PRELUDE = (
    STAT
    + rf"""
calls(){{ printf '%s\n' "$*" >> "$CALLS"; }}
sized(){{ "$PY" -c 'import os, sys
f = open(sys.argv[1], "wb"); f.truncate(int(sys.argv[2])); f.close()
os.utime(sys.argv[1], ({MTIME}, {MTIME}))' "$1" "$2"; }}
native_launch(){{ printf 'launch %s %s %s:' "$PWD" "$1" "$2"; shift 2; printf ' <%s>' "$@"; printf '\n'; }}
need(){{ :; }}
docker(){{ return 1; }}
df(){{ printf 'Avail\n 900G\n'; }}
sleep(){{ calls "sleep $*"; }}
ss(){{ :; }}
date(){{ echo 2026-12-04T10:00:00+0000; }}
git(){{
  calls "git $*"
  case "$*" in
    *"rev-parse HEAD") [ -z "${{HEAD_SHA:-}}" ] || echo "$HEAD_SHA" ;;
    "clone "*) local d="${{@: -1}}"; command mkdir -p "$d/.git" "$d/data/dsv41"; echo "{REF}" > "$d/.git/HEAD"
               echo numpy > "$d/requirements.txt"; printf profile > "$d/data/dsv41/profile-2.00.bin" ;;
  esac
}}
python3(){{
  if [ "$1" = -m ]; then
    calls "python3 $*"; command mkdir -p "$3/bin"; command cp "$INTERPRETER" "$3/bin/python"; chmod +x "$3/bin/python"
    return
  fi
  command python3 "$@"
}}
curl(){{
  calls "curl $*"
  local a out="" next=""
  for a in "$@"; do [ "$next" = 1 ] && out=$a; next=""; [ "$a" = -o ] && next=1; done
  [ -z "${{CURL_STATUS:-}}" ] || return "$CURL_STATUS"
  case "$out" in
    *.part) local n; n=$(basename "${{out%.part}}"); sized "$out" "$(awk -v n="$n" '$2 == n {{print $1}}' "$SIZES")" ;;
    *) printf pkg > "$out" ;;
  esac
}}
sha256sum(){{
  if [ "${{1:-}}" = -c ]; then
    calls "sha256sum $* (in $PWD)"; cat > /dev/null
    [ -z "${{PIN_FAILS:-}}" ]; return
  fi
  local size; size=$("$PY" -c 'import os; print(os.fstat(0).st_size)')
  calls "sha256sum < ($size bytes)"
  awk -v s="$size" '$1 == s {{print $3 "  -"; exit}}' "$SIZES"
}}
env(){{
  calls "env $*"
  local a out="" next=""
  for a in "$@"; do [ "$next" = 1 ] && out=$a; next=""; [ "$a" = --out ] && next=1; done
  case "$*" in
    *pack_gguf.py*) command mkdir -p "$out" ;;
    *--pack-info*) printf '%s\n' "${{PACK_INFO:-{PACK_INFO.strip()}}}"; return "${{PACK_INFO_STATUS:-0}}" ;;
  esac
}}
ln(){{ calls "ln $*"; command ln "$@"; }}
rm(){{ calls "rm $*"; command rm "$@"; }}
cp(){{ calls "cp $*"; command cp "$@"; }}
"""
)


def sizes_file(tmp_path: Path, build: Build) -> Path:
    """$SIZES: `size name sha` for each of the build's pinned files and the shared files."""
    path = tmp_path / "sizes"
    rows = [f"{size} {name} {sha}" for sha, size, name in [*pinned(build), *pinned(build, "shared_files")]]
    path.write_text("\n".join(rows) + "\n")
    return path


def oracle_env(tmp_path: Path, build: Build, env: dict[str, str] | None = None) -> dict[str, str]:
    interpreter = tmp_path / "stand-ins" / "python"
    interpreter.parent.mkdir(exist_ok=True)
    interpreter.write_text(INTERPRETER)
    interpreter.chmod(0o755)
    hf = base(tmp_path) / "venv" / "bin" / "hf"
    if not hf.exists():
        hf.parent.mkdir(parents=True, exist_ok=True)
        hf.write_text(HF)
        hf.chmod(0o755)
    return {
        **STAT_ENV,
        "SPARK_LLM_HOME": str(base(tmp_path)),
        "CALLS": str(tmp_path / "calls"),
        "INTERPRETER": str(interpreter),
        "SIZES": str(sizes_file(tmp_path, build)),
        "HEAD_SHA": REF,
        **(env or {}),
    }


def oracle(
    tmp_path: Path, build: Build, calls: list[str], env: dict[str, str] | None = None, *, prelude: str = PRELUDE
) -> list[tuple[int, str]]:
    """Each Bash call after the oracle's definitions and `prelude`: its status and output (stdout and stderr
    together, as `$(...)` gives it)."""
    body = "\n".join(
        f'if out=$( {{ {line}\n}} 2>&1 ); then rc=0; else rc=$?; fi; printf "%s %s\\036" "$rc" "$out"' for line in calls
    )
    result = run_bash(f"{definitions()}\n{prelude}\n{body}\n", oracle_env(tmp_path, build, env))
    assert result.returncode == 0, result.stderr
    records = result.stdout.split("\x1e")
    assert records[-1] == ""
    found = []
    for record in records[:-1]:
        status, _, output = record.partition(" ")
        found.append((int(status), output))
    assert len(found) == len(calls)
    return found


def oracle_calls_made(tmp_path: Path) -> list[str]:
    """The calls the oracle's stand-ins recorded, in order (and forgotten, for the next run)."""
    path = tmp_path / "calls"
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    path.unlink()
    return lines


def interpreter_call(folder: Path | None, argv: list[str]) -> str:
    """How the INTERPRETER stand-in records a call (with its folder for a here-document's)."""
    return ("py" if folder is None else f"py {folder}") + "".join(f" <{arg}>" for arg in argv)


def shown_calls(m: Machine, tmp_path: Path) -> list[str]:
    """The package's runs, and its queries of git and sha256sum, as the oracle's stand-ins record theirs."""
    found = []
    for call in m.commands.calls:
        if isinstance(call, RunCall):
            argv = call.argv
            if argv[0] == str(st_py(tmp_path)):
                found.append(interpreter_call(call.cwd if argv[1:3] == ["-B", "-"] else None, argv[1:]))
            elif argv[0].endswith("/venv/bin/hf"):
                found.append("hf" + "".join(f" <{arg}>" for arg in argv[1:]))
            elif argv[:2] == ["sha256sum", "-c"]:
                found.append(f"{' '.join(argv)} (in {call.cwd})")
            else:
                found.append(" ".join(argv))
        elif isinstance(call, QueryCall) and call.argv[0] == "git":
            found.append(" ".join(call.argv))
        elif isinstance(call, QueryCall) and call.argv == ["sha256sum"]:
            assert call.input_file is not None
            found.append(f"sha256sum < ({m.files.size(call.input_file)} bytes)")
    return found


def strata_json_args(tmp_path: Path, build: Build, *, ctx: str = "1048576", port: str = "8000") -> list[str]:
    """st_json's arguments after its mode and config path: the engine, the pack, CTX, the served name, the engine's
    log, PORT and the checkout."""
    return [
        str(st_exe(tmp_path)), str(pack_dir(tmp_path, build)), ctx, build.served,
        str(base(tmp_path) / "logs" / f"strata-{build.model}.log"), port, str(st_src(tmp_path)),
    ]  # fmt: skip


def oracle_heredoc(function: str, after: str = "") -> str:
    """The text of the `<<'PY'` here-document in the oracle's function `function` (the first after `after`), as bash
    feeds it on stdin."""
    text = definitions()
    start = text.index(f"\n{function}(){{")
    begin = text.index("<<'PY'\n", text.index(after, start) if after else start) + len("<<'PY'\n")
    end = text.index("\nPY\n", begin)
    return text[begin:end] + "\n"
