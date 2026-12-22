"""What the PolyStrata tests share: the builds of the model files, a machine whose state folder is the oracle's BASE
here, the engine's files laid out on disk (for the oracle) and in the fakes (for the package) at the same paths, and
the oracle's stand-ins for the programs it runs (PRELUDE, and the interpreter and pip of PolyStrata's environment as
small scripts on disk). Every stand-in of the oracle's appends the call it got to the file $CALLS, so a test compares
the oracle's calls with the package's runs and queries."""

import re
from collections.abc import Callable, Iterable
from pathlib import Path

from spark_llm import app
from spark_llm.engines.polystrata.engine import PolyStrata
from spark_llm.errors import SparkLlmError
from spark_llm.schema import Build
from tests.fakes import ConsoleLine
from tests.unit.machine import Machine, machine, registry
from tests.unit.oracle_shell import definitions, is_oracle_build, run_bash

# The builds the oracle has a row for, which the tests compare with it (those added since: test_ple_table.py).
BUILDS = [build for build in registry().builds() if build.engine == "polystrata" and is_oracle_build(build)]
IDS = [build.model for build in BUILDS]
STRATA = [build for build in BUILDS if build.options["engine_program"] == "strata"]
POLY = [build for build in BUILDS if build.options["engine_program"] == "poly"]
REF = registry().setting("PS_REF").default
FOLDER = registry().engines["polystrata"].paths["folder"]  # the package's own checkout (polystrata-checkout)
REPO = registry().setting("PS_REPO").default
WHEELS = registry().engines["polystrata"].pins["cuda_wheels"].split()
# What each build's folder holds when installed: its GGUF shards, as the model files' include patterns name them.
GGUFS = {
    "cybertiel-q4": ["Cyber-Tiel-Coder-35B-A3B-UD-Q4_K_XL.gguf", "mmproj-F16.gguf"],
    "cybertiel-q8": ["Cyber-Tiel-Coder-35B-A3B-UD-Q8_K_XL.gguf"],
    "flashnext-iq3s": [f"IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000{i}-of-00003.gguf" for i in (1, 2, 3)],
    "flashnext-abl-iq3xxs": [f"Qwen3.8-Flash-Next-Uncensored-IQ3_XXS-0000{i}-of-00002.gguf" for i in (1, 2)],
}
NVCC = "/opt/cuda-13/bin/nvcc"  # what `command -v nvcc` finds when /usr/local/cuda has none
ENGINE_VERSION = "0.3.1-cuda"
PREVIEW = '{\n "exe": "the engine it resolved"\n}\n'  # what the interpreter stand-in prints for a preview
PIECES = ("weights", "checkout", "venv", "poly", "engine", "cuda", "drafter", "pack", "projection")

# The interpreter of PolyStrata's environment, as the oracle runs it: it records each call (its folder and arguments)
# and keeps a here-document's text in $CALLS.stdin; `-B - write <cfg> ...` writes a run config naming the engine,
# `-B - preview - ...` prints PREVIEW, both failing with PY_FAIL's text and PY_STATUS when PY_FAIL is set;
# tools/strata_tokenizer.py exports a vocab.json into its --out folder.
INTERPRETER = r"""#!/bin/bash
{ printf 'py %s' "$PWD"; printf ' <%s>' "$@"; printf '\n'; } >> "$CALLS"
if [ "$1 $2" = "-B -" ]; then
  cat > "$CALLS.stdin"
  if [ -n "${PY_FAIL:-}" ]; then printf '%s\n' "$PY_FAIL" >&2; exit "${PY_STATUS:-1}"; fi
  case "$3" in
    preview) printf '{\n "exe": "the engine it resolved"\n}\n' ;;
    write) printf '{"exe": "%s"}\n' "$5/engine-feed/engine/0.3.1-cuda/strata" > "$4" ;;
  esac
  exit 0
fi
if [ "$1" = tools/strata_tokenizer.py ]; then
  echo "PYTHONPATH=$PYTHONPATH" >> "$CALLS"
  [ -z "${TOKENIZER_FAILS:-}" ] || { echo "no tokenizer in the GGUF" >&2; exit 1; }
  mkdir -p "$5/tokenizer"; printf '{}' > "$5/tokenizer/vocab.json"; echo exported
fi
"""
PIP = """#!/bin/bash
{ printf 'pip'; printf ' <%s>' "$@"; printf '\\n'; } >> "$CALLS"
"""

# The oracle's programs, replaced: each records its call in $CALLS. native_launch records the launch with its
# folder; need passes; `command -v nvcc` finds NVCC when it is set; docker is not there (so stop_all asks the Mac's
# Docker nothing); df has 900 GB free; git answers rev-parse with HEAD_SHA; `env` (ps_cli's) does what PolyStrata's
# CLI would: the update installs an engine (unless NO_ENGINE), the drafter fetch fetches it (unless NO_DRAFTER), the
# packer makes its --out folder; cmake's build makes strata-poly, failing the first BUILD_FAILS times; python3 -m venv
# makes the environment, any other python3 is the real one (the oracle's heredocs). First, the oracle's checkout is
# moved where the package keeps its own (PS_DIR and what spark-llm.sh 58-70 builds from it), so both name one folder:
# where the package never writes the Bash tool's checkout is test_install's own test (differences.toml,
# polystrata-checkout).
PRELUDE = (
    f'PS_DIR="$BASE/{FOLDER}"\n'
    + r"""PS_STORE="$PS_DIR/${PS_STORE#"$BASE/polystrata/"}"
PS_PROJECTION_FILE="$PS_DIR/${PS_PROJECTION_FILE#"$BASE/polystrata/"}"
calls(){ printf '%s\n' "$*" >> "$CALLS"; }
native_launch(){ printf 'launch %s %s %s:' "$PWD" "$1" "$2"; shift 2; printf ' <%s>' "$@"; printf '\n'; }
need(){ :; }
command(){
  if [ "$*" = "-v nvcc" ]; then [ -n "${NVCC:-}" ] && echo "$NVCC"; [ -n "${NVCC:-}" ]; return; fi
  builtin command "$@"
}
docker(){ return 1; }
df(){ printf 'Avail\n 900G\n'; }
sleep(){ :; }
ss(){ :; }
date(){ echo 2026-12-04T10:00:00+0000; }
git(){ calls "git $*"; case "$*" in *"rev-parse HEAD") [ -z "${HEAD_SHA:-}" ] || echo "$HEAD_SHA" ;; esac; }
env(){
  calls "env $*"
  local a out="" next=""
  for a in "$@"; do [ "$next" = 1 ] && out=$a; next=""; [ "$a" = --out ] && next=1; done
  case "$*" in
    *"strata.py update --no-control --yes")
      [ -n "${NO_ENGINE:-}" ] || { command mkdir -p "$PS_STORE/engine/0.3.1-cuda"
                                   : > "$PS_STORE/engine/0.3.1-cuda/strata"; } ;;
    *"strata.py drafting fetch"*)
      [ -n "${NO_DRAFTER:-}" ] || { command mkdir -p "$PS_DATA/dflash2"
        printf x > "$PS_DATA/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack"; } ;;
    *"tools/iq_pack.py"*) command mkdir -p "$out" ;;
  esac
}
cmake(){
  calls "cmake $* (in $PWD, PATH $PATH)"
  [ "$1" != -G ] || command mkdir -p build-poly-spark
  if [ "$1" = --build ]; then
    local n; n=$(cat "$CALLS.fails" 2>/dev/null || echo "${BUILD_FAILS:-0}")
    if [ "$n" -gt 0 ]; then echo $((n - 1)) > "$CALLS.fails"; echo "ptxas fatal" >&2; return 1; fi
    : > build-poly-spark/strata-poly; chmod +x build-poly-spark/strata-poly
  fi
}
python3(){
  if [ "$1" = -m ]; then
    calls "python3 $*"; command mkdir -p "$3/bin"; : > "$3/bin/python"; : > "$3/bin/pip"; chmod +x "$3/bin/"*; return
  fi
  command python3 "$@"
}
"""
)

NVCC_LINE = "nvcc=/usr/local/cuda/bin/nvcc;"


def base(tmp_path: Path) -> Path:
    return tmp_path / "spark-llm"


def ps_dir(tmp_path: Path) -> Path:
    """The package's checkout, where the oracle here keeps its own too (PRELUDE)."""
    return base(tmp_path) / FOLDER


def terminal(tmp_path: Path) -> Path:
    return ps_dir(tmp_path) / "terminal"


def ps_py(tmp_path: Path) -> Path:
    return terminal(tmp_path) / ".venv" / "bin" / "python"


def data(tmp_path: Path) -> Path:
    return base(tmp_path) / "polystrata-data"


def store(tmp_path: Path) -> Path:
    return terminal(tmp_path) / "engine-feed"


def model_dir(tmp_path: Path, build: Build) -> Path:
    return base(tmp_path) / "models" / build.folder


def first_shard(tmp_path: Path, build: Build) -> Path:
    return model_dir(tmp_path, build) / GGUFS[build.folder][0]


def pack_dir(tmp_path: Path, build: Build) -> Path:
    return data(tmp_path) / "packs" / build.model


def drafter(tmp_path: Path, build: Build) -> Path:
    return data(tmp_path) / str(build.options["drafter_file"])


def projection(tmp_path: Path, build: Build) -> Path:
    return ps_dir(tmp_path) / str(build.options["refusal_projection_file"])


def config_path(tmp_path: Path, build: Build) -> Path:
    return data(tmp_path) / f"strata-{build.model}.json"


def stamp_text(build: Build, tmp_path: Path) -> str:
    """ps_pack_want: the first shard's name and the pack options, as the stamp holds them."""
    return f"{first_shard(tmp_path, build).name} {' '.join(build.options.get('pack_args', []))}\n"  # type: ignore[arg-type]


def home_machine(
    tmp_path: Path, env: dict[str, str] | None = None, *, dry_run: bool = False, which: dict[str, str] | None = None
) -> Machine:
    """A machine whose state folder is `tmp_path`/spark-llm, the oracle's BASE here (its logs/ folder made on disk and
    in the fakes), with python3 on its PATH and, unless `which` says otherwise, git, cmake and nvcc installed."""
    (base(tmp_path) / "logs").mkdir(parents=True, exist_ok=True)
    tools = {"git": "/usr/bin/git", "cmake": "/usr/bin/cmake", "nvcc": NVCC} if which is None else which
    m = machine({"SPARK_LLM_HOME": str(base(tmp_path)), "PATH": "/usr/bin", **(env or {})}, dry_run=dry_run,
                which=tools)  # fmt: skip
    m.files.add_file(Path("/usr/bin/python3"), mode=0o755)
    m.files.add_dir(base(tmp_path) / "logs")
    return m


def put(m: Machine, path: Path, data_: bytes | str = b"", mode: int = 0o644) -> None:
    """A file on disk (for the oracle) and in the fakes (for the package), at the same path."""
    raw = data_.encode() if isinstance(data_, str) else data_
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    path.chmod(mode)
    if m.files.is_file(path):  # a file laid out before: replaced
        m.files.remove(path)
    m.files.add_file(path, raw, mode=mode)


def put_dir(m: Machine, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    m.files.add_dir(path)


def lay_out(m: Machine, tmp_path: Path, build: Build, pieces: Iterable[str]) -> None:
    """The pieces of an installed `build` named in `pieces` (PIECES), each where the oracle looks for it."""
    pieces = set(pieces)
    strata = build.options["engine_program"] == "strata"
    if "weights" in pieces:
        for name in GGUFS[build.folder]:
            put(m, model_dir(tmp_path, build) / name, b"gguf")
    if "checkout" in pieces:
        put(m, ps_dir(tmp_path) / ".git" / "HEAD", f"{REF}\n")
        put(m, terminal(tmp_path) / "serve" / "server.py", "# serve/server.py\n")
        put(m, terminal(tmp_path) / "requirements.txt", "numpy\n")
    if "venv" in pieces:
        put(m, ps_py(tmp_path), INTERPRETER, 0o755)
        put(m, terminal(tmp_path) / ".venv" / "bin" / "pip", PIP, 0o755)
    if "poly" in pieces:
        put(m, ps_dir(tmp_path) / "build-poly-spark" / "strata-poly", b"elf", 0o755)
        put(m, ps_dir(tmp_path) / "build-poly-spark" / ".built-from", f"{REF}\n")
    if "engine" in pieces:
        put(m, store(tmp_path) / "engine" / ENGINE_VERSION / "strata", b"elf", 0o755)
        put(m, store(tmp_path) / "engine" / ENGINE_VERSION / "BUILD.json", '{"version": "0.3.1"}')
    if "cuda" in pieces:
        lib = terminal(tmp_path) / ".venv/lib/python3.12/site-packages/nvidia/cublas/lib/libcublas.so.13"
        put(m, lib, b"so")
    if "drafter" in pieces and strata:
        put(m, drafter(tmp_path, build), b"pack")
    if "pack" in pieces:
        put(m, pack_dir(tmp_path, build) / "tokenizer" / "vocab.json", "{}")
        if strata:
            put(m, pack_dir(tmp_path, build) / ".spark-llm-pack", stamp_text(build, tmp_path))
    if "projection" in pieces and "refusal_projection_file" in build.options:
        put(m, projection(tmp_path, build), b"gguf")


def installed(m: Machine, tmp_path: Path, build: Build, *, without: Iterable[str] = ()) -> None:
    lay_out(m, tmp_path, build, set(PIECES) - set(without))


def engine(m: Machine) -> PolyStrata:
    spec = registry().engines["polystrata"]
    found = app.engine_class(spec)(m.ctx, spec)
    assert isinstance(found, PolyStrata)
    return found


def oracle_env(tmp_path: Path, env: dict[str, str] | None = None) -> dict[str, str]:
    return {
        "SPARK_LLM_HOME": str(base(tmp_path)),
        "CALLS": str(tmp_path / "calls"),
        "NVCC": NVCC,
        **(env or {}),
    }


def oracle(
    tmp_path: Path,
    calls: list[str],
    env: dict[str, str] | None = None,
    *,
    nvcc: Path | None = None,
    prelude: str = PRELUDE,
) -> list[tuple[int, str]]:
    """oracle_shell.oracle_calls, with ps_install's one read of the machine (`nvcc=/usr/local/cuda/bin/nvcc`) pointed
    at `nvcc` when given (as the parity harness does), and each call's output kept apart from the calls it made."""
    defined = definitions()
    if nvcc is not None:
        defined = defined.replace(NVCC_LINE, f"nvcc={nvcc};")
    body = "\n".join(
        f'if out=$( {{ {line}\n}} 2>&1 ); then rc=0; else rc=$?; fi; printf "%s %s\\036" "$rc" "$out"' for line in calls
    )
    result = run_bash(f"{defined}\n{prelude}\n{body}\n", oracle_env(tmp_path, env))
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


def rendered(lines: list[ConsoleLine]) -> str:
    """The console as the terminal shows it (say bold, on either stream), less the trailing newline `$(...)` drops."""
    text = ""
    for line in lines:
        if line.kind in ("out", "err"):
            text += line.text
        elif line.kind in ("say", "say_err"):
            text += f"\033[1m{line.text}\033[0m\n"
        else:
            text += f"{line.text}\n"
    return text.rstrip("\n")


def outcome(m: Machine, action: Callable[[], object]) -> tuple[int, str]:
    """`action()`'s status and the console it leaves, with its error as the oracle prints it (`error: ...`)."""
    try:
        action()
    except SparkLlmError as error:
        return 1, "\n".join(part for part in (rendered(m.console.lines), f"error: {error}") if part)
    return 0, rendered(m.console.lines)


def interpreter_call(folder: Path, argv: list[str]) -> str:
    """How the INTERPRETER stand-in records a call."""
    return f"py {folder}" + "".join(f" <{arg}>" for arg in argv)


def strata_json_args(tmp_path: Path, build: Build, *, ctx: str = "262144", projection_on: bool = False) -> list[str]:
    """ps_strata_json's arguments after its mode and config path, for an installed build."""
    shard = str(first_shard(tmp_path, build))
    shards = [model_dir(tmp_path, build) / name for name in GGUFS[build.folder]]
    ple = shard if build.options["ple_shard"] == "first" else str(shards[-1])
    envs = " ".join(f"{k}={v}" for k, v in build.options.get("engine_env", {}).items())  # type: ignore[union-attr]
    return [
        str(terminal(tmp_path)), str(store(tmp_path)), str(data(tmp_path)), shard, ple, str(pack_dir(tmp_path, build)),
        ctx, str(build.options["set_name"]), build.served,
        str(base(tmp_path) / "logs" / f"polystrata-{build.model}.log"),
        str(projection(tmp_path, build)) if projection_on else "", envs,
    ]  # fmt: skip


def oracle_heredoc(function: str) -> str:
    """The text of the `<<'PY'` here-document in the oracle's function `function`, as bash feeds it on stdin."""
    text = definitions()
    start = text.index(f"\n{function}(){{")
    begin = text.index("<<'PY'\n", start) + len("<<'PY'\n")
    end = text.index("\nPY\n", begin)
    return text[begin:end] + "\n"


SAY = re.compile(r"\x1b\[1m(.*)\x1b\[0m")
