"""What PolyStrata and Strata share (engine map S4, S5, S6): Strata's `serve/server.py`, which both start with the key
in its environment (spark-llm.sh ps_start 537-541, st_start 771-776); the run config the engine's own interpreter
writes before a start or prints for a dry run, from a here-document of the engine's (ps_strata_json 436-479 with
ps_strata_config 490-495 and ps_start 531-535; st_json 724-748 with st_config 749-753 and st_start 766-769), with the
two lines a dry run says before it (one copy of them: review of Task 19, F6); the stamp a pack carries (ps_pack_want,
ps_pack_ok 374-375 and 412; st_pack_want, st_pack_ok 694-695 and 712); and a value of a JSON file such as a run config
read and printed as the oracle's python3 reads and prints it into `$(...)` (ps_engine_version 481-488, st_cfg_get
754-760).

Core holds no engine's value: the folders, the interpreter, the script, the label and the wanted stamp are each
engine's own, passed in."""

import json
from collections.abc import Sequence
from pathlib import Path

from spark_llm.core.allowlists import native_env
from spark_llm.core.apikey import ApiKey
from spark_llm.core.context import Ctx
from spark_llm.core.engine import Identity, NativeServer
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.ports import Files

KEY_VARIABLE = "STRATA_API_KEY"  # serve/server.py's --api-key defaults to it
SERVER = [".venv/bin/python", "serve/server.py", "--engine", "strata"]  # run from the engine's folder


def launch_server(ctx: Ctx, identity: Identity, *, folder: Path, config: Path, log: Path, install_hint: str) -> None:
    """`key=$(api_key); ( cd <folder> || die "missing <folder> (run --install <install_hint>)"; STRATA_API_KEY=$key
    native_launch <pid file> <log> .venv/bin/python serve/server.py --engine strata --config <config> --host $BIND
    --port $PORT )`: the key read first, then the server started detached in `folder` with the native servers'
    environment (scrub_env, which keeps STRATA_*) and the key in it, never in its argv. A missing folder gives the
    error line without bash's own `cd:` line before it (listed: differences.toml, launch-folder-cd-message)."""
    settings = ctx.settings
    key = ApiKey(ctx).env(KEY_VARIABLE)
    if not ctx.files.is_dir(folder):
        raise SparkLlmError(f"missing {folder} (run --install {install_hint})")
    argv = [*SERVER, "--config", str(config), "--host", settings.bind, "--port", settings.port]
    NativeServer(ctx, identity).launch(argv, env=native_env(settings.env, **key), log=log, cwd=folder)


class RunConfigScript:
    """An engine's run config writer: its own interpreter `python` runs `script` (the oracle's here-document, fed on
    stdin as `python -B - <mode> <config> <args>...`) from `folder`, in `write` mode before a real start and in
    `preview` mode for a dry run. `label` names the engine (PolyStrata, Strata) in the error of a failed write and in a
    dry run's lines, `engine` the engine program it runs (Strata, DeepSeek)."""

    def __init__(self, ctx: Ctx, *, python: Path, folder: Path, script: str, label: str, engine: str) -> None:
        self._ctx = ctx
        self.python = python
        self.folder = folder
        self.script = script
        self.label = label
        self.engine = engine

    def argv(self, mode: str, config: str, args: Sequence[str]) -> list[str]:
        return [str(self.python), "-B", "-", mode, config, *args]

    def write(self, model: str, config: Path, args: Sequence[str]) -> None:
        """`<x>_json write <model> <config> >&2 || die "could not write the <label> run config of <model>"`: the
        interpreter writes `config`, and what it says, on stdout or stderr, goes to stderr as it says it (a run with
        `stdout_to_stderr`: engine map G8; checkpoint 4, F9). It changes the machine, so it is a run: a dry run would
        only print its line (no start calls it then: prepare is a real run's step). A folder that is not there fails as
        `( cd <folder> && ... )` does: the shell's line on stderr, nothing run, then the error."""
        ctx = self._ctx
        try:
            status = ctx.cmd.run(self.argv("write", str(config), args), cwd=self.folder, input=self.script,
                                 stdout_to_stderr=True, check=False)  # fmt: skip
        except OSError as error:  # the run's folder is not there: raised before the program starts
            ctx.console.warn(f"cd: {self.folder}: {error.strerror or error}")
            status = 1
        if status != 0:
            raise SparkLlmError(f"could not write the {self.label} run config of {model}")

    def preview(self, args: Sequence[str], *, config: Path, installed: bool, installed_under: Path) -> None:
        """A dry run's run config: when the interpreter and the engine are `installed`, say `(dry run: the run config
        it would write to <config>:)` and run `<x>_json preview <model> -`, which prints it and writes nothing; else
        say `(dry run: no run config to show: <label> or its <engine> engine is not installed under
        <installed_under>)`. The preview runs under the oracle's set -e, so a failure (the interpreter's own message
        already on stderr) ends the run with the interpreter's status and no `error:` line of the package's
        (CommandFailed, shown; engine map G13)."""
        console = self._ctx.console
        if not installed:
            missing = f"{self.label} or its {self.engine} engine is not installed under {installed_under}"
            console.say(f"(dry run: no run config to show: {missing})")
            return
        console.say(f"(dry run: the run config it would write to {config}:)")
        argv = self.argv("preview", "-", args)
        result = self._ctx.cmd.query(argv, cwd=self.folder, input=self.script, show_stdout=True, show_stderr=True)
        if result.returncode != 0:
            raise CommandFailed(argv, result.returncode, "", shown=True)


def stamp_says(files: Files, stamp: Path, want: str) -> bool:
    """`[ "$(cat <stamp> 2>/dev/null)" = "$(<want>)" ]`: the stamp's text and `want`, each without its trailing
    newlines, are the same; a stamp that is not there or cannot be read (a folder) says "" (cat fails)."""
    try:
        text = files.read_bytes(stamp).decode("utf-8", "surrogateescape")
    except OSError:
        text = ""
    return text.rstrip("\n") == want.rstrip("\n")


def write_stamp(files: Files, stamp: Path, want: str) -> None:
    """`<want> > <stamp>` as echo writes it: the text and a newline, written last, once the pack is made."""
    files.write_text(stamp, want.rstrip("\n") + "\n")


def read_json(files: Files, path: Path) -> object:
    """The JSON file `path` as the oracle's python3 reads it (`json.load(open(path))`, `json.loads(path.read_text())`):
    its bytes decoded as strict UTF-8 (the codec python3 opens text with on the Spark, under its UTF-8 locale and in
    Python's UTF-8 mode under C), then parsed. So a byte-order mark, UTF-16 or bytes that are not UTF-8 fail as they
    fail there (review of Task 19, F5); `json.loads` of the bytes would sniff the encoding and take them. Raises
    OSError when the file cannot be read and ValueError (UnicodeDecodeError, JSONDecodeError) when it is not such
    JSON."""
    return json.loads(files.read_bytes(path).decode("utf-8"))


def printed(text: str) -> str:
    """What `$(python3 ... print(text))` gives the oracle (ps_engine_version, st_cfg_get): "" when the text holds
    what UTF-8 cannot encode (a lone surrogate from a JSON escape: print fails, nothing is printed, and the oracle's
    `2>/dev/null || true` hides why), else the text without NUL characters (bash drops them) and without its trailing
    newlines. Where the oracle's python3 runs in Python's UTF-8 mode it prints a lone U+DC80-U+DCFF as its byte, and
    bash warns on stderr of a dropped NUL; this does neither (listed: differences.toml, printed-json-value-edges)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return ""
    return text.replace("\x00", "").rstrip("\n")
