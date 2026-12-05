"""What PolyStrata and Strata share (engine map S4, S5, S6): Strata's `serve/server.py`, which both start with the key
in its environment (spark-llm.sh ps_start 537-541, st_start 771-776); the run config the engine's own interpreter
writes before a start or prints for a dry run, from a here-document of the engine's (ps_strata_json 436-479 with
ps_strata_config 490-495 and ps_start 531-533; st_json 724-748 with st_config 749-753 and st_start 766-768); and the
stamp a pack carries (ps_pack_want, ps_pack_ok 374-375 and 412; st_pack_want, st_pack_ok 694-695 and 712).

Core holds no engine's value: the folders, the interpreter, the script, the label and the wanted stamp are each
engine's own, passed in."""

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
    environment (scrub_env, which keeps STRATA_*) and the key in it, never in its argv."""
    settings = ctx.settings
    key = ApiKey(ctx).env(KEY_VARIABLE)
    if not ctx.files.is_dir(folder):
        raise SparkLlmError(f"missing {folder} (run --install {install_hint})")
    argv = [*SERVER, "--config", str(config), "--host", settings.bind, "--port", settings.port]
    NativeServer(ctx, identity).launch(argv, env=native_env(settings.env, **key), log=log, cwd=folder)


class RunConfigScript:
    """An engine's run config writer: its own interpreter `python` runs `script` (the oracle's here-document, fed on
    stdin as `python -B - <mode> <config> <args>...`) from `folder`, in `write` mode before a real start and in
    `preview` mode for a dry run. `label` names the engine in the error of a failed write."""

    def __init__(self, ctx: Ctx, *, python: Path, folder: Path, script: str, label: str) -> None:
        self._ctx = ctx
        self.python = python
        self.folder = folder
        self.script = script
        self.label = label

    def argv(self, mode: str, config: str, args: Sequence[str]) -> list[str]:
        return [str(self.python), "-B", "-", mode, config, *args]

    def write(self, model: str, config: Path, args: Sequence[str]) -> None:
        """`<x>_json write <model> <config> >&2 || die "could not write the <label> run config of <model>"`: the
        interpreter writes `config`, and what it says goes to stderr. Its stderr goes there as it writes it; the
        Commands port has no `>&2` for a program's stdout, so that is shown after it ends, as a line on stderr (the
        interpreter prints nothing on stdout in write mode; engine map G8)."""
        ctx = self._ctx
        result = ctx.cmd.query(self.argv("write", str(config), args), cwd=self.folder, input=self.script,
                               show_stderr=True)  # fmt: skip
        if result.stdout:
            ctx.console.warn(result.stdout.removesuffix("\n"))
        if result.returncode != 0:
            raise SparkLlmError(f"could not write the {self.label} run config of {model}")

    def preview(self, args: Sequence[str]) -> None:
        """`<x>_json preview <model> -`: the run config printed, nothing written. It runs under the oracle's set -e,
        so a failure (the interpreter's own message already on stderr) ends the run with the interpreter's status and
        no `error:` line of the package's (CommandFailed, shown; engine map G13)."""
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
