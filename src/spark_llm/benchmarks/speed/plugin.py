"""The speed benchmark: `spark-llm speed [CASES]` and `spark-llm parity`, the oracle's `--speed [cases]` and `--parity`
(spark-llm.sh thinking_off 1651, speed 1653-1675).

What it measures is speedtest.py's, which sits beside this file, the oracle's byte for byte: its prompts, its streaming
client, its arithmetic and its reasoning rule, so the numbers are the oracle's to compare. It runs as the oracle
runs it, `python3 speedtest.py ...` with the oracle's arguments, on the first python3 on PATH outside the package's
own environment (core.pythons: speedtest.py builds its prompts from that interpreter's standard library), against the
server .active names, with the thinking switch of the model it serves (its model file's thinking_off). It holds the
benchmark lock whenever the state folder is there, from before .active is read: the one read of .active is under the
lock, so a start cannot replace that server between it and the measurement, and the lock never makes the folder (new:
the oracle has no lock; differences.toml, bench-lock, which also covers the lock file of a run that then finds no
model)."""

import os
from collections.abc import Sequence
from pathlib import Path

from spark_llm.benchmarks import Benchmark, Subcommands
from spark_llm.benchmarks._shared import STAMP_FORMAT
from spark_llm.core.downloads import make_dirs
from spark_llm.core.pythons import system_path
from spark_llm.core.serving import probe_host
from spark_llm.core.shellwords import bash_integer
from spark_llm.core.state import ActiveState
from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.ports import has_content
from spark_llm.schema import compact_json

PLUGIN = Path(__file__)
SCRIPT = PLUGIN.parent / "speedtest.py"  # the package's byte copy of the oracle's
DEFAULT_CASES = "short,4k,16k,32k"  # ${2:-short,4k,16k,32k}
RESULT_SUFFIXES = (".json", "-needle.json", "-parity.json")  # the files a run writes, after its results' name


class Speed(Benchmark):
    """speedtest.py against the running server: the cases (and the needle when SPEED_NEEDLE asks for one), or the
    parity prompts."""

    @classmethod
    def add_commands(cls, commands: Subcommands) -> None:
        """`spark-llm speed [CASES]` and `spark-llm parity`, each under the lock, which the run takes once a server is
        there to measure."""
        speed = commands.add_parser("speed", help="tokens per second of the running model (prefill and decode)")
        speed.add_argument(
            "cases",
            metavar="CASES",
            nargs="?",
            help="comma-separated, from short,4k,16k,32k,64k,128k,agentic (default short,4k,16k,32k)",
        )
        speed.set_defaults(
            step=cls.step(lambda found, args: found.run(["speed"] if args.cases is None else ["speed", args.cases]))
        )
        commands.add_parser(
            "parity", help="greedy answers to fixed prompts, to compare two engines on one model"
        ).set_defaults(step=cls.step(lambda found, _args: found.run(["parity"])))

    def run(self, args: Sequence[str]) -> Path | None:
        """speed: `args` is `["speed"]`, `["speed", CASES]` or `["parity"]`. Holding the lock when the state folder
        is there, it reads .active (read_active's refusals), takes the results' name `<state folder>/speed/<model>-
        <engine>-<time>` and the engine config .active.json holds, makes the state folders, then runs speedtest.py:
        the cases (`--cases`, `--runs SPEED_RUNS`) and, when SPEED_NEEDLE is above 0, the needle; or the parity
        prompts. Then `Results: <name>*.json`, except under --dry-run. Returns the results' name (each file is it
        plus `.json`, `-needle.json` or `-parity.json`), which `summarize` takes; None under --dry-run."""
        mode, cases = self._mode(args)
        ctx = self.ctx
        if ctx.files.is_dir(ctx.paths.home):  # decided on the folder, not on .active: its one read is under the lock
            self.take_lock()
        active = ActiveState(ctx).read()
        model, engine = active.model, active.engine
        url = f"http://{probe_host(active.bind)}:{ctx.settings.port}/v1"
        out = ctx.paths.speed / f"{model}-{engine}-{ctx.clock.now().strftime(STAMP_FORMAT)}"
        meta = self._meta()
        thinking_off = compact_json(ctx.registry.models[model].thinking_off)
        if not ctx.files.is_file(SCRIPT):
            raise SparkLlmError(f"speedtest.py is missing beside {PLUGIN}")
        common = [
            "--base-url", url, "--key-file", str(ctx.paths.key_file), "--model", active.build.served,
            "--label", f"{model}-{engine}", "--extra-body", thinking_off, "--meta", meta,
        ]  # fmt: skip
        make_dirs(ctx)
        if mode == "parity":
            self._speedtest([*common, "--parity", "--out", f"{out}-parity.json"])
        else:
            runs = self.setting("SPEED_RUNS")
            self._speedtest([*common, "--cases", cases or DEFAULT_CASES, "--runs", runs, "--out", f"{out}.json"])
            needle = self.setting("SPEED_NEEDLE")
            if self._above_zero(needle):
                self._speedtest([*common, "--needle", needle, "--out", f"{out}-needle.json"])
        if ctx.settings.dry_run:
            return None
        ctx.console.say(f"Results: {out}*.json")
        return out

    def summarize(self, path: Path) -> None:
        """speedtest.py's markdown table (`--table`) of result files, printed as speedtest.py prints it: those of the
        folder `path` (its `*.json`), or those of the run whose results' name `path` is (what `run` returned:
        `<name>.json`, `<name>-needle.json`, `<name>-parity.json`). It only reads, so it runs under --dry-run too."""
        files = self.ctx.files
        if files.is_dir(path):
            found = files.glob(path, "*.json")
        else:
            names = {f"{path.name}{suffix}" for suffix in RESULT_SUFFIXES}
            found = [file for file in files.glob(path.parent, "*.json") if file.name in names]
        if not found:
            raise SparkLlmError(f"no speed results (*.json) in {path}")
        argv = ["python3", str(SCRIPT), "--table", *(str(file) for file in found)]
        result = self.ctx.cmd.query(argv, env=self._env(), show_stdout=True, show_stderr=True)
        if result.returncode != 0:
            raise CommandFailed(argv, result.returncode, "", shown=True)

    def _mode(self, args: Sequence[str]) -> tuple[str, str | None]:
        """The mode `args` names (speed, with its cases or None, or parity): the command line's own words."""
        match list(args):
            case ["speed"]:
                return "speed", None
            case ["speed", cases]:
                return "speed", cases
            case ["parity"]:
                return "parity", None
            case _:
                raise SparkLlmError(f"internal: the speed benchmark runs speed [CASES] or parity, not {list(args)!r}")

    def _meta(self) -> str:
        """`if [ -s "$ACTIVE_META" ]; then meta=$(<"$ACTIVE_META"); fi` (else `{}`): the file's text, its trailing
        newlines dropped, a NUL byte dropped as bash drops it (bash also warns of it on stderr: differences.toml,
        speed-edges), any other byte kept as it is for the argv."""
        files, path = self.ctx.files, self.ctx.paths.active_meta
        if not has_content(files, path):
            return "{}"
        return os.fsdecode(files.read_bytes(path).replace(b"\0", b"").rstrip(b"\n"))

    def _above_zero(self, value: str) -> bool:
        """`[ "$value" -gt 0 ]`: bash's comparison; a value that is not bash's integer is bash's complaint on stderr
        (without its `<script>: line <n>: ` prefix: differences.toml, speed-edges) and false."""
        number = bash_integer(value)
        if number is None:
            self.ctx.console.warn(f"[: {value}: integer expression expected")
            return False
        return number > 0

    def _speedtest(self, args: list[str]) -> None:
        """`run python3 speedtest.py <args>`: printed under --dry-run; a failure ends the run with its status."""
        self.ctx.cmd.run(["python3", str(SCRIPT), *args], env=self._env())

    def _env(self) -> Environment:
        """speedtest.py's environment: the run's own, PATH less the package's own bin folder (core.pythons, as for the
        key proxy: python3 is then the one the Bash script runs, never the package's), and the lock's holder."""
        path = system_path(self.ctx)
        moved = {} if path is None else {"PATH": path}
        return Environment.inherit(self.ctx.settings.env).with_(**moved, **self.held_env())


BENCHMARK = Speed
