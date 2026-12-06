"""The speed benchmark: `spark-llm speed [CASES]` and `spark-llm parity`, the oracle's `--speed [cases]` and `--parity`
(spark-llm.sh thinking_off 1651, speed 1653-1675).

What it measures is speedtest.py's, which sits beside this file, the oracle's byte for byte: its prompts, its streaming
client, its arithmetic and its reasoning rule (design, Anti-goals). It runs as the oracle runs it, `python3
speedtest.py ...` with the oracle's arguments, on the first python3 on PATH outside the package's own environment
(core.pythons: speedtest.py builds its prompts from that interpreter's standard library), against the server .active
names, with the thinking switch of the model it serves (its model file's thinking_off). It holds the benchmark lock
from the moment .active names a server: the state folder is there then, and a start cannot replace that server while
it is measured (new: the oracle has no lock; differences.toml, bench-lock)."""

import os
import re
from collections.abc import Sequence
from pathlib import Path

from spark_llm.benchmarks import Benchmark
from spark_llm.core.downloads import make_dirs
from spark_llm.core.pythons import system_path
from spark_llm.core.serving import probe_host
from spark_llm.core.state import ActiveState
from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed, SparkLlmError
from spark_llm.ports import has_content
from spark_llm.schema import compact_json

PLUGIN = Path(__file__)
SCRIPT = PLUGIN.parent / "speedtest.py"  # the package's byte copy of the oracle's
DEFAULT_CASES = "short,4k,16k,32k"  # ${2:-short,4k,16k,32k}
STAMP_FORMAT = "%Y%m%d-%H%M%S"  # $(date +%Y%m%d-%H%M%S), from the clock (differences.toml, clock-not-date)
# What `[ "$n" -gt 0 ]` takes as a number (bash's legal_number): white space before it (C's isspace), a sign, decimal
# digits, then spaces and tabs only, in a 64-bit signed integer.
_BASH_INTEGER = re.compile(r"[ \t\n\v\f\r]*([+-]?[0-9]+)[ \t]*")
_INT64 = range(-(2**63), 2**63)


def bash_integer(text: str) -> int | None:
    """`text` as bash's test reads an integer operand, or None where test says `integer expression expected`."""
    match = _BASH_INTEGER.fullmatch(text)
    if match is None:
        return None
    value = int(match.group(1))
    return value if value in _INT64 else None


class Speed(Benchmark):
    """speedtest.py against the running server: the cases (and the needle when SPEED_NEEDLE asks for one), or the
    parity prompts."""

    def run(self, args: Sequence[str]) -> Path:
        """speed: `args` is `["speed"]`, `["speed", CASES]` or `["parity"]`. Holding the lock once .active names a
        server, it reads .active (read_active's refusals), takes the results' name `<state folder>/speed/<model>-
        <engine>-<time>` and the engine config .active.json holds, makes the state folders, then runs speedtest.py:
        the cases (`--cases`, `--runs SPEED_RUNS`) and, when SPEED_NEEDLE is above 0, the needle; or the parity
        prompts. Then `Results: <name>*.json`, except under --dry-run. Returns the results' name (each file is it
        plus `.json`, `-needle.json` or `-parity.json`)."""
        mode, cases = self._mode(args)
        ctx = self.ctx
        if has_content(ctx.files, ctx.paths.active):  # a server to measure, so the state folder is there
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
        if not ctx.settings.dry_run:
            ctx.console.say(f"Results: {out}*.json")
        return out

    def summarize(self, path: Path) -> None:
        """speedtest.py's markdown table (`--table`) of the result files in the folder `path` (its `*.json`), printed
        as speedtest.py prints it. It only reads, so it runs under --dry-run too."""
        found = self.ctx.files.glob(path, "*.json")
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
