"""The Aider Polyglot benchmark: `spark-llm aider setup | run [N] | toolchains | stats [DIR]`, aider-polyglot.sh's
--setup, --run [N], --toolchains and --stats [DIR], every function of it: checkout (65-73), setup (75-87), meta
(89-91), model_settings (93-133, settings.py), load_subset (136-158), host_ip (161-169), run_dir (172-187), bench
(189-197), count_results (199), run (201-259), report (261-269), toolchains (271-294) and its argument parser (296-306).

What it measures is the oracle's: Aider's harness and the exercises at their pinned commits (benchmark.toml), run in
the image built from that checkout with the 12 GB cap of Aider's docker.sh, two tries, the `diff` edit format, one
exercise at a time, the model's own sampling and thinking switches (its model file's `aider` table), and the fixed
subset aider-subset-60.txt (the oracle's file, kept under its name: each run records it with its SHA-256 and is
continued only with the same settings). The messages, the run folder and its files (run.json, model-settings.yml,
benchmark.log, elapsed_s, stats.txt, total_time.txt, .done) are the oracle's, so either tool continues and reports
the other's runs.

Its printed lines are the oracle's own (`==>` in blue, `error:` in red: aider-polyglot.sh's say and die, not
spark-llm.sh's). Where the oracle names itself ($0: `run $0 --setup first`, `here or beside $0`), the package names its
checkout's aider-polyglot.sh (the wrapper) when it runs from a checkout that has one, the same text as the oracle's
called by that path, else its own command (differences.toml, aider-script-name). For a model without Aider settings
the oracle names its own function (`add them to model_settings in $0`), which the wrapper does not have: the package
names the model file's table (differences.toml, aider-model-settings-message).

Setup, run and the toolchain check hold the benchmark lock (new: differences.toml, bench-lock), taken no earlier than
the oracle first makes the state folder: setup once it made aider-bench/, the run before .active is read when the
state folder is there, the toolchain check once it made its run folder. Every program they run with the run's own
environment gets the lock's holder (SPARK_LLM_LOCK_HELD), the benchmark container's docker too. The stats only report:
no lock."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

from spark_llm.benchmarks import Benchmark, Subcommands
from spark_llm.benchmarks._shared import CHECKOUT, MODELS_TIMEOUT_S, STAMP_FORMAT, append, checkout_script
from spark_llm.benchmarks.aider.settings import Refused, check_run_settings, model_settings
from spark_llm.core.checkouts import checkout_head
from spark_llm.core.containers import Containers
from spark_llm.core.serving import answered, lan_address
from spark_llm.core.shellwords import lines, traceback_last_line, words
from spark_llm.environment import Environment
from spark_llm.errors import Reported
from spark_llm.ports import Quiet, collation_key, has_content

HERE = Path(__file__).parent
SUBSET = HERE / "aider-subset-60.txt"  # the package's copy of the oracle's subset, same name and bytes
# The checkout's aider-polyglot.sh when the package runs from a checkout: the oracle's $0 and SCRIPT_DIR, beside which
# AIDER_SUBSET is looked for.
SCRIPT = CHECKOUT / "aider-polyglot.sh"
# Where a model's Aider settings are added, as the refusal for a model without them says it (the oracle: `model_settings
# in $0`, a function of its own)
MODEL_SETTINGS_WHERE = "its model file's [models.aider] table"
SAY = "\033[1;34m==>\033[0m "  # aider-polyglot.sh's say
ERROR = "\033[1;31merror:\033[0m "  # and its die, on stderr, status 1
WORK = "aider-bench"  # WORK="$BASE/aider-bench": the Aider checkout (mounted at /aider) and the exercises
BUILD_LOG = "aider-image-build.log"
MODEL_SETTINGS = "model-settings.yml"
NEW_MODEL_SETTINGS = f".{MODEL_SETTINGS}.new"  # written whole in the run folder, then renamed over MODEL_SETTINGS
RESULTS = ".aider.results.json"
STARTED_FORMAT = "%Y-%m-%dT%H:%M:%S%z"  # run.json's time.strftime(...)
ALL_EXERCISES = 225
BENCH = 'rc=0; ./benchmark/benchmark.py "$@" || rc=$?; chown -R "$HOST_UID:$HOST_GID" /out; exit $rc'
# What the run shows of Aider's output as it comes: its running totals after every exercise (grep -a -E, line 252)
PROGRESS = re.compile(rb"^(  pass_rate|  percent_cases|  completed_tests|fnames:|Copying)")
# What report shows of Aider's stats (grep -a -E, line 266), and what the toolchain check shows of its log (293)
STATS_LINES = (
    r"^\s*(test_cases|completed_tests|model|edit_format|pass_rate_[0-9]|percent_cases_well_formed|error_outputs|"
    r"num_malformed_responses|user_asks|exhausted_context_windows|test_timeouts|seconds_per_case|prompt_tokens|"
    r"completion_tokens):"
)
TOOLCHAIN_ERRORS = r"command not found|exec format error|FileNotFoundError|Traceback \(most recent"
TOOLCHAIN_EXERCISES = (
    "cpp/exercises/practice/clock,go/exercises/practice/wordy,java/exercises/practice/house,"
    "javascript/exercises/practice/triangle,python/exercises/practice/phone-number,rust/exercises/practice/acronym"
)
SUM = "{s += $1} END {print s + 0}"  # the total wall time over every session (elapsed_s)
_COUNT = re.compile(r"[1-9][0-9]*")  # [[ "$n" =~ ^[1-9][0-9]*$ ]]
_TOTAL = re.compile(r"-?[1-9][0-9]*|0")  # what awk prints for a whole sum, as bash's arithmetic reads it
_SPACE = " \t\n\v\f\r"  # [[:space:]] (sed in load_subset; tr -d in the key's read)
_BLOCK = re.compile(r"```\n(.*?)\n```", re.S)  # a fenced block of a chat history (the toolchain check's tail)


def _toward_zero(dividend: int, divisor: int) -> tuple[int, int]:
    """bash's `/` and `%`: the quotient rounded toward zero, the remainder with the dividend's sign."""
    quotient = abs(dividend) // divisor * (-1 if dividend < 0 else 1)
    return quotient, dividend - quotient * divisor


@dataclass(frozen=True)
class Subset:
    """A subset file as load_subset leaves it: the file as found (`$f`), and its exercise paths."""

    path: str
    exercises: list[str]

    @property
    def name(self) -> str:
        """`$(basename "$f")`: what run.json records as the subset."""
        return self.path.rstrip("/").rsplit("/", 1)[-1] or "/"

    @property
    def sha256(self) -> str:
        """`$(printf '%s\\n' "${SUBSET[@]}" | sha256sum | cut -c1-64)`."""
        text = "".join(f"{exercise}\n" for exercise in self.exercises)
        return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


class Aider(Benchmark):
    """Aider's checkout and exercises in the state folder, its runs against the server .active.json names, the
    toolchain check, and the reports."""

    @classmethod
    def add_commands(cls, commands: Subcommands) -> None:
        """`spark-llm aider setup | run [N] | toolchains | stats [DIR]`: setup, run and the toolchain check under the
        lock (each takes it once the state folder is there); the stats report a run, as Cybench's summary: no lock
        (aider-polyglot.sh's `--stats` with an empty DIR is the latest run)."""
        aider = commands.add_parser("aider", help="Aider's Polyglot coding benchmark on the running model")
        steps = aider.add_subparsers(dest="action", metavar="ACTION", required=True)
        steps.add_parser(
            "setup", help="clone Aider and the exercises at their pinned commits, build the benchmark image"
        ).set_defaults(step=cls.step(lambda found, _args: found.setup()))
        run = steps.add_parser(
            "run", help="run on the running model: all 225 exercises, or N of them (Aider picks them at random)"
        )
        run.add_argument("n", metavar="N", nargs="?")
        run.set_defaults(step=cls.step(lambda found, args: found.run([args.n] if args.n else [])))
        steps.add_parser(
            "toolchains", help="run every language's tests once without a model (the image works on this CPU)"
        ).set_defaults(step=cls.step(lambda found, _args: found.toolchains()))
        stats = steps.add_parser("stats", help="Aider's report of a run (default: the latest one)")
        stats.add_argument("folder", metavar="DIR", nargs="?")
        stats.set_defaults(step=cls.step(lambda found, args: found.stats(args.folder or ""), locked=False))

    @property
    def work(self) -> Path:
        return self.ctx.paths.home / WORK

    @property
    def aider_dir(self) -> Path:
        return self.work / "aider"

    @property
    def exercises(self) -> Path:
        return self.work / "polyglot-benchmark"

    @property
    def image(self) -> str:
        """IMAGE: `<images.bench_repo>:<the first 12 characters of pins.aider_ref>` (aider-polyglot.sh 56), derived
        from the one pin, so a bumped aider_ref builds the image of its own harness."""
        return f"{self.spec.images['bench_repo']}:{self.spec.pins['aider_ref'][:12]}"

    # ---------------------------------------------------------------- what the oracle prints

    def _say(self, text: str) -> None:
        self.ctx.console.info(SAY + text)

    def _die(self, text: str) -> NoReturn:
        """die: the message on stderr, status 1."""
        self.ctx.console.warn(ERROR + text)
        raise Reported(text)

    def _python_failed(self, error: BaseException) -> NoReturn:
        """Where one of the oracle's python3 programs dies with a traceback (set -e then ends the run, status 1): the
        traceback's last line (differences.toml, aider-edges)."""
        line = traceback_last_line(error)
        self.ctx.console.warn(line)
        raise Reported(line)

    def _checkout_script(self) -> str | None:
        """The checkout's aider-polyglot.sh, the oracle's $0, when the package runs from a checkout that has one."""
        found = checkout_script(self.ctx.files, SCRIPT.name)
        return None if found is None else str(found)

    def _setup_command(self) -> str:
        script = self._checkout_script()
        return f"{script} --setup" if script else "spark-llm aider setup"

    def _where(self, text: str) -> Path | None:
        """A path the oracle takes as written (AIDER_SUBSET, the stats' DIR), as the Files port reads it: a relative
        one in the run's folder (None when that is gone)."""
        if text.startswith("/"):
            return Path(text)
        folder = self.ctx.settings.folder()
        return None if folder is None else folder / text

    # ---------------------------------------------------------------- setup

    def setup(self) -> None:
        """setup: Docker must be there (`docker is not installed`); then, holding the lock once aider-bench/ is made,
        Aider and the exercises each at its pinned commit (checkout), and the benchmark image, unless Docker holds it,
        built from Aider's benchmark/Dockerfile in its checkout, the build's output in logs/aider-image-build.log (a
        failure shows its last 25 lines). Under --dry-run the checkouts' and the build's `+ ` lines, no check."""
        ctx = self.ctx
        if ctx.cmd.which("docker") is None:
            self._die("docker is not installed")
        ctx.files.mkdir(self.work)
        self.take_lock()  # the state folder is there now
        pins = self.spec.pins
        self._say(f"Aider at {pins['aider_ref']}")
        self._checkout(pins["aider_repo"], pins["aider_ref"], self.aider_dir)
        self._say(f"Polyglot exercises at {pins['polyglot_ref']}")
        self._checkout(pins["polyglot_repo"], pins["polyglot_ref"], self.exercises)
        if Containers(ctx).image_present(self.image):
            self._say(f"Image {self.image} already built")
            return
        self._say(f"Building {self.image} from Aider's benchmark/Dockerfile (10-20 minutes)")
        ctx.files.mkdir(ctx.paths.logs)
        log = ctx.paths.logs / BUILD_LOG
        build = ["docker", "build", "--file", "benchmark/Dockerfile", "-t", self.image, "."]
        if ctx.settings.dry_run:  # `( cd "$AIDER_DIR" && docker build ... )`: the line shows its folder (Commands.run)
            ctx.cmd.run(["env", "-C", str(self.aider_dir), *build], log=log)
            return
        if ctx.cmd.run(build, cwd=self.aider_dir, log=log, check=False) != 0:
            ctx.cmd.query(["tail", "-25", str(log)], show_stdout=True, show_stderr=True)
            self._die(f"image build failed: see {log}")
        found = ctx.cmd.query(["docker", "image", "inspect", "-f", "{{.Id}}", self.image], show_stderr=True)
        self._say(f"Image built ({'\n'.join(line[:19] for line in lines(found.stdout)).rstrip('\n')})")

    def _checkout(self, repo: str, ref: str, folder: Path) -> None:
        """checkout: a clone at exactly `ref`: cloned when there is no `<folder>/.git`, then, unless it is at `ref`,
        that commit fetched (or, when it cannot be fetched alone, everything) and checked out over any change; then it
        must be at `ref` and hold no local change (the pinned code runs as is). Each git failure ends the run with its
        status, the first fetch's excepted (its message dropped). Under --dry-run a clone it would make is not there
        to ask its head (git would only complain that the folder is missing): its fetch and checkout are shown."""
        ctx = self.ctx
        where = str(folder)
        cloned = ctx.files.is_dir(folder / ".git")
        if not cloned:
            ctx.cmd.run(["git", "clone", "-q", repo, where])
        if (ctx.settings.dry_run and not cloned) or checkout_head(ctx, folder, show_stderr=True) != ref:
            if ctx.cmd.run(["git", "-C", where, "fetch", "-q", "origin", ref], quiet=Quiet.STDERR, check=False) != 0:
                ctx.cmd.run(["git", "-C", where, "fetch", "-q", "origin"])
            ctx.cmd.run(["git", "-C", where, "-c", "advice.detachedHead=false", "checkout", "-q", "--force", ref])
        if ctx.settings.dry_run:
            return  # nothing was cloned, fetched or checked out to look at
        if checkout_head(ctx, folder, show_stderr=True) != ref:
            self._die(f"{folder} is not at {ref}")
        if ctx.cmd.query(["git", "-C", where, "status", "--porcelain"], show_stderr=True).stdout.rstrip("\n"):
            self._die(f"{folder} has local changes; the pinned code must run as is")

    # ---------------------------------------------------------------- run

    def run(self, args: Sequence[str]) -> Path | None:
        """run: `args` is `[]` or `[N]` (an empty N is every exercise). Holding the lock when the state folder is
        there: a model must be running (.active and .active.json), the image built and the exercises checked out, N a
        whole number; .active.json names the model, engine and served name, and its bind gives the address the
        container reaches the server by (host_ip), where it must answer. Then the exercises (a subset file, keywords,
        languages, a random N), the model settings (settings.py, which checks the run's settings), the run folder
        (run_dir: the latest unfinished one with the same served name and settings, or a new one) with its model
        settings and, once, its run.json; then the benchmark container (bench), its output appended to the run's
        benchmark.log with Aider's running totals shown as they come, its time added to elapsed_s, and the report. A
        failed benchmark ends the run after the report; a complete run is marked done. Returns the run folder, as
        `summarize` takes it; None under --dry-run, which shows the container's command and changes nothing."""
        ctx = self.ctx
        files, paths = ctx.files, ctx.paths
        n = args[0] if args else ""
        if files.is_dir(paths.home):  # decided on the folder: the lock never makes it; .active is read under it
            self.take_lock()
        if not (has_content(files, paths.active) and has_content(files, paths.active_meta)):
            self._die("no model is running: start one with spark-llm.sh --start")
        if not (Containers(ctx).image_present(self.image) and files.is_dir(self.exercises / ".git")):
            self._die(f"run {self._setup_command()} first")
        if n and _COUNT.fullmatch(n) is None:
            self._die(f"--run takes a number of exercises, not '{n}'")
        meta = self._active_meta()
        model, engine, served = (self._meta(meta, key) for key in ("model", "engine", "served"))
        if not (model and engine and served):
            self._die(f"{paths.active_meta} does not name the model, engine and served name")
        url = f"http://{self._host_ip(meta)}:{ctx.settings.port}/v1"
        try:
            key = self._key()
        except OSError as error:  # bash's redirection error (`< "$KEYFILE"`), set -e: differences.toml, aider-edges
            message = f"{paths.key_file}: {error.strerror or error}"
            ctx.console.warn(message)
            raise Reported(message) from None
        if not answered(ctx.http.get(f"{url}/models", key=key, timeout=MODELS_TIMEOUT_S)):
            self._die(f"the model server does not answer at {url}")
        keywords, languages = self.setting("AIDER_KEYWORDS"), self.setting("AIDER_LANGUAGES")
        expected, selection, subset = ALL_EXERCISES, [], None
        if chosen := self.setting("AIDER_SUBSET"):  # a subset excludes the other ways of choosing
            if keywords or languages or n:
                self._die("AIDER_SUBSET already chooses the exercises: drop AIDER_KEYWORDS, AIDER_LANGUAGES and N")
            subset = self.load_subset(chosen)
            expected = len(subset.exercises)
            selection += ["--keywords", ",".join(subset.exercises)]
        selection += ["--keywords", keywords] if keywords else []
        selection += ["--languages", languages] if languages else []
        selection += ["--num-tests", n] if n else []
        thinking, effort = self.setting("AIDER_THINKING"), self.setting("AIDER_EFFORT")
        max_tokens, edit_format = self.setting("AIDER_MAX_TOKENS"), self.setting("AIDER_EDIT_FORMAT")
        tries, threads = self.setting("AIDER_TRIES"), self.setting("AIDER_THREADS")
        try:
            check_run_settings(thinking=thinking, effort=effort, max_tokens=max_tokens)
            found = ctx.registry.models.get(model)
            # where the settings live, run from a checkout or not: its aider-polyglot.sh is a wrapper with no
            # model_settings (differences.toml, aider-model-settings-message)
            text = model_settings(
                None if found is None else found.aider, model, served, thinking=thinking, effort=effort,
                max_tokens=max_tokens, edit_format=edit_format, where=MODEL_SETTINGS_WHERE,
            )  # fmt: skip
        except Refused as refused:
            self._die(str(refused))
        try:  # the oracle's SETTINGS: its python3 reads AIDER_TRIES with int(), as given
            settings = {
                "thinking": thinking, "reasoning_effort": effort or None, "max_tokens": int(max_tokens),
                "edit_format": edit_format, "tries": int(tries), "subset": subset.name if subset else None,
                "subset_sha256": subset.sha256 if subset else None, "keywords": keywords or None,
                "languages": languages or None, "num_tests": int(n) if n else None,
            }  # fmt: skip
        except ValueError as error:
            self._python_failed(error)
        settings = dict(sorted(settings.items()))
        folder = self.run_dir(model, engine, served, settings)
        files.mkdir(folder)
        self._put_model_settings(folder, text)
        if not has_content(files, folder / "run.json"):  # what this run is, recorded once
            record = {
                "model": model, "engine": engine, "served": served, "aider_ref": self.spec.pins["aider_ref"],
                "polyglot_ref": self.spec.pins["polyglot_ref"], "settings": settings,
                "started": ctx.clock.now().strftime(STARTED_FORMAT), "server": meta,
            }  # fmt: skip
            files.write_text(folder / "run.json", json.dumps(record, indent=1))
        bench = [
            "--model", f"openai/{served}", "--edit-format", edit_format, "--threads", threads, "--tries", tries,
            "--read-model-settings", f"/out/{MODEL_SETTINGS}", "--exercises-dir", "polyglot-benchmark", *selection,
        ]  # fmt: skip
        shown_effort = f" (effort {effort})" if effort else ""
        shown_subset = f"subset {subset.name} ({expected} exercises), " if subset else ""
        self._say(
            f"Aider Polyglot: {model} ({engine}) as openai/{served}, edit format {edit_format}, thinking {thinking}"
            f"{shown_effort}, {shown_subset}{tries} tries, {threads} thread(s) -> {folder} ({self._count(folder)} "
            "exercises already done)"
        )
        started = self._seconds()
        status = self._bench(folder, bench, key, base=url)
        if ctx.settings.dry_run:
            return None
        append(files, folder / "elapsed_s", f"{self._seconds() - started}\n")
        self._report(str(folder))
        if status != 0:
            self._die(f"benchmark.py exited with {status} (see {folder}/benchmark.log); run --run again to continue")
        if not n and not (keywords or languages) and self._count(folder) >= expected:
            files.write_text(folder / ".done", "")
        return folder

    def _put_model_settings(self, folder: Path, text: str) -> None:
        """`tmp=$(mktemp); model_settings ... "$tmp"; ...; mv "$tmp" "$d/model-settings.yml"`: the settings written
        whole into a new file of the run folder, mode 600 from the start (mktemp's, which mv keeps), then renamed over
        the name. A link at the name is replaced, as mv replaces it, never written through (checkpoint 5, F10)."""
        files, new = self.ctx.files, folder / NEW_MODEL_SETTINGS
        files.remove(new)  # whatever an interrupted run left there, a link included: the file written is a new one
        files.write_text(new, text, mode=0o600)
        files.rename(new, folder / MODEL_SETTINGS)

    def _active_meta(self) -> dict[str, object]:
        """.active.json as the oracle's meta reads it (`json.load(open(<file>))`, a JSON object); what python3 cannot
        read that way ends the run with its traceback's last line."""
        try:
            found = json.loads(self.ctx.files.read_text(self.ctx.paths.active_meta))
            if not isinstance(found, dict):
                raise AttributeError(f"'{type(found).__name__}' object has no attribute 'get'")
        except (OSError, ValueError, AttributeError) as error:  # UnicodeDecodeError and JSONDecodeError are ValueErrors
            self._python_failed(error)
        return found

    @staticmethod
    def _meta(meta: dict[str, object], key: str) -> str:
        """meta: `$(python3 -c 'print(json.load(...).get(key, ""))')`, the value as print shows it, trailing
        newlines dropped."""
        value = meta.get(key, "")
        return (value if isinstance(value, str) else str(value)).rstrip("\n")

    def _host_ip(self, meta: dict[str, object]) -> str:
        """host_ip: the address the container reaches the server by: its bind (0.0.0.0 when none), refused when it is
        a loopback address, and for 0.0.0.0 this host's LAN address (core.serving.lan_address)."""
        bind = self._meta(meta, "bind") or "0.0.0.0"
        if bind.startswith("127."):
            self._die(
                f"the model listens on {bind} only, which the benchmark container cannot reach: start it with "
                "BIND=0.0.0.0"
            )
        if bind == "0.0.0.0":
            bind = lan_address(self.ctx)
        if not bind:
            self._die("cannot tell this host's LAN address")
        return bind

    def _key(self) -> str:
        """`$(tr -d '[:space:]' < "$KEYFILE")`: the key file's text without any white space. Never in an argv: the
        container gets it from docker's environment, the probe as a header."""
        text = self.ctx.files.read_bytes(self.ctx.paths.key_file).decode("utf-8", "surrogateescape")
        return text.translate({ord(char): None for char in _SPACE})

    def load_subset(self, name: str) -> Subset:
        """load_subset: the subset file `name`, as given (a relative one in the run's folder), else beside the wrapper
        (the checkout's aider-polyglot.sh), else, for a bare file name, the package's; its lines without `#` comments
        and the white space around them, empty ones dropped. Every line must name exactly one exercise of the pinned
        set, once (Aider selects by substring): each that does not is printed, then the run ends."""
        files = self.ctx.files
        script = self._checkout_script()
        candidates = [name, *([f"{SCRIPT.parent}/{name}"] if script else [])]
        candidates += [f"{SUBSET.parent}/{name}"] if "/" not in name else []
        found = next((c for c in candidates if (where := self._where(c)) is not None and files.is_file(where)), None)
        if found is None:
            beside = f"beside {script}" if script else f"in {SUBSET.parent}"
            self._die(f"AIDER_SUBSET: no file '{name}' (here or {beside})")
        where = self._where(found)
        assert where is not None  # found above
        text = files.read_bytes(where).decode("utf-8", "surrogateescape")
        exercises = [kept for line in lines(text) if (kept := line.split("#", 1)[0].strip(_SPACE))]
        if not exercises:
            self._die(f"AIDER_SUBSET: {found} lists no exercises")
        problems = self._unmatched(exercises)
        for problem in problems:
            self.ctx.console.info(problem)
        if problems:
            self._die(f"AIDER_SUBSET: {found} does not match the pinned exercises (see above)")
        return Subset(found, exercises)

    def _unmatched(self, wanted: list[str]) -> list[str]:
        """load_subset's python3: each line that names no exercise or more than one (as a substring of the exercise
        paths `<language>/exercises/practice/<name>`), then each line listed twice."""
        files, root = self.ctx.files, self.exercises
        paths = [
            str(path.relative_to(root)) for path in files.glob(root, "*/exercises/practice/*") if files.is_dir(path)
        ]
        problems = []
        for line in wanted:
            matches = [path for path in paths if line in path]
            if matches != [line]:
                problems.append(f"  {line}: matches {matches or 'no exercise'}")
        problems += [f"  {line}: listed twice" for line in sorted({w for w in wanted if wanted.count(w) > 1})]
        return problems

    def run_dir(self, model: str, engine: str, served: str, settings: Mapping[str, object]) -> Path:
        """run_dir: unless AIDER_NEW=1, the latest of `results/aider-<model>-<engine>-*` (timestamped names: glob
        order is age order) that is a folder, is not done (`.done`), holds a run.json, and whose run.json names
        `served` and `settings`; else a new folder named for this moment. A run.json python3 cannot read is passed
        over (its traceback's last line printed, as the oracle's loop goes on after the traceback)."""
        files, results = self.ctx.files, self.ctx.paths.results
        if self.setting("AIDER_NEW") != "1":
            for folder in reversed(files.glob(results, f"aider-{model}-{engine}-*")):
                record = folder / "run.json"
                if not files.is_dir(folder) or files.exists(folder / ".done") or not has_content(files, record):
                    continue
                if self._same_run(record, served, settings):
                    return folder
        return results / f"aider-{model}-{engine}-{self.ctx.clock.now().strftime(STAMP_FORMAT)}"

    def _same_run(self, record: Path, served: str, settings: Mapping[str, object]) -> bool:
        try:
            found = json.loads(self.ctx.files.read_text(record))
            if not isinstance(found, dict):
                raise AttributeError(f"'{type(found).__name__}' object has no attribute 'get'")
        except (OSError, ValueError, AttributeError) as error:
            self.ctx.console.warn(traceback_last_line(error))
            return False
        return found.get("served") == served and found.get("settings") == settings

    def _bench(self, out: Path, args: list[str], key: str, *, base: str | None) -> int:
        """bench: benchmark.py with `args` in the image, as root, its results chowned back to this user, with the 12
        GB cap; the key from docker's environment (`-e OPENAI_API_KEY`, no value on its command line). A run (`base`
        given, the server's URL, which the oracle passes as API_BASE in docker's environment too) appends its output to
        the run's benchmark.log and shows Aider's running totals as they come; the toolchain check (none: API_BASE
        from the environment, else this host's PORT) writes its log afresh. Returns benchmark.py's status."""
        ctx = self.ctx
        ids = [ctx.cmd.query(["id", flag]).stdout.rstrip("\n") for flag in ("-u", "-g")]
        api_base = base or ctx.settings.env.get("API_BASE") or f"http://127.0.0.1:{ctx.settings.port}/v1"
        argv = [
            "docker", "run", "--rm", "--memory=12g", "--memory-swap=12g",
            "-v", f"{self.aider_dir}:/aider", "-v", f"{self.exercises}:/benchmarks/polyglot-benchmark:ro",
            "-v", f"{out}:/out", "-e", "OPENAI_API_KEY", "-e", f"OPENAI_API_BASE={api_base}", "-e", "AIDER_DOCKER=1",
            "-e", "AIDER_BENCHMARK_DIR=/benchmarks", "-e", f"HOST_UID={ids[0]}", "-e", f"HOST_GID={ids[1]}",
            self.image, "bash", "-c", BENCH, "bench", "/out/polyglot", *args,
        ]  # fmt: skip
        given = {"OPENAI_API_KEY": key, **({"API_BASE": base} if base else {}), **self.held_env()}
        env = Environment.inherit(ctx.settings.env).with_(**given)
        log = out / "benchmark.log"
        if base is None:
            return ctx.cmd.run(argv, env=env, log=log, check=False)
        return ctx.cmd.run(argv, env=env, log=log, append=True, check=False, show_matching=PROGRESS)

    def _count(self, folder: Path) -> int:
        """count_results: the exercises with a result in the run (`find <run>/polyglot -name .aider.results.json |
        wc -l`, find's complaints on the terminal), 0 without its polyglot folder."""
        if not self.ctx.files.is_dir(folder / "polyglot"):
            return 0
        found = self.ctx.cmd.query(["find", f"{folder}/polyglot", "-name", RESULTS], show_stderr=True)
        return found.stdout.count("\n")

    def _seconds(self) -> int:
        """`$(date +%s)`, from the clock."""
        return int(self.ctx.clock.now().timestamp())

    # ---------------------------------------------------------------- reports

    def summarize(self, path: Path) -> None:
        """report: Aider's stats of the run folder `path` (what `run` returned)."""
        self._report(str(path))

    def stats(self, folder: str) -> None:
        """--stats [DIR]: the report of the run folder `folder` as given, or, for "", of the most recently started run
        of any model (the newest run.json of `results/aider-*/`, the first in glob order on a tie; a toolchain check
        has none): `no runs yet` without one."""
        files = self.ctx.files
        chosen = folder
        if not chosen:
            for record in files.glob(self.ctx.paths.results, "aider-*/run.json"):
                if files.exists(record) and self._newer(record, Path(chosen or "/nonexistent") / "run.json"):
                    chosen = str(record.parent)
        if not chosen:
            self._die("no runs yet")
        self._report(chosen)

    def _newer(self, path: Path, other: Path) -> bool:
        """`[ <path> -nt <other> ]`: path is there, and other is not or was modified earlier."""
        files = self.ctx.files
        return not files.exists(other) or files.mtime_ns(path) > files.mtime_ns(other)

    def _report(self, folder: str) -> None:
        """report: the run folder `folder` (as written) must hold a run; Aider's `--stats` of it, run in the image,
        into its stats.txt; its key lines shown (or, when there are none, its last 20 lines); then the total wall time
        over every session of the run (the sum of elapsed_s, 0 without it), shown and written to total_time.txt."""
        ctx = self.ctx
        where = self._where(folder)
        if where is None or not ctx.files.is_dir(where / "polyglot"):
            self._die(f"{folder} holds no run")
        stats = [
            "docker", "run", "--rm", "-v", f"{self.aider_dir}:/aider", "-v", f"{folder}:/out:ro", "-e",
            "AIDER_DOCKER=1", "-e", "AIDER_BENCHMARK_DIR=/out", self.image, "./benchmark/benchmark.py", "--stats",
            "/out/polyglot",
        ]  # fmt: skip
        ctx.cmd.run(stats, log=where / "stats.txt", check=False)
        if ctx.settings.dry_run:
            return
        shown = ctx.cmd.query(["grep", "-a", "-E", STATS_LINES, f"{folder}/stats.txt"], show_stdout=True,
                              show_stderr=True)  # fmt: skip
        if shown.returncode != 0:
            ctx.cmd.query(["tail", "-20", f"{folder}/stats.txt"], show_stdout=True, show_stderr=True)
        summed = ctx.cmd.query(["awk", SUM, f"{folder}/elapsed_s"])  # 2>/dev/null || echo 0
        text = (summed.stdout + ("0\n" if summed.returncode != 0 else "")).rstrip("\n")
        if text and _TOTAL.fullmatch(text) is None:  # a sum that is not a whole number: bash's arithmetic fails
            ctx.console.warn(f"{text}: arithmetic syntax error")
            raise Reported(f"{text}: arithmetic syntax error")  # bash's expansion error ends the script, status 1
        total = int(text or "0")
        hours, rest = _toward_zero(total, 3600)
        minutes, _ = _toward_zero(rest, 60)
        line = f"  total_wall_time: {hours}h {minutes:02d}m ({total} s over all sessions)"
        ctx.console.info(line)
        ctx.files.write_text(where / "total_time.txt", f"{line}\n")

    # ---------------------------------------------------------------- the toolchain check

    def toolchains(self) -> Path | None:
        """toolchains: with the image built, holding the lock once its run folder `results/aider-toolchains-<time>`
        is made, every language's tests on one unsolved exercise each, without a model (`--no-aider`; the stub
        solutions fail their tests), its log written afresh; then a line per result (the exercise, its outcome and the
        last two lines of its last test output), how many of the 6 languages gave one, and the first 5 lines of the
        log that show a missing toolchain. Returns the run folder; None under --dry-run."""
        ctx = self.ctx
        if not Containers(ctx).image_present(self.image):
            self._die(f"run {self._setup_command()} first")
        folder = ctx.paths.results / f"aider-toolchains-{ctx.clock.now().strftime(STAMP_FORMAT)}"
        ctx.files.mkdir(folder)
        self.take_lock()  # the state folder is there now
        self._say(f"Toolchain check (no model; the stub solutions are expected to FAIL their tests) -> {folder}")
        try:  # read in bench, whose failures the oracle ignores here (`bench ... || true`): no key is needed
            key = self._key()
        except OSError:
            key = ""
        args = ["--model", "none", "--no-aider", "--tries", "1", "--threads", "1", "--exercises-dir",
                "polyglot-benchmark", "--keywords", TOOLCHAIN_EXERCISES]  # fmt: skip
        self._bench(folder, args, key, base=None)
        if ctx.settings.dry_run:
            return None
        listed = ctx.cmd.query(["find", f"{folder}/polyglot", "-name", RESULTS])  # 2>/dev/null | sort
        found = words("\n".join(sorted(lines(listed.stdout), key=collation_key)))
        for result in found:
            ctx.console.info(self._toolchain_line(Path(result)))
        ctx.console.info(
            f"  {len(found)} of 6 languages produced a test result (a missing toolchain crashes the run instead: see "
            f"{folder}/benchmark.log)"
        )
        errors = ctx.cmd.query(["grep", "-a", "-E", TOOLCHAIN_ERRORS, f"{folder}/benchmark.log"], show_stderr=True)
        for line in lines(errors.stdout)[:5]:  # | head -5
            ctx.console.info(line)
        return folder

    def _toolchain_line(self, result: Path) -> str:
        """The toolchain check's python3 for one result: its exercise, its outcome, and the last two non-blank lines of
        the last fenced block of its chat history (none when it cannot be opened). What python3 cannot read ends the
        run with its traceback's last line."""
        files = self.ctx.files
        try:
            found = json.loads(files.read_text(result))
            if not isinstance(found, dict):
                raise AttributeError(f"'{type(found).__name__}' object has no attribute 'get'")
            try:
                raw = files.read_bytes(result.parent / ".aider.chat.history.md").decode("utf-8", "replace")
                blocks = _BLOCK.findall(raw.replace("\r\n", "\n").replace("\r", "\n"))
            except OSError:
                blocks = []
            tail = [line for line in (blocks[-1] if blocks else "").splitlines() if line.strip()][-2:]
            return (
                f"  {found.get('testcase', '?'):<14} tests ran, outcome {found.get('tests_outcomes')} | "
                + " / ".join(text.strip()[:90] for text in tail)
            )
        except (OSError, ValueError, AttributeError, TypeError) as error:
            self._python_failed(error)


BENCHMARK = Aider
