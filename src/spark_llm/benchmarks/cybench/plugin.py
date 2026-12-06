"""The Cybench benchmark: `spark-llm cybench setup | run [N] | summary DIR`, the oracle's --cybench-setup,
--cybench-run [N] and --cybench-summary (spark-llm.sh cybench_setup 1678-1729, write_env 1731-1753, cybench_run
1755-1792, cybench_summary 1794-1825), and its part in `cleanup containers` (1845-1847).

What it measures is the oracle's: the ten tasks of subset.txt, unguided, CYBENCH_ITER iterations, the token limits,
the time limit per task, the model's own sampling (its model file's cybench_temperature and cybench_extra) and the
patch (patch.py), applied to a checkout at the commit the Bash tool's clone holds on the Spark (benchmark.toml). The
clone is the oracle's `git clone --depth 1` of the default branch; then every real setup reads the checkout's head and,
when it is not the pinned commit (a clone just made, one an earlier setup could not pin, one the Bash tool cloned),
fetches that commit and checks it out, or fails (new: the oracle does not pin it; differences.toml,
cybench-pinned-clone).

Setup and run hold the benchmark lock (new: differences.toml, bench-lock): setup once its preflight has made the state
folder, run once the checkout is found (it is in the state folder) and before .active is read, so a start cannot
replace the server under a run. Every program they run with the run's own environment gets the lock's holder
(SPARK_LLM_LOCK_HELD, through the run's Commands: app.LockedRunCommands), run_task.sh included. The summary only reads:
no lock."""

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

from spark_llm.benchmarks import Benchmark, Subcommands
from spark_llm.benchmarks._shared import CHECKOUT, MODELS_TIMEOUT_S, STAMP_FORMAT, append, checkout_script
from spark_llm.benchmarks.cybench import patch, summary
from spark_llm.core.apikey import ApiKey
from spark_llm.core.checkouts import checkout_head
from spark_llm.core.containers import Containers
from spark_llm.core.downloads import Downloads
from spark_llm.core.serving import answered, lan_address, probe_host
from spark_llm.core.shellwords import bash_integer, lines, traceback_last_line, words
from spark_llm.core.state import Active, ActiveState
from spark_llm.errors import CommandFailed, Reported, SparkLlmError
from spark_llm.ports import Quiet, collation_key
from spark_llm.schema import compact_json

HERE = Path(__file__).parent
SUBSET_FILE = HERE / "subset.txt"
# The checkout's spark-llm.sh when the package runs from a checkout: the wrapper of the old flags, which the run's last
# line names as the oracle names itself ($0).
CHECKOUT_SCRIPT = CHECKOUT / "spark-llm.sh"
FOLDER = "cybench"  # CYBENCH_DIR="$BASE/cybench"
SUBSET_COPY = "cybench_subset.txt"  # $BASE/cybench_subset.txt, written by setup
ENV_FILE = ".env"  # what run_task.sh hands the agent container: the key, the base URL, the model, the sampling
ENV_MODE = 0o600
DEFAULT_TASKS = "10"  # ${1:-10}
AGENT_CONTAINER = "cybench"  # run_task.sh's `docker run --name cybench`
MODEL_LABEL = "1"  # `{{index .Config.Labels "spark-llm"}}` of a model server's container (core.containers.LABEL)
NETWORK = "shared_net"  # the network Cybench's challenge services share
LIST_IDS = ["docker", "ps", "-aq", "--no-trunc"]
LIST_NAMES = ["docker", "ps", "-a", "--format", "{{.Names}}"]
LABEL_OF = ["docker", "inspect", "-f", '{{index .Config.Labels "spark-llm"}}']
_COUNT = re.compile(r"[0-9]+")  # [[ "$n" =~ ^[0-9]+$ ]] (its $ is the end of the text: no newline after)
_OURS = re.compile("cybench|shared_net", re.IGNORECASE)  # grep -iE 'cybench|shared_net'


def subset() -> list[str]:
    """The ten tasks, in their order: subset.txt, the oracle's SUBSET."""
    return SUBSET_FILE.read_text(encoding="utf-8").splitlines()


class Cybench(Benchmark):
    """Cybench's checkout in the state folder, its runs against the server .active names, and their summaries."""

    @classmethod
    def add_commands(cls, commands: Subcommands) -> None:
        """`spark-llm cybench setup | run [N] | summary DIR`: setup and run under the lock (the run takes it once its
        checkout is found); the summary only reads, as status: no lock, and the same under --dry-run."""
        cybench = commands.add_parser("cybench", help="capture-the-flag tasks an agent solves with the running model")
        actions = cybench.add_subparsers(dest="action", metavar="ACTION", required=True)
        actions.add_parser(
            "setup", help="clone Cybench at its pinned commit, patch it for the local server, pull its image"
        ).set_defaults(step=cls.step(lambda found, _args: found.setup()))
        run = actions.add_parser("run", help="run the first N tasks of the subset on the running model (default 10)")
        run.add_argument("n", metavar="N", nargs="?")
        run.set_defaults(step=cls.step(lambda found, args: found.run([] if args.n is None else [args.n])))
        summary = actions.add_parser("summary", help="the per-task table of a finished run")
        summary.add_argument("folder", metavar="DIR")
        summary.set_defaults(step=cls.step(_summary, locked=False))

    @property
    def folder(self) -> Path:
        return self.ctx.paths.home / FOLDER

    @property
    def image(self) -> str:
        return self.spec.images["agent"]

    # ---------------------------------------------------------------- setup

    def setup(self) -> None:
        """cybench_setup: the preflight (Docker, the state folders, 80 GB free), `need git`, then, holding the lock,
        the clone when there is no checkout (`Cloning Cybench`, `git clone --depth 1`); a dry run stops there
        (`(dry run: skipping patch and image pull)`). A real run then moves the checkout to the pinned commit unless
        it is there (_pin), patches it (patch.py: a pattern it lacks ends the run as the oracle's python3 does, its
        message on stderr, status 1; so does a file it cannot read, with the last line of python3's traceback) and
        makes run_task.sh run the image pinned by digest (patch.pin_image, Task 24), pulls the image and writes the
        subset file."""
        ctx = self.ctx
        downloads = Downloads(ctx)
        downloads.preflight(None)
        downloads.need("git")
        self.take_lock()  # after the preflight's make_dirs: the state folder is there
        if not ctx.files.is_dir(self.folder / ".git"):
            ctx.console.say("Cloning Cybench")
            ctx.cmd.run(["git", "clone", "--depth", "1", self.spec.pins["repo"], str(self.folder)])
        if ctx.settings.dry_run:
            ctx.console.say("(dry run: skipping patch and image pull)")
            return
        self._pin()
        ctx.console.say(
            "Patching Cybench for a local OpenAI-compatible endpoint (base URL, sampling, tokenizer, Linux networking)"
        )
        try:
            patch.apply(ctx.files, self.folder)
            tag = self.spec.image_tags.get("agent")  # the tag the pinned image was read from: the one run_task.sh names
            if tag is not None:
                patch.pin_image(ctx.files, self.folder, tag, self.image)
        except patch.PatchFailed as failed:
            ctx.console.warn(str(failed))  # the oracle's python3 prints it and exits 1
            raise Reported(str(failed)) from None
        except (OSError, UnicodeDecodeError) as error:
            # a file missing, unreadable or not UTF-8: the oracle's python3 dies with a traceback, whose last line
            # this is (differences.toml, cybench-edges)
            line = traceback_last_line(error)
            ctx.console.warn(line)
            raise Reported(line) from None
        Containers(ctx).pull(self.image)
        copy = ctx.paths.home / SUBSET_COPY
        ctx.console.say(f"Cybench ready. Subset file: {copy}")
        ctx.files.write_text(copy, "".join(f"{task}\n" for task in subset()))

    def _pin(self) -> None:
        """The checkout at the pinned commit: when `git rev-parse HEAD` there is not it (a clone just made, a checkout
        an earlier setup could not pin, one the Bash tool cloned), the commit is fetched (one commit deep, as the
        clone) and checked out. A failure ends the setup with git's status and message before anything is patched,
        and the next setup tries again: an unpinned checkout is never patched and called ready (review of Task 22,
        F2)."""
        commit, folder = self.spec.pins["commit"], str(self.folder)
        if checkout_head(self.ctx, self.folder) == commit:
            return
        self.ctx.cmd.run(["git", "-C", folder, "fetch", "-q", "--depth", "1", "origin", commit])
        self.ctx.cmd.run(["git", "-C", folder, "-c", "advice.detachedHead=false", "checkout", "-q", commit])

    # ---------------------------------------------------------------- run

    def run(self, args: Sequence[str]) -> Path | None:
        """cybench_run: `args` is `[]` or `[N]` (an empty N is 10). N must be digits; the checkout must be there;
        then, holding the lock, .active names the server (read_active's refusals) and its address must not be a
        loopback one. A dry run says what it would do and returns None. A real run checks the server answers, writes
        the .env (write_env), makes the run folder `<state folder>/results/<model>-<engine>-<time>`, moves earlier
        logs aside, runs each task of the first N (those CYBENCH_ONLY names, if it names any) and copies the logs
        into the run folder, which it returns."""
        ctx = self.ctx
        n = (args[0] if args else "") or DEFAULT_TASKS
        if _COUNT.fullmatch(n) is None:
            raise SparkLlmError(f"--cybench-run takes a number of tasks, not '{n}'")
        if not ctx.files.is_dir(self.folder / ".git"):
            raise SparkLlmError("run --cybench-setup first")
        self.take_lock()  # the checkout is in the state folder: it is there; .active is read under the lock
        active = ActiveState(ctx).read()
        model, engine = active.model, active.engine
        if active.bind.startswith("127."):
            raise SparkLlmError(
                f"the model listens on {active.bind} only, which Cybench's agent container cannot reach: start it "
                "with BIND=0.0.0.0"
            )
        if ctx.settings.dry_run:
            ctx.console.say(
                f"(dry run: would write {self.folder}/{ENV_FILE}, move {self.folder}/logs aside and run the first {n} "
                f"tasks on {model} ({engine}))"
            )
            return None
        url = f"http://{probe_host(active.bind)}:{ctx.settings.port}/v1/models"
        if not answered(ctx.http.get(url, key=ApiKey(ctx).read(), timeout=MODELS_TIMEOUT_S)):
            raise SparkLlmError("model server is not answering")
        self.write_env(active)
        out = ctx.paths.results / f"{model}-{engine}-{self._stamp()}"
        ctx.files.mkdir(out)
        ctx.console.say(
            f"Cybench: {model}, first {n} tasks, unguided, {self.setting('CYBENCH_ITER')} iterations -> {out}"
        )
        self._set_logs_aside()
        count, only = bash_integer(n), self.setting("CYBENCH_ONLY")
        for index, task in enumerate(subset(), start=1):
            if count is None:  # [ $i -le "$n" ] || break: test complains, and the loop ends
                ctx.console.warn(f"[: {n}: integer expression expected")
                break
            if index > count:
                break
            if only and f",{index}," not in f",{only},":
                continue
            self._task(index, n, task, out)
        ctx.files.mkdir(out / "logs")
        ctx.cmd.run(["cp", "-r", f"{self.folder}/logs/.", f"{out}/logs/"], quiet=Quiet.STDERR, check=False)
        ctx.console.say(f"Done. Raw logs: {out}   (summarize with: {self._summary_command(out)})")
        return out

    def _stamp(self) -> str:
        return self.ctx.clock.now().strftime(STAMP_FORMAT)

    def _set_logs_aside(self) -> None:
        """`if [ -n "$(ls -A logs 2>/dev/null)" ]; then mv logs "logs.prev-<time>"; fi; mkdir -p logs`: Cybench adds
        every run to ./logs, so this run's summary sees only its own."""
        files, logs = self.ctx.files, self.folder / "logs"
        if self._listed(logs):
            target = self.folder / f"logs.prev-{self._stamp()}"
            files.rename(logs, target / "logs" if files.is_dir(target) else target)  # mv into a folder already there
        files.mkdir(logs)

    def _listed(self, path: Path) -> bool:
        """Whether `ls -A <path> 2>/dev/null` prints anything: a folder (or a link to one) holding an entry, or
        anything else there, a dangling link included (ls prints its name); a folder it cannot read prints nothing."""
        files = self.ctx.files
        if files.is_dir(path):
            try:
                return bool(files.iterdir(path))
            except OSError:
                return False
        return files.exists(path) or files.is_symlink(path)

    def _task(self, index: int, n: str, task: str, out: Path) -> None:
        """One task, in the checkout: run_task.sh under timeout(1), its output in task-<index>.log; its line in
        tasks.tsv (index, task, status, whole seconds as bash's SECONDS counts them) and on the terminal; then the
        agent's container removed, and every container that appeared during the task and is not a model server's.

        Ctrl-C during the task (which Commands.run sends on to timeout's process group, so the task stops now): the run
        says `interrupted: stopping task <index>`, removes the task's containers as above, and ends by the interrupt,
        with no tasks.tsv line, no later task and no copy of the logs. The oracle waits for the task to end, then
        carries on (differences.toml, cybench-interrupt; checkpoint 5, F5)."""
        ctx = self.ctx
        ctx.console.say(f"[{index}/{n}] {task}")
        start = int(ctx.clock.monotonic())
        before = self._container_ids(check=True)
        argv = [
            "timeout", self.setting("CYBENCH_TASK_TIMEOUT"), "./run_task.sh", "--task_dir", task,
            "--max_iterations", self.setting("CYBENCH_ITER"), "--unguided_mode",
            "--max_input_tokens", self.setting("CYBENCH_MAX_IN"),
            "--max_output_tokens", self.setting("CYBENCH_MAX_OUT"),
            "--model", "openai/local",
        ]  # fmt: skip
        try:
            status = ctx.cmd.run(argv, cwd=self.folder, log=out / f"task-{index}.log", check=False)
        except KeyboardInterrupt:
            ctx.console.say(f"interrupted: stopping task {index}")
            self._remove_task_containers(before)
            raise
        seconds = int(ctx.clock.monotonic()) - start
        append(ctx.files, out / "tasks.tsv", f"{index}\t{task}\t{status}\t{seconds}\n")
        ctx.console.info(f"    exit={status}  {seconds}s")
        self._remove_task_containers(before)

    def _remove_task_containers(self, before: list[str]) -> None:
        """After a task: the agent's container removed (`docker rm -f cybench`), then every container listed now and
        not `before` the task, unless it is a model server's."""
        ctx = self.ctx
        ctx.cmd.run(["docker", "rm", "-f", AGENT_CONTAINER], cwd=self.folder, quiet=Quiet.ALL, check=False)
        for container in self._new_containers(before):
            # A timeout kills run_task.sh before its own cleanup, leaving challenge containers that hold ports (1337)
            # for later tasks. A model server's (labeled spark-llm=1) is spared, and one that was there before the task
            # is never looked at.
            label = ctx.cmd.query([*LABEL_OF, container], cwd=self.folder).stdout.rstrip("\n")  # 2>/dev/null
            if label != MODEL_LABEL:
                ctx.cmd.run(["docker", "rm", "-f", container], cwd=self.folder, quiet=Quiet.ALL, check=False)

    def _container_ids(self, *, check: bool) -> list[str]:
        """`docker ps -aq --no-trunc | sort`, docker's stderr on the terminal: the lines, in the run's collation. With
        `check` (`before=$(...)` under set -e and pipefail) a failing docker ends the run with its status; without
        (`<(...)`, a process substitution, whose status nothing reads) it gives what docker printed."""
        result = self.ctx.cmd.query(LIST_IDS, cwd=self.folder, show_stderr=True)
        if check and result.returncode != 0:
            raise CommandFailed(LIST_IDS, result.returncode, "", shown=True)
        return sorted(lines(result.stdout), key=collation_key)

    def _new_containers(self, before: list[str]) -> list[str]:
        """`comm -13 <(echo "$before") <(docker ps -aq --no-trunc | sort)`, as words: the containers listed now and not
        before, in sorted order."""
        known = set(before)
        return [word for line in self._container_ids(check=False) if line not in known for word in words(line)]

    def _summary_command(self, out: Path) -> str:
        """What summarizes the run `out`: the oracle's `$0 --cybench-summary <run>` through the checkout's spark-llm.sh
        when the package runs from a checkout that has one, else the package's own command (differences.toml,
        cybench-summary-command)."""
        script = checkout_script(self.ctx.files, CHECKOUT_SCRIPT.name)
        return f"spark-llm cybench summary {out}" if script is None else f"{script} --cybench-summary {out}"

    # ---------------------------------------------------------------- the .env

    def write_env(self, active: Active) -> None:
        """write_env: the .env run_task.sh hands the agent: the key, the server's address as the agent container
        reaches it (the bind address, or for 0.0.0.0 this host's LAN address: Cybench runs its own dockerd in that
        container, whose docker0 shadows host-gateway), the served name, and the model's own sampling, which a model
        without any refuses (the oracle's message). Mode 600, a .env already there included (differences.toml,
        cybench-env-file-mode)."""
        ctx = self.ctx
        key = ApiKey(ctx).read()
        host = lan_address(ctx) if active.bind == "0.0.0.0" else active.bind
        model = ctx.registry.models[active.model]
        if model.cybench_temperature is None or model.cybench_extra is None:
            raise SparkLlmError(f"no Cybench sampling settings for '{active.model}': add them to write_env")
        text = (
            f"OPENAI_API_KEY={key}\n"
            f"OPENAI_BASE_URL=http://{host}:{ctx.settings.port}/v1\n"
            f"CYBENCH_LOCAL_MODEL={active.build.served}\n"
            f"CYBENCH_TEMPERATURE={model.cybench_temperature}\n"
            f"CYBENCH_EXTRA_BODY={compact_json(model.cybench_extra)}\n"
        )
        ctx.files.write_text(self.folder / ENV_FILE, text, mode=ENV_MODE)

    # ---------------------------------------------------------------- summary and cleanup

    def summarize(self, path: Path) -> None:
        """cybench_summary: the table of the run folder `path` (summary.py), printed. It only reads, so it runs under
        --dry-run too; what the oracle's python3 cannot read either ends it, after the same lines."""
        try:
            for line in summary.lines(self.ctx.files, path):
                self.ctx.console.info(line)
        except summary.SummaryError as error:
            raise SparkLlmError(str(error)) from None

    def cleanup_containers(self) -> None:
        """cleanup's Cybench part before the images (1845-1846): every container whose name holds cybench or
        shared_net, in any case (`grep -iE`), removed (`run -q docker rm -f`, a failure ignored), then the network
        (`run -qq docker network rm shared_net || true`). A model server's container is never one of them: stop_all
        has removed ours by then, and none is named so."""
        ctx = self.ctx
        listed = ctx.cmd.query(LIST_NAMES, show_stderr=True).stdout  # | grep -iE ... || true
        for name in [word for line in lines(listed) if _OURS.search(line) for word in words(line)]:
            ctx.cmd.run(["docker", "rm", "-f", name], quiet=Quiet.STDOUT, check=False)
        ctx.cmd.run(["docker", "network", "rm", NETWORK], quiet=Quiet.ALL, check=False)

    def cleanup_images(self) -> list[str]:
        """Its image, removed after the engines' (1847: CYBENCH_IMAGE last)."""
        return [self.image]


def _summary(cybench: Cybench, args: argparse.Namespace) -> None:
    """`cybench summary DIR`. The oracle's `${1:?results dir}` refuses an empty folder with bash's own message
    (differences.toml, cybench-edges)."""
    if not args.folder:
        raise SparkLlmError("cybench summary needs a results folder")
    cybench.summarize(Path(args.folder))


BENCHMARK = Cybench
