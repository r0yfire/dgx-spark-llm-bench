"""The model servers that run in Docker: finding ours, their state and logs, removing them, and their images
(spark-llm.sh need_docker 245-248, the pulls 293-294, 1188 and 1265, the image checks 1304-1351, wait_ready's liveness
and cleanup 1435-1444, vf_alive 1159-1162, legacy_names and our_containers 1460-1467, stop_all's sweep 1471-1473,
write_active's image_id 1573-1600, status's listing 1632).

Each query is the exact argv the Bash script runs, so the parity tests' world (which answers on the exact argv) and
the recording of the Spark answer it. The script calls these directly (not through `run`), so they run under dry run
too; the changes (docker rm, docker pull) go through `run`."""

from collections.abc import Callable

from spark_llm.core.context import Ctx
from spark_llm.errors import CommandFailed, EngineExited, SparkLlmError
from spark_llm.ports import Quiet, collation_key

# Every container the tool starts carries this label (docker run --label spark-llm=1); with legacy_names it is how
# both tools find each other's containers.
LABEL = "spark-llm=1"
LOG_TAIL = 60  # docker logs --tail 60 of a container found gone while a start waits for it


# The models of the Bash tool (v1.0.0's MODELS table), frozen: older versions of the script started their containers
# without the label, as `llm-<model>`. A model added since never had such a container, so it adds no legacy name, and
# an unlabeled container of its name is someone else's (review of Task 32, I3).
BASH_TOOL_MODELS = (
    "cybertiel", "cybertiel-q8", "deepseek41", "deepseek41-abl", "flashnext", "flashnext-abl", "inkling2mini-heretic",
    "qwen27b", "qwen27b-abl",
)  # fmt: skip


def legacy_names() -> list[str]:
    """The containers older versions of the script started without the label (legacy_names): `llm-qwen`, then
    `llm-<model>` for every model of the Bash tool's (BASH_TOOL_MODELS), in `sort -u` order."""
    return ["llm-qwen", *(f"llm-{model}" for model in sorted(BASH_TOOL_MODELS, key=collation_key))]


def _captured(stdout: str) -> str:
    """What `$(...)` keeps of a program's output: all of it but the trailing newlines."""
    return stdout.rstrip("\n")


class Containers:
    """Docker, as the Bash script uses it for the model servers."""

    def __init__(self, ctx: Ctx) -> None:
        self._ctx = ctx

    def need_docker(self) -> None:
        """need_docker: Docker installed (`need docker`), then a daemon that answers (`docker info`); else fail with
        the script's message."""
        if self._ctx.cmd.which("docker") is None:
            raise SparkLlmError("missing: docker")
        if self._ctx.cmd.query(["docker", "info"]).returncode != 0:
            user = self._ctx.settings.env.get("USER", "")
            raise SparkLlmError(f"cannot talk to Docker (is {user} in the docker group?)")

    def ours(self) -> list[str]:
        """our_containers: the names of the containers this tool (or the Bash script) started, and only those: every
        container with the label, and every container named as an older version named its own (legacy_names).
        Sorted and once each, as `sort -u` gives them (the run's collation); nothing when Docker cannot list them."""
        listed = self._ctx.cmd.query(["docker", "ps", "-a", "--format", "{{.Names}}"])
        if listed.returncode != 0:
            return []
        labeled = self._ctx.cmd.query(["docker", "ps", "-a", "--filter", f"label={LABEL}", "--format", "{{.Names}}"])
        legacy = set(legacy_names())
        named = [name for name in _captured(listed.stdout).split("\n") if name in legacy]  # grep -Fxf
        # The callers take the names as words ($(our_containers) unquoted): no empty ones, no blanks.
        return sorted({*labeled.stdout.split(), *named}, key=collation_key)

    def labeled(self, name: str) -> bool:
        """Whether container `name` carries our label (LABEL, which every container the tool starts gets): `docker
        inspect --type container -f '{{index .Config.Labels "spark-llm"}}' <name>` prints `1`. False for a container
        without it (another tool's, under the same name) and when there is no such container. A package check the
        oracle does not make: vllm-myllmbox asks it before removing the kit's container after a failed run.sh
        (listed: differences.toml, myllmbox-container-label)."""
        key, _, value = LABEL.partition("=")
        argv = ["docker", "inspect", "--type", "container", "-f", f'{{{{index .Config.Labels "{key}"}}}}', name]
        result = self._ctx.cmd.query(argv)
        return result.returncode == 0 and _captured(result.stdout) == value

    def running(self, name: str) -> bool:
        """Whether container `name` runs: `docker inspect --type container -f '{{.State.Running}}'` prints `true`."""
        argv = ["docker", "inspect", "--type", "container", "-f", "{{.State.Running}}", name]
        return _captured(self._ctx.cmd.query(argv).stdout) == "true"

    def check_running(
        self,
        name: str,
        *,
        remove: bool = False,
        cleanup: Callable[[], None] | None = None,
        restarts_allowed: int | None = None,
    ) -> None:
        """wait_ready's liveness check of a container (spark-llm.sh 1435-1444): it runs, else EngineExited, whose tail
        is the container's last 60 log lines (show_logs). By default (vllm, llamacpp: 1435) the container is left in
        place: `container <name> exited`, and no cleanup. With `remove` (vllm-flash, vllm-myllmbox, sglang:
        1437-1444) the cleanup removes it, as `docker rm -f "$c" >/dev/null 2>&1 || true` does (silent, a failure
        ignored), then runs `cleanup`, what else the engine stops (sglang's key proxy), and the message is
        `container <name> exited (removed)`. With `restarts_allowed` (vllm-flash: vf_alive 1159-1162, whose container
        Docker restarts by its policy) a container that is restarting counts as running too, as long as Docker has
        restarted it at most that many times (`restarted`). It shows, removes and stops nothing itself (engine map
        G5, S7)."""
        if self.running(name) if restarts_allowed is None else self.restarted(name, restarts_allowed):
            return

        def show_tail() -> None:
            self.show_logs(name, LOG_TAIL)

        def removed() -> None:
            self.remove(name, silent=True)
            if cleanup is not None:
                cleanup()

        if remove:
            raise EngineExited(f"container {name} exited (removed)", show_tail, removed)
        raise EngineExited(f"container {name} exited", show_tail, cleanup)

    def restarted(self, name: str, at_most: int) -> bool:
        """vf_alive: container `name` is running or restarting (its first and last words of `state`), restarted at
        most `at_most` times (`[ "${s##* }" -le N ]`: a count that is not a whole number is not); a container Docker
        cannot inspect is not."""
        state = self.state(name)
        if not state:
            return False
        status, count = state.split(" ")[0], state.split(" ")[-1]
        return status in ("running", "restarting") and count.isascii() and count.isdigit() and int(count) <= at_most

    def state(self, name: str) -> str:
        """Container `name`'s status and restart count, as `docker inspect --type container -f '{{.State.Status}}
        {{.RestartCount}}'` prints them (`running 0`, `restarting 1`); "" when Docker does not answer (no such
        container), which vf_alive takes as gone."""
        argv = ["docker", "inspect", "--type", "container", "-f", "{{.State.Status}} {{.RestartCount}}", name]
        result = self._ctx.cmd.query(argv)
        return _captured(result.stdout) if result.returncode == 0 else ""

    def remove(self, name: str, *, silent: bool = False) -> None:
        """Remove container `name`, running or not. As stop_all does it (`run -q docker rm -f`): under dry run only
        its `+ ` line; its stdout dropped, its stderr shown; a failure raises CommandFailed. With `silent`, as a
        liveness check cleans up after an exited container (`docker rm -f "$c" >/dev/null 2>&1 || true`): nothing
        shown, a failure ignored. (The script calls that one directly, only after a real start, where going through
        `run` is the same.)"""
        argv = ["docker", "rm", "-f", name]
        if silent:
            self._ctx.cmd.run(argv, quiet=Quiet.ALL, check=False)
        else:
            self._ctx.cmd.run(argv, quiet=Quiet.STDOUT)

    def show_status(self, name: str) -> None:
        """status's line for container `name`: `docker ps -a --filter "name=^/?<name>$" --format '  {{.Names}}
        {{.Status}}  {{.Image}}'`, which docker prints itself (its stdout and stderr on the terminal). Run directly,
        under set -e: a failure ends the run with docker's status, its message already shown (CommandFailed,
        shown=True)."""
        argv = ["docker", "ps", "-a", "--filter", f"name=^/?{name}$", "--format",
                "  {{.Names}}  {{.Status}}  {{.Image}}"]  # fmt: skip
        status = self._ctx.cmd.query(argv, show_stdout=True, show_stderr=True).returncode
        if status != 0:
            raise CommandFailed(argv, status, "", shown=True)

    def show_logs(self, name: str, lines: int) -> None:
        """`docker logs --tail <lines> "$c" 2>&1 || true`, as a liveness check runs it before it fails: not read back,
        docker writes the container's stdout and stderr as one stream to the terminal's stdout, as it writes them (a
        last line without a newline stays so), and whatever it says when it cannot, too. The show_tail of an
        EngineExited."""
        self._ctx.cmd.query(["docker", "logs", "--tail", str(lines), name], show_stdout=True, stderr_to_stdout=True)

    def image_present(self, image: str) -> bool:
        """Whether Docker holds `image`: `docker image inspect "$IMG" >/dev/null 2>&1`."""
        return self._ctx.cmd.query(["docker", "image", "inspect", image]).returncode == 0

    def image_id(self, image: str) -> str:
        """`image`'s ID as a run config records it: `$(docker image inspect -f '{{.Id}}' "$IMG" 2>/dev/null || true)`,
        what it printed whatever its status, trailing newlines dropped."""
        return _captured(self._ctx.cmd.query(["docker", "image", "inspect", "-f", "{{.Id}}", image]).stdout)

    def image_keys(self, image: str) -> dict[str, str]:
        """A docker engine's first two run config keys (write_active 1574, 1577, 1591, 1595, 1599: `image=<image>`
        and `image_id=$(docker image inspect -f '{{.Id}}' <image> 2>/dev/null || true)`): the image, then its ID
        (image_id). Every docker engine's run_config starts with them (checkpoint 4, F4)."""
        return {"image": image, "image_id": self.image_id(image)}

    def pull(self, image: str, *, if_absent: bool = False) -> None:
        """`run docker pull "$IMG"` (vllm, llamacpp). With `if_absent`, as sglang and vllm-myllmbox install theirs:
        say `Image <image> already pulled` instead when Docker holds it."""
        if if_absent and self.image_present(image):
            self._ctx.console.say(f"Image {image} already pulled")
            return
        self._ctx.cmd.run(["docker", "pull", image])
