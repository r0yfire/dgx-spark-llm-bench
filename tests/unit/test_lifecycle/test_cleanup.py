"""The Lifecycle's cleanup (spark-llm.sh 1827-1854): its levels, its guards and its menu."""

import os
from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core.engine import Engine
from spark_llm.core.lifecycle import Lifecycle
from spark_llm.errors import SparkLlmError
from spark_llm.ports import Quiet
from tests.fakes import ConsoleLine
from tests.unit.machine import HOME, USER, Machine, machine, registry
from tests.unit.oracle_shell import BASE as ORACLE_BASE
from tests.unit.oracle_shell import oracle_calls
from tests.unit.test_lifecycle.helpers import (
    Spy,
    spies,
    yes_machine,
)

# ---------------------------------------------------------------- cleanup


@pytest.mark.parametrize("home", ["/home/ada", "/home/ada/"])
def test_cleanup_all_refuses_home(home: str) -> None:
    m = machine({"SPARK_LLM_HOME": home, "HOME": "/home/ada"})

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, spies(m, [])).cleanup("all")

    # The state folder is a Path since Task 2: a trailing slash of SPARK_LLM_HOME is not kept in what it prints
    # (listed: differences.toml, home-trailing-slash).
    assert str(raised.value) == "refusing to delete '/home/ada': point SPARK_LLM_HOME at a folder of its own"
    assert m.commands.calls == [] and m.console.lines == []


@pytest.mark.parametrize("home", ["/home/ada", "/srv/spark-llm"])
def test_cleanup_all_refuses_home_when_home_is_unset(home: str) -> None:
    # A non-interactive bash leaves HOME unset when the environment has none (checked on the Spark's bash 5.2.21:
    # `env -u HOME bash -c 'echo "[$HOME]"; env | grep -c ^HOME='` prints `[]` and 0, and a child sees no HOME), so the
    # oracle's guard `case "${BASE%/}" in ""|"${HOME%/}")` (spark-llm.sh 1838) stops on `HOME: unbound variable`
    # (set -u, status 1 in the script) before anything is deleted, whatever the state folder: the parity tier runs
    # that on bash 5.2 (tests/parity/test_harness.py, test_the_oracles_cleanup_all_stops_when_home_is_unset). The
    # Mac's bash 3.2 expands an unbound variable in a case pattern to nothing and goes on, so it is not the reference
    # here. The package refuses there too (listed: differences.toml, cleanup-all-home-unset: the message, status 1).
    m = machine({"SPARK_LLM_HOME": home})
    env = {name: value for name, value in m.ctx.settings.env.items() if name != "HOME"}
    object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"env": env}))

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, spies(m, [])).cleanup("all")

    assert (
        str(raised.value) == f"refusing to delete '{home}': HOME is not set, so it cannot be told from your home folder"
    )
    assert m.commands.calls == [] and m.console.lines == []


def test_cleanup_refuses_an_unknown_level() -> None:
    m = machine()

    with pytest.raises(SparkLlmError, match=r"^unknown cleanup level 'some' \(stop, containers, weights or all\)$"):
        Lifecycle(m.ctx, spies(m, [])).cleanup("some")


def test_cleanup_aborts_without_a_yes(steps: list[str]) -> None:
    m = machine()
    m.commands.answer(["du", "-sh", str(HOME), str(HOME / "logs")], f"8.0K\t{HOME}\n4.0K\t{HOME}/logs\n")
    m.console.script_confirm("Proceed with cleanup level 'weights'? This cannot be undone.", False)

    Lifecycle(m.ctx, spies(m, steps)).cleanup("weights")

    assert m.console.lines[:3] == [
        ConsoleLine("say", "Current usage:"),
        ConsoleLine("info", f"  8.0K\t{HOME}"),
        ConsoleLine("info", f"  4.0K\t{HOME}/logs"),
    ]
    assert m.console.lines[-1] == ConsoleLine("info", "aborted")
    assert "stop_all" not in steps


def test_cleanup_weights_removes_every_weight_folder_in_one_rm() -> None:
    m = machine({"PATH": "/usr/bin"}, which={"docker": "/usr/bin/docker"})
    m.console.script_confirm("Proceed with cleanup level 'weights'? This cannot be undone.", True)
    m.commands.answer(["du", "-sh", str(HOME), str(HOME / "logs")], "")

    class Images(Spy):
        def images(self) -> dict[str, str]:  # type: ignore[override]
            return {"pulled/x:1": "pulled", "built/y:1": "built", "base/z:1": "base"} if self.name == "vllm" else {}

        def weight_dirs(self) -> list[Path]:
            return [HOME / f"{self.name}-weights"] if self.name in ("polystrata", "sglang") else []

    lifecycle = Lifecycle(m.ctx, [Images(m, name, []) for name in registry().engines])
    lifecycle.stop_all = lambda: None  # type: ignore[method-assign]
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "")  # never asked: the benchmarks' (Task 21)

    lifecycle.cleanup("weights")

    assert [(" ".join(run.argv), run.quiet.value) for run in m.commands.runs] == [
        ("docker rmi pulled/x:1", "all"),
        ("docker rmi built/y:1", "all"),
        (f"rm -rf {HOME}/models {HOME}/polystrata-weights {HOME}/sglang-weights", "none"),
    ]
    assert m.commands.unused() == [("query", ["docker", "ps", "-a", "--format", "{{.Names}}"], None, None)]


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_cleanup_all_removes_the_state_folder_after_the_weights(dry_run: bool, steps: list[str]) -> None:
    m = yes_machine(dry_run=dry_run)

    assert Lifecycle(m.ctx, spies(m, steps)).cleanup("all") == 0

    assert steps == ["stop_all"]
    removals = [f"rm -rf {HOME}/models", f"rm -rf {HOME}"]
    if dry_run:  # printed, not run; and no `Removed` line
        assert m.console.texts("info")[-2:] == [f"+ {line}" for line in removals]
        assert m.console.texts("say")[-1] == "Current usage:"
    else:
        assert [" ".join(c.argv) for c in m.commands.runs] == removals
        assert m.console.texts("say")[-1] == f"Removed {HOME}"


def test_cleanup_stop_and_containers_end_where_the_oracle_ends(steps: list[str]) -> None:
    m = yes_machine()

    Lifecycle(m.ctx, spies(m, steps)).cleanup("stop")
    Lifecycle(m.ctx, spies(m, steps)).cleanup("containers")

    assert steps == ["stop_all", "stop_all"]
    assert m.commands.runs == []  # the spies hold no image; no weights removed


def test_cleanup_calls_the_benchmarks_parts_around_the_engine_images(steps: list[str]) -> None:
    # spark-llm.sh 1845-1847: a benchmark's containers and networks go before any image (the engines' included), its
    # images after the engines'. The hook issues a command, so the order of the removals themselves is pinned (review of
    # Task 21, F1: a Lifecycle that removed the engines' images first would fail here).
    m = yes_machine()
    order: list[str] = []

    class Bench:
        def cleanup_containers(self) -> None:
            order.append("bench containers")
            m.ctx.cmd.run(["docker", "rm", "-f", "c"], quiet=Quiet.STDOUT, check=False)

        def cleanup_images(self) -> list[str]:
            order.append("bench images")
            return ["cybench/cybench:latest"]

    class Images(Spy):
        def images(self) -> dict[str, str]:  # type: ignore[override]
            return {"llama:1": "pulled"} if self.name == "llamacpp" else {}

    Lifecycle(m.ctx, [Images(m, n, steps) for n in registry().engines], benchmarks=[Bench()]).cleanup("containers")

    assert order == ["bench containers", "bench images"]
    assert [" ".join(c.argv) for c in m.commands.runs] == [
        "docker rm -f c",
        "docker rmi llama:1",
        "docker rmi cybench/cybench:latest",
    ]


VLLM_PINNED = (
    "ghcr.io/aeon-7/aeon-vllm-ultimate@sha256:cc91c51559d66854718fd9a8db6423e605ba76fb338bb55902caccb62aa9c677"
)
VLLM_TAG = "ghcr.io/aeon-7/aeon-vllm-ultimate:latest"


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_cleanup_removes_a_pinned_image_by_its_digest_and_by_the_tag_it_was_read_from(
    dry_run: bool, steps: list[str]
) -> None:
    # An image pinned by digest (VLLM_IMAGE's default) that the Bash tool pulled by its tag carries both references;
    # Docker removes an image only once no tag references it (`docker rmi <digest ref>` alone just untags the digest),
    # and an image the package pulled by digest has no tag. So the one removal names both, digest first, quiet and
    # its failure ignored as the oracle's `run -qq docker rmi "$i" || true` (differences.toml, pinned-images)
    m = yes_machine(dry_run=dry_run)

    class Images(Spy):
        def images(self) -> dict[str, str]:  # type: ignore[override]
            return {VLLM_PINNED: "pulled"} if self.name == "vllm" else {}

    Lifecycle(m.ctx, [Images(m, n, steps) for n in registry().engines], benchmarks=[]).cleanup("containers")

    if dry_run:
        assert m.console.texts("info")[-1] == f"+ docker rmi {VLLM_PINNED} {VLLM_TAG}"
    else:
        assert [(run.argv, run.quiet, run.check) for run in m.commands.runs] == [
            (["docker", "rmi", VLLM_PINNED, VLLM_TAG], Quiet.ALL, False)
        ]


def test_cleanup_removes_another_image_by_its_own_name_only(steps: list[str]) -> None:
    # VLLM_IMAGE set to a tag (or any image the declarations do not pin): removed by that name alone, as the oracle
    m = yes_machine({"VLLM_IMAGE": VLLM_TAG})
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "", repeat=True)
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])

    app.lifecycle(m.ctx).cleanup("containers")

    assert ["docker", "rmi", VLLM_TAG] in [run.argv for run in m.commands.runs]
    assert not any(VLLM_PINNED in run.argv for run in m.commands.runs)


def test_cleanup_removes_a_pinned_reference_the_user_set_by_that_name_only(steps: list[str]) -> None:
    # review of Task 24, F5: VLLM_IMAGE set to the pinned reference is a setting like any other, used as given: the
    # oracle removes that name alone, and so does the package (the tag goes only with the declared default, which
    # the Bash tool pulled by that tag); a tag moved to another image is left alone
    m = yes_machine({"VLLM_IMAGE": VLLM_PINNED})
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "", repeat=True)
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])

    app.lifecycle(m.ctx).cleanup("containers")

    removals = [run.argv for run in m.commands.runs if run.argv[:2] == ["docker", "rmi"]]
    assert ["docker", "rmi", VLLM_PINNED] in removals
    assert not any(VLLM_TAG in argv for argv in removals)


@pytest.mark.parametrize(("answer", "level"), [("1", "stop"), ("4", "all"), ("9", None), (None, None)])
def test_cleanup_without_a_level_asks_for_one(answer: str | None, level: str | None, steps: list[str]) -> None:
    m = yes_machine()
    m.console.script_ask("Level [1-4]: ", answer)

    status = Lifecycle(m.ctx, spies(m, steps)).cleanup()

    assert m.console.texts("info")[:1] == ["  1) stop      stop model servers"]
    assert status == (1 if answer is None else 0)  # read fails at the end of the input: set -e, status 1
    assert ("stop_all" in steps) == (level is not None)


@pytest.mark.parametrize("level", [None, ""])
def test_cleanup_with_no_or_an_empty_level_shows_the_oracles_menu(level: str | None, steps: list[str]) -> None:
    # `local level="${1:-}"; if [ -z "$level" ]` (spark-llm.sh 1828-1829): `cleanup ""` asks too; at the end of the
    # input its read fails and set -e ends the run, status 1
    m = machine()
    m.console.script_ask("Level [1-4]: ", None)
    [(status, oracle)] = oracle_calls([f"cleanup {'' if level is None else chr(34) * 2} < /dev/null"])

    assert Lifecycle(m.ctx, spies(m, steps)).cleanup(level) == status == 1
    assert m.console.texts("info") == oracle.replace(ORACLE_BASE, str(HOME)).split("\n")
    assert steps == []


# ---------------------------------------------------------------- every level, with every benchmark's part (Task 22)


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize("level", ["containers", "weights", "all"])
def test_cleanup_beyond_stop_does_every_benchmarks_part(level: str, dry_run: bool) -> None:
    # Cybench's part (spark-llm.sh 1845-1847) is wired, so no level refuses any more (the transitional refusal of
    # Tasks 20-21, cleanup-levels-benchmark-unwired, is gone): stop_all, Cybench's containers and network, every
    # image with Cybench's last, then the level's own removals
    m = yes_machine(dry_run=dry_run)
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "llm-cybertiel\ncybench\n", repeat=True)
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"])
    m.files.add_file(HOME / ".active", "cybertiel llamacpp 0.0.0.0\n")

    assert app.lifecycle(m.ctx).cleanup(level) == 0

    done = (
        [line.removeprefix("+ ") for line in m.console.texts("info") if line.startswith("+ ")]
        if dry_run
        else [" ".join(run.argv) for run in m.commands.runs]
    )
    assert done[:3] == ["docker rm -f llm-cybertiel", "docker rm -f cybench", "docker network rm shared_net"]
    cybench = registry().benchmarks["cybench"].images["agent"]  # pinned by digest: removed with its tag (Task 24)
    assert done[3].startswith("docker rmi ") and f"docker rmi {cybench} cybench/cybench:latest" in done
    removals = {"containers": [], "weights": ["rm -rf"], "all": ["rm -rf", "rm -rf"]}[level]
    assert [line.split(" /")[0] for line in done if line.startswith("rm -rf")] == removals


# ---------------------------------------------------------------- cleanup all: the resolved state folder (F1, F8)

WORK = Path("/work/proj")


def guarded_machine(env: dict[str, str], monkeypatch: pytest.MonkeyPatch, *, cwd: Path | None = WORK) -> Machine:
    """A machine whose run started in `cwd` (None: a folder that is gone), with /data/h a link to /home and the
    folders the cases name."""

    def getcwd() -> str:
        if cwd is None:
            raise FileNotFoundError(2, "No such file or directory")
        return str(cwd)

    monkeypatch.setattr(os, "getcwd", getcwd)
    m = machine({"PATH": "/usr/bin", **env})
    object.__setattr__(m.console, "_yes", True)
    for folder in (WORK, USER, Path("/srv/spark-llm")):
        m.files.add_dir(folder)
    m.files.add_symlink(Path("/data/h"), Path("/home"))
    return m


@pytest.mark.parametrize(
    ("spark_llm_home", "home", "shown", "reason"),
    [
        (".", "/home/ada", "/work/proj", "it is the current folder (/work/proj)"),
        ("/work/proj/.", "/home/ada", "/work/proj", "it is the current folder (/work/proj)"),
        ("..", "/home/ada", "/work/proj/..", "it holds the current folder (/work/proj)"),
        ("/work", "/home/ada", "/work", "it holds the current folder (/work/proj)"),
        ("/home/ada/..", "/home/ada", "/home/ada/..", "it holds your home folder (/home/ada)"),
        ("/home/ada/../ada", "/home/ada", "/home/ada/../ada", "it is your home folder (/home/ada)"),
        ("/data/h/ada", "/home/ada", "/data/h/ada", "it is your home folder (/home/ada)"),
        ("/home/ada", "/data/h/ada", "/home/ada", "it is your home folder (/home/ada)"),
        ("/data/h", "/home/ada", "/data/h", "it holds your home folder (/home/ada)"),
        ("/srv/..", "/home/ada", "/srv/..", "it is the root folder"),
    ],
)
def test_cleanup_all_refuses_a_state_folder_that_resolves_to_root_home_or_the_current_folder(
    spark_llm_home: str, home: str, shown: str, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The oracle's guard compares text only (`${BASE%/}` with `${HOME%/}`), so `$HOME/..`, a home reached through a
    # linked parent folder, `.` and the current folder's parents pass it and `rm -rf` takes the folder (GNU and BSD
    # rm refuse only a last part `.` or `..`). The package resolves the state folder (Files.resolve) and refuses
    # those too, after the oracle's own guard (listed: differences.toml, cleanup-all-resolved-guard).
    m = guarded_machine({"SPARK_LLM_HOME": spark_llm_home, "HOME": home}, monkeypatch)

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, spies(m, [])).cleanup("all")

    assert str(raised.value) == f"refusing to delete '{shown}': {reason}: point SPARK_LLM_HOME at a folder of its own"
    assert m.commands.calls == [] and m.console.lines == []


@pytest.mark.parametrize(
    ("spark_llm_home", "cwd"),
    [("/srv/spark-llm", WORK), ("/work/proj/spark-llm", WORK), ("/work", None), ("/srv/spark-llm/.", WORK)],
    ids=["elsewhere", "under the current folder", "current folder gone", "a dot part"],
)
def test_cleanup_all_goes_on_for_a_folder_of_its_own(
    spark_llm_home: str, cwd: Path | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A folder that is not /, the home or one of its parents, nor the current folder or one of its parents (only
    # when the current folder can be read: Settings.folder), is deleted as the oracle deletes it.
    m = guarded_machine({"SPARK_LLM_HOME": spark_llm_home, "HOME": "/home/ada"}, monkeypatch, cwd=cwd)
    base = str(m.ctx.paths.home)
    contents = [str(path) for path in m.files.glob(m.ctx.paths.home, "*")] or [f"{base}/*"]
    m.commands.answer(["du", "-sh", base, *contents], "")

    assert Lifecycle(m.ctx, spies(m, [])).cleanup("all") == 0

    assert [" ".join(run.argv) for run in m.commands.runs][-1] == f"rm -rf {base}"


def test_the_oracles_own_guard_comes_first() -> None:
    # `case "${BASE%/}" in ""|"${HOME%/}")`: its message, not the resolved guard's, for the home itself
    m = machine({"SPARK_LLM_HOME": "/home/ada", "HOME": "/home/ada"})
    m.files.add_dir(USER)

    with pytest.raises(SparkLlmError, match=r"^refusing to delete '/home/ada': point SPARK_LLM_HOME at a folder of "
                                            r"its own$"):  # fmt: skip
        Lifecycle(m.ctx, spies(m, [])).cleanup("all")


# ---------------------------------------------------------------- what cleanup's rm -rf may take (checkpoint 4, F1)


def answer_usage(m: Machine) -> None:
    """Answer cleanup's `du -sh "$BASE" "$BASE"/*` with nothing."""
    base = str(m.ctx.paths.home)
    contents = [str(path) for path in m.files.glob(m.ctx.paths.home, "*")] or [f"{base}/*"]
    m.commands.answer(["du", "-sh", base, *contents], "")


def planted(m: Machine, steps: list[str], folder: Path) -> list[Engine]:
    """Every engine a spy, polystrata's weight_dirs() giving `folder`."""

    class Planted(Spy):
        def weight_dirs(self) -> list[Path]:
            return [folder] if self.name == "polystrata" else []

    return [Planted(m, name, steps) for name in m.ctx.registry.engines]


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize("level", ["weights", "all"])
@pytest.mark.parametrize(
    "folder",
    [HOME, Path("polystrata-data"), Path("."), Path(""), Path("/"), USER, HOME / "x" / "..", HOME / ".." / "other",
     HOME.parent, Path("/srv/elsewhere")],
    ids=["the state folder", "relative", "dot", "empty", "root", "the home", "a dot-dot part", "up and over",
         "its parent", "elsewhere"],
)  # fmt: skip
def test_cleanup_refuses_to_remove_a_folder_not_strictly_below_the_state_folder(
    folder: Path, level: str, dry_run: bool, steps: list[str]
) -> None:
    # The oracle's rm -rf names models and its engines' weight folders by hand (spark-llm.sh 1850); the package takes
    # them from every engine's weight_dirs(), so an engine that returns, as written, the state folder, a relative or
    # empty path, a `..` part or one outside it is a bug, refused before anything is shown, asked, stopped or removed.
    m = yes_machine(dry_run=dry_run)

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, planted(m, steps, folder)).cleanup(level)

    assert str(raised.value) == (
        f"internal: cleanup {level} would remove '{folder}', which is not a folder inside the state folder '{HOME}'"
    )
    assert steps == [] and m.commands.calls == [] and m.console.lines == []


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize("level", ["weights", "all"])
@pytest.mark.parametrize("folder", [HOME / "out" / "models", HOME / "deep" / "out" / "models"],
                         ids=["through a link out", "through a nested link out"])  # fmt: skip
def test_cleanup_removes_a_folder_below_the_state_folder_that_a_link_leads_out_as_the_oracle_does(
    folder: Path, level: str, dry_run: bool, steps: list[str]
) -> None:
    # A folder whose path is strictly below the state folder but which a link on the way leads elsewhere (an owner who
    # moved an engine's folder to another disk and left a link) is removed as the oracle removes it: `rm -rf` of the
    # path, which takes what the link leads to (checkpoint 5, F2)
    m = yes_machine(dry_run=dry_run)
    m.files.add_symlink(HOME / "out", Path("/srv"))
    m.files.add_dir(HOME / "deep")
    m.files.add_symlink(HOME / "deep" / "out", Path("/srv"))
    answer_usage(m)

    assert Lifecycle(m.ctx, planted(m, steps, folder)).cleanup(level) == 0

    removal = f"rm -rf {HOME}/models {folder}"
    done = [line.removeprefix("+ ") for line in m.console.texts("info") if line.startswith("+ rm")] if dry_run else [
        " ".join(run.argv) for run in m.commands.runs
    ]  # fmt: skip
    assert done[:1] == [removal]


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize("level", ["weights", "all"])
@pytest.mark.parametrize(
    ("link", "to", "name", "reason"),
    [
        ("out", "/home", "ada", f"your home folder ({USER})"),
        ("out", "/", "home", "a parent of your home folder (/home)"),
        ("deep/out", USER, "spark-llm", f"the state folder ({HOME})"),
        ("out", "/srv", "x", None),  # elsewhere: removed, above
    ],
    ids=["the home", "a parent of the home", "the state folder", "elsewhere"],
)
def test_cleanup_refuses_a_folder_a_link_leads_to_a_folder_it_must_never_remove(
    link: str, to: str, name: str, reason: str | None, level: str, dry_run: bool, steps: list[str]
) -> None:
    # ... unless it resolves to the root folder, the resolved home, a parent of the home or of the state folder, or the
    # state folder itself: a user-facing refusal that names the link (not `internal:`: the owner made the link),
    # before anything is shown, asked, stopped or removed (differences.toml, cleanup-linked-folder; checkpoint 5, F2)
    m = yes_machine(dry_run=dry_run)
    m.files.add_dir(HOME / "deep")
    m.files.add_symlink(HOME / link, Path(to))
    folder = HOME / link / name
    if reason is None:
        answer_usage(m)
        assert Lifecycle(m.ctx, planted(m, steps, folder)).cleanup(level) == 0
        return

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, planted(m, steps, folder)).cleanup(level)

    assert str(raised.value) == (
        f"refusing to delete '{folder}': through the link '{HOME / link}' it is {reason}: point the link at a folder "
        "of its own"
    )
    assert steps == [] and m.commands.calls == [] and m.console.lines == []


def test_cleanup_refuses_a_folder_a_link_leads_to_a_parent_of_the_state_folder() -> None:
    m = yes_machine({"SPARK_LLM_HOME": "/srv/cache/spark-llm"})
    base = Path("/srv/cache/spark-llm")
    m.files.add_dir(base)
    m.files.add_symlink(base / "box", Path("/srv"))
    folder = base / "box" / "cache"

    with pytest.raises(SparkLlmError) as raised:
        Lifecycle(m.ctx, planted(m, [], folder)).cleanup("weights")

    assert str(raised.value) == (
        f"refusing to delete '{folder}': through the link '{base / 'box'}' it is a parent of the state folder "
        "(/srv/cache): point the link at a folder of its own"
    )


@pytest.mark.parametrize("level", ["weights", "all"])
def test_cleanup_removes_a_weight_folder_that_is_a_link_out_of_the_state_folder(level: str, steps: list[str]) -> None:
    # rm -rf removes a link it is given, never what it leads to (as `rm -rf "$MODELS"` does when models is a link
    # to another disk): only the folders on the way are resolved.
    m = yes_machine()
    m.files.add_symlink(HOME / "models", Path("/mnt/disk/models"))
    m.files.add_symlink(HOME / "polystrata-data", Path("/"))
    answer_usage(m)

    assert Lifecycle(m.ctx, planted(m, steps, HOME / "polystrata-data")).cleanup(level) == 0

    assert [" ".join(run.argv) for run in m.commands.runs][:1] == [f"rm -rf {HOME}/models {HOME}/polystrata-data"]


def test_cleanup_checks_against_the_state_folder_as_it_is_spelled_and_as_it_resolves(steps: list[str]) -> None:
    # SPARK_LLM_HOME keeps a `..` part (Settings.from_env removes none): its folders are below it as written, and
    # resolved below the folder it resolves to.
    m = yes_machine({"SPARK_LLM_HOME": f"{USER}/x/../spark-llm"})
    m.files.add_dir(USER / "x")
    home = m.ctx.paths.home
    answer_usage(m)

    assert Lifecycle(m.ctx, planted(m, steps, home / "polystrata-data")).cleanup("weights") == 0

    assert [" ".join(run.argv) for run in m.commands.runs] == [f"rm -rf {home}/models {home}/polystrata-data"]


# ---------------------------------------------------------------- the real vllm-myllmbox engine (checkpoint 5, F2)


def oracle_weights(base: Path) -> str:
    """The oracle's weights removal for the state folder `base`: `rm -rf "$BASE/models" "$PS_DATA" "$VF_HF"
    "$VM_DIR/models" "$VM_DIR/cache"` (spark-llm.sh 1850), from its own constants."""
    removal = 'printf "%s\\n" "$BASE/models" "$PS_DATA" "$VF_HF" "$VM_DIR/models" "$VM_DIR/cache"'
    [(status, words)] = oracle_calls([removal])
    assert status == 0
    return "rm -rf " + " ".join(words.replace(ORACLE_BASE, str(base)).split("\n"))


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
def test_a_linked_myllmbox_folder_is_cleaned_up_as_the_oracle_cleans_it_up(dry_run: bool) -> None:
    # vllm-myllmbox's weight folders are <state folder>/myllmbox/models and .../cache; an owner who moved myllmbox to
    # another disk and left a link at its name gets the oracle's `rm -rf` of the two paths, through the link
    m = yes_machine(dry_run=dry_run)
    m.files.add_dir(Path("/nvme/myllmbox/models"))
    m.files.add_dir(Path("/nvme/myllmbox/cache"))
    m.files.add_symlink(HOME / "myllmbox", Path("/nvme/myllmbox"))
    answer_usage(m)
    m.commands.answer(["docker", "ps", "-a", "--format", "{{.Names}}"], "", repeat=True)
    m.commands.answer(["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"], repeat=True)

    assert app.lifecycle(m.ctx).cleanup("weights") == 0

    done = [line.removeprefix("+ ") for line in m.console.texts("info") if line.startswith("+ rm")] if dry_run else [
        " ".join(run.argv) for run in m.commands.runs if run.argv[0] == "rm"
    ]  # fmt: skip
    assert done == [oracle_weights(HOME)]
    assert f"{HOME}/myllmbox/models {HOME}/myllmbox/cache" in done[0]


@pytest.mark.parametrize(
    ("env", "link_to", "reason"),
    [
        ({"SPARK_LLM_HOME": "/srv/cache/spark-llm"}, "/srv", "a parent of the state folder (/srv/cache)"),
        ({"SPARK_LLM_HOME": "/srv/spark-llm", "HOME": "/home/cache"}, "/home", "your home folder (/home/cache)"),
    ],
    ids=["a parent of the state folder", "the home"],
)
def test_a_myllmbox_link_that_would_remove_a_folder_it_must_never_is_refused(
    env: dict[str, str], link_to: str, reason: str
) -> None:
    m = yes_machine(env)
    base = m.ctx.paths.home
    m.files.add_dir(base)
    m.files.add_dir(Path(env.get("HOME", str(USER))))
    m.files.add_symlink(base / "myllmbox", Path(link_to))

    with pytest.raises(SparkLlmError) as raised:
        app.lifecycle(m.ctx).cleanup("weights")

    assert str(raised.value) == (
        f"refusing to delete '{base}/myllmbox/cache': through the link '{base}/myllmbox' it is {reason}: point the "
        "link at a folder of its own"
    )
    assert m.commands.calls == [] and m.console.lines == []
