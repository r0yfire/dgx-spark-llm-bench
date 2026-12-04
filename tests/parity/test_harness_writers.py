"""The writing tools fail closed, every case-folder check is physical as well as lexical (a link made inside the case
folder that points out cannot carry a write, a log, a folder, a PID file or a program out), and the package side may
not use the oracle's unsandboxed `python3 -`/`python3 -c` passthrough. Each refusal is a harness error (the case
fails) and leaves the outside folder exactly as it was. They need the Spark (tools/gate.sh --spark).
"""

import os
import stat
from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.adapters import LinuxProcesses, SubprocessCommands, SystemClock, TerminalConsole
from spark_llm.environment import Environment
from spark_llm.errors import CommandFailed
from spark_llm.settings import Settings
from tests.parity import cases, harness, materialize, package_runner, world


def state(folder: Path) -> dict[str, tuple[str, int, str]]:
    """Every entry of `folder`: its type, mode and contents (a link's target)."""
    found = {}
    for path in sorted(folder.rglob("*")):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            found[str(path)] = ("link", 0, os.readlink(path))
        elif stat.S_ISDIR(info.st_mode):
            found[str(path)] = ("dir", stat.S_IMODE(info.st_mode), "")
        else:
            found[str(path)] = ("file", stat.S_IMODE(info.st_mode), path.read_text())
    found[str(folder)] = ("dir", stat.S_IMODE(folder.stat().st_mode), "")
    return found


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "victim").write_text("keep me\n")
    (folder / "victim").chmod(0o644)
    return folder


def oracle_refuses(script: str, tmp_path: Path, outside: Path, scenario: str = "empty-home") -> None:
    before = state(outside)
    case = cases.Case(scenario=scenario, action="eval", args=(script.replace("{OUT}", str(outside)),))
    with pytest.raises(harness.HarnessError, match="harness: "):
        harness.run_bash(case, tmp_path / "work").check()
    assert state(outside) == before


# ---------------------------------------------------------------- the writers fail closed

WRITER_ESCAPES = {
    "cp -t": "cp -t {OUT} x1.txt",
    "cp --target-directory=": "cp --target-directory={OUT} x1.txt",
    "cp -t --": "cp -t {OUT} -- x1.txt",
    "cp -s": "cp -s {OUT}/victim lnk",
    "ln -t": "ln -t {OUT} x1.txt",
    "ln --target-directory=": "ln --target-directory={OUT} x1.txt",
    "mv --target-directory=": "mv --target-directory={OUT} x1.txt",
    "mv -tDIR": "mv -t{OUT} x1.txt",
    "chmod -w": "chmod -w {OUT}/victim",
    "chmod -r": "chmod -r {OUT}/victim",
    "chmod --reference=": "chmod --reference=x1.txt {OUT}/victim",
    "mktemp TEMPLATE": "mktemp {OUT}/tXXXXXX",
    "mktemp -p": "mktemp -p {OUT}",
    "mktemp --tmpdir=": "mktemp --tmpdir={OUT}",
    "mktemp -d TEMPLATE": "mktemp -d {OUT}/dXXXX",
    "touch -r": "touch -r x1.txt {OUT}/victim",
    "rm unknown option": "rm --no-preserve-root -f {OUT}/victim",
    "mkdir -m": "mkdir -m 777 {OUT}/d",
    "tee -p": "printf x | tee -p {OUT}/victim",
    # a link made inside the case folder (allowed), then a write through it (refused)
    "touch through a link": "ln -s {OUT} l && touch l/ran",
    "cp onto a link": "ln -s {OUT}/victim lnk && cp x1.txt lnk",
    "tee through a link": "ln -s {OUT}/victim lnk && tee lnk < x1.txt",
    "mkdir through a link": "ln -s {OUT} l && mkdir -p l/d",
    "mv into a link": "ln -s {OUT} l && mv x1.txt l/",
    "rm through a link": "ln -s {OUT} l && rm -f l/victim",
    "chmod through a link": "ln -s {OUT}/victim lnk && chmod 600 lnk",
    "ln into a linked folder": "ln -s {OUT} l && ln -s /x l/new",
}


@pytest.mark.parametrize("script", list(WRITER_ESCAPES.values()), ids=list(WRITER_ESCAPES))
def test_writers_refuse_every_escaping_form(script: str, tmp_path: Path, outside: Path) -> None:
    oracle_refuses(script, tmp_path, outside)


def test_writers_keep_the_oracles_own_forms(tmp_path: Path) -> None:
    # spark-llm.sh 205, 249, 409, 504, 608, 623, 627, 634, 706, 802, 1096, 1101, 1132, 1189, 1190, 1771, 1790, 1850;
    # aider-polyglot.sh 223, 233, 252, 258, 268 (mktemp with no argument: its file is in the case's TMPDIR)
    script = "\n".join(
        [
            "mkdir -p {BASE}/models {BASE}/logs a/b",
            "printf x > a/f && cp a/f a/b/g && cp a/f a/b/ && cp -r a/. c/",
            "mv a/f a/h && mv c d",
            "ln -s /src/model.safetensors a/link && ln -s ../a/h d/rel",
            "ln -sfn {BASE}/models a/m && ln -sfn {BASE}/logs a/m",
            "touch a/.prepared && printf y | tee -a a/log >/dev/null && printf z | tee a/total >/dev/null",
            't=$(mktemp) && mv "$t" a/settings.yml',
            "rm -f a/h && rm -rf d && rm -f a/missing",
        ]
    )
    result = harness.run_bash(cases.Case(scenario="empty-home", action="eval", args=(script,)), tmp_path).check()
    assert result.status == 0, result.describe()
    assert result.tree["{WORK}/a/link"]["target"] == "/src/model.safetensors"  # a link may point out
    assert result.tree["{WORK}/a/m"]["target"] == "{BASE}/logs"
    assert result.tree["{WORK}/a/log"]["content"] == "y" and result.tree["{WORK}/a/settings.yml"]["change"] == "added"


# ---------------------------------------------------------------- physical containment on the oracle side


ORACLE_LINK_ESCAPES = {
    "launch PID file through a link": (
        "ln -s {OUT} l && native_launch {WORK}/l/x.pid {BASE}/logs/x.log env -C {BASE} /bin/true"
    ),
    "launch log through a link": "ln -s {OUT} l && native_launch {BASE}/x.pid {WORK}/l/x.log env -C {BASE} /bin/true",
    "launch folder through a link": "ln -s {OUT} l && cd l && native_launch {BASE}/x.pid {BASE}/logs/x.log /bin/true",
    "env -C through a link": "ln -s / root && env -C root usr/bin/touch {OUT}/ran",
    "env program through a link": "ln -s /usr/bin b && env {WORK}/b/touch {OUT}/ran",
    "env program that is a link out": "ln -s /usr/bin/touch t && env {WORK}/t {OUT}/ran",
}


@pytest.mark.parametrize("script", list(ORACLE_LINK_ESCAPES.values()), ids=list(ORACLE_LINK_ESCAPES))
def test_the_oracle_side_refuses_what_a_link_inside_would_carry_out(script: str, tmp_path: Path, outside: Path) -> None:
    oracle_refuses(script, tmp_path, outside, scenario="installed")


# ---------------------------------------------------------------- physical containment on the package side


def package_side(tmp_path: Path, outside: Path) -> materialize.Side:
    side = materialize.Side(tmp_path / "package")
    for folder in (side.base / "logs", side.work, side.trace, side.tools):
        folder.mkdir(parents=True)
    (side.work / "out").symlink_to(outside)  # a link made inside the case folder that points out
    (side.tools / "mark").symlink_to(world.system_tool("touch"))  # an allowed tool (a link out, by design)
    return side


def test_package_files_refuse_a_write_through_a_link_inside(tmp_path: Path, outside: Path) -> None:
    side = package_side(tmp_path, outside)
    files = package_runner.GuardedFiles(side)
    before = state(outside)
    link = side.work / "out"
    for change in (
        lambda: files.write_text(link / "victim", "lost\n"),
        lambda: files.write_text(link / "ran", "x"),
        lambda: files.mkdir(link / "d"),
        lambda: files.remove(link / "victim"),
        lambda: files.remove_tree(link / "victim"),
        lambda: files.rename(side.work / "nothing", link / "ran"),
        lambda: files.chmod(link / "victim", 0o600),
        lambda: files.symlink(Path("/x"), link / "new"),
    ):
        with pytest.raises(PermissionError):
            change()
    assert state(outside) == before
    assert side.errors.read_text().count("harness: ") == 8
    files.symlink(Path("/src/model.safetensors"), side.work / "fine")  # a link may still point out
    assert os.readlink(side.work / "fine") == "/src/model.safetensors"


def test_package_commands_refuse_a_log_folder_or_program_through_a_link_inside(tmp_path: Path, outside: Path) -> None:
    side = package_side(tmp_path, outside)
    (side.work / "bin").symlink_to("/usr/bin")
    env = Environment({"PATH": str(side.tools)})
    commands = package_runner.GuardedCommands(SubprocessCommands(env), env, side)
    before = state(outside)

    with pytest.raises(CommandFailed):
        commands.run(["mark", str(side.work / "inside-ok")], log=side.work / "out" / "victim")
    assert commands.query(["mark", "ran"], cwd=side.work / "out").returncode == 126
    assert commands.query([str(side.work / "bin" / "touch"), str(outside / "ran")]).returncode == 126

    assert state(outside) == before
    assert not (side.work / "inside-ok").exists()
    assert side.errors.read_text().count("harness: ") == 3
    assert commands.query(["mark", str(side.work / "inside-ok")]).returncode == 0  # the tools' own links still run


@pytest.mark.parametrize("through", ["pid_file", "log", "cwd"])
def test_package_launch_refuses_a_path_through_a_link_inside(through: str, tmp_path: Path, outside: Path) -> None:
    side = package_side(tmp_path, outside)
    inner = LinuxProcesses(SubprocessCommands(Environment({"PATH": "/nonexistent"})), package_runner.GuardedFiles(side),
                           SystemClock(), TerminalConsole(yes=True), dry_run=False)  # fmt: skip
    processes = package_runner.RecordingProcesses(inner, side, dry_run=False)
    where = {"pid_file": side.base / "x.pid", "log": side.base / "logs/x.log", "cwd": side.work}
    where[through] = side.work / "out" if through == "cwd" else side.work / "out" / "victim"
    before = state(outside)

    with pytest.raises(PermissionError):
        processes.launch(["/x/server"], cwd=where["cwd"], env=Environment(), pid_file=where["pid_file"],
                         log=where["log"])  # fmt: skip

    assert state(outside) == before
    assert list(side.trace.iterdir()) == []
    assert "harness: " in side.errors.read_text()


# ---------------------------------------------------------------- python3 - and -c: the oracle's only


PYTHON_FORMS = {
    "python3 -c": ["python3", "-c", "open('{OUT}/ran', 'w')"],
    "python3 -": ["python3", "-"],
    "python3 -I -c": ["python3", "-I", "-c", "open('{OUT}/ran', 'w')"],
    "env python3 -c": ["env", "python3", "-c", "open('{OUT}/ran', 'w')"],
}


@pytest.mark.parametrize("argv", list(PYTHON_FORMS.values()), ids=list(PYTHON_FORMS))
def test_the_package_side_may_not_run_python3_stdin_or_c(
    argv: list[str], tmp_path: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def main(args: list[str], *, env: dict[str, str], ports: cli.PortsFactory) -> int:
        settings = Settings.from_env(env, yes=False, dry_run=False)
        ports(settings).commands.query([a.replace("{OUT}", str(outside)) for a in argv],
                                       input="open('" + str(outside / "ran") + "', 'w')\n")  # fmt: skip
        return 0

    monkeypatch.setattr(package_runner, "_main", main)
    before = state(outside)
    with pytest.raises(harness.HarnessError, match=r"harness: .*python3"):
        package_runner.run(cases.Case(scenario="empty-home", action="list"), tmp_path).check()
    assert state(outside) == before


def test_the_oracle_side_keeps_its_python3_heredocs(tmp_path: Path) -> None:
    script = "python3 - a b <<'PY'\nimport sys\nprint(' '.join(sys.argv[1:]))\nPY\npython3 -c 'print(7)'"
    result = harness.run_bash(cases.Case(scenario="empty-home", action="eval", args=(script,)), tmp_path).check()
    assert result.stdout == "a b\n7\n"
