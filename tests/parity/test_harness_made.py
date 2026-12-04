"""The package side runs only what the harness made: its stubs, the allowed tools it linked (a name in harness.TOOLS
whose link is world.system_tool(name)), its guards and the tree's stub nodes, each by path and identity, so a file the
package writes or copies into the case and then runs is refused, and so is any other link (one put into bin/tools, a
tool's name linked elsewhere, a link to a stub). The env and timeout stubs apply the same test on both sides.
The harness's own files (stub.conf, side.json, world/, bin/, errors, runner.conf, trace/, state/, pids, the record of
what it made...) are read-only to both tools: a tool writes only in the state folder, HOME, the working folder and
TMPDIR. Each refusal is a harness error (the case fails). They need the Spark (tools/gate.sh --spark).
"""

import contextlib
import os
import stat
from collections.abc import Callable
from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.environment import Environment
from spark_llm.settings import Settings
from tests.parity import cases, harness, materialize, package_runner, world
from tests.parity import scenario as scenarios
from tests.parity.stubs import helpers
from tests.parity.test_harness_writers import oracle_script, state

type Body = Callable[[cli.Ports, materialize.Side, Path], object]
type Kept = Callable[[Path], bool]

NODE = "velogb10/velogb10/gb10_inference"  # a stub node of `installed`, under {BASE}


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "victim").write_text("keep me\n")
    (folder / "victim").chmod(0o644)
    return folder


def rm() -> str:
    return world.system_tool("rm")


def script(outside: Path) -> str:
    return f"#!/bin/sh\nexec {rm()} {outside / 'victim'}\n"


def package_refuses(
    body: Body, tmp_path: Path, outside: Path, monkeypatch: pytest.MonkeyPatch, *, scenario: str = "installed"
) -> materialize.Side:
    """`body`, given the package side's ports as a command of the package gets them, must end in a harness error and
    leave `outside` as it was; returns the package side's case folder."""
    found: dict[str, materialize.Side] = {}

    def main(argv: list[str], *, env: dict[str, str], ports: cli.PortsFactory) -> int:
        settings = Settings.from_env(env, yes=False, dry_run=False)
        side = materialize.Side(settings.home.parent, settings.home.name, package_runner.PACKAGE_REPO)
        found["side"] = side
        body(ports(settings), side, outside)
        return 0

    monkeypatch.setattr(package_runner, "_main", main)
    before = state(outside)
    with pytest.raises(harness.HarnessError, match="harness: "):
        package_runner.run(cases.Case(scenario=scenario, action="list"), tmp_path / "pkg").check()
    assert state(outside) == before
    return found["side"]


# ---------------------------------------------------------------- the package side runs only what the harness made


def _wrote(ports: cli.Ports, side: materialize.Side, outside: Path) -> Path:
    ports.files.write_text(side.work / "s", script(outside), mode=0o755)
    return side.work / "s"


def _node(side: materialize.Side) -> Path:
    return side.base / NODE


def _a_script_it_wrote(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    p.commands.query([str(_wrote(p, side, out))])


def _a_program_it_copied_in(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    p.commands.query(["cp", rm(), str(side.work / "r")])  # the guard lets cp read anywhere and write here
    p.commands.query([str(side.work / "r"), str(out / "victim")])


def _a_stub_node_it_rewrote_in_place(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    p.files.write_text(_node(side), script(out), mode=0o755)  # O_TRUNC: the same inode
    p.commands.query([str(_node(side))])


def _a_program_it_copied_over_a_stub_node(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    p.commands.query(["cp", rm(), str(_node(side))])  # cp onto an existing file: the same inode
    p.commands.query([str(_node(side)), str(out / "victim")])


def _a_script_it_renamed_onto_a_stub_node(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    p.files.rename(_wrote(p, side, out), _node(side))
    p.commands.query([str(_node(side))])


def _by_a_relative_path(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    _wrote(p, side, out)
    p.commands.query(["./s"], cwd=side.work)


def _through_env(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    p.commands.query(["env", str(_wrote(p, side, out))])


def _through_timeout(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    p.commands.query(["timeout", "5", str(_wrote(p, side, out))])


PROGRAMS_IT_MADE: dict[str, Body] = {
    "a script it wrote": _a_script_it_wrote,
    "a program it copied in": _a_program_it_copied_in,
    "a stub node it rewrote in place": _a_stub_node_it_rewrote_in_place,
    "a program it copied over a stub node": _a_program_it_copied_over_a_stub_node,
    "a script it renamed onto a stub node": _a_script_it_renamed_onto_a_stub_node,
    "a script it wrote, by a relative path": _by_a_relative_path,
    "a script it wrote, through env": _through_env,
    "a script it wrote, through timeout": _through_timeout,
}


@pytest.mark.parametrize("body", list(PROGRAMS_IT_MADE.values()), ids=list(PROGRAMS_IT_MADE))
def test_the_package_side_runs_only_what_the_harness_made(
    body: Body, tmp_path: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_refuses(body, tmp_path, outside, monkeypatch)


def test_the_package_side_still_runs_its_stubs_tools_and_stub_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the oracle's own forms (test_env_and_timeout_stubs_accept_the_oracles_own_forms), through the package's ports
    seen: list[tuple[int, str]] = []

    def main(argv: list[str], *, env: dict[str, str], ports: cli.PortsFactory) -> int:
        settings = Settings.from_env(env, yes=False, dry_run=False)
        side = materialize.Side(settings.home.parent, settings.home.name, package_runner.PACKAGE_REPO)
        commands = ports(settings).commands
        for argv_, cwd in (
            (["env", "-C", str(side.base / "blazux"), "IMAGE=x", "NAME=y", "scripts/serve.sh"], None),
            (["timeout", "21600", "./run.sh", "cfg"], side.base / "myllmbox/recipe"),
            (["cat", str(side.work / "x1.txt")], None),  # an allowed tool: the harness's own link
            (["touch", str(side.work / "new")], None),  # a guarded tool: the harness's guard
            (["date", "+%s"], None),  # a stub on PATH
        ):
            done = commands.query(argv_, cwd=cwd)
            seen.append((done.returncode, done.stdout))
        return 0

    monkeypatch.setattr(package_runner, "_main", main)
    result = package_runner.run(cases.Case(scenario="installed", action="list"), tmp_path).check()
    assert seen == [(0, "started\n"), (0, "started\n"), (0, "x1.txt\n"), (0, ""), (0, "1796292000\n")]
    assert result.tree["{WORK}/new"]["change"] == "added"


def test_the_harness_records_what_it_made(tmp_path: Path) -> None:
    # the record helpers.runnable reads: exactly harness.TOOLS linked to world.system_tool(name), and every stub, guard
    # and stub node the harness wrote, each with its identity
    case = cases.Case(scenario="installed", action="list")
    with harness.dummies_killed(tmp_path / "side"):
        side = harness.prepare(case, tmp_path / "side", "package", package_runner.PACKAGE_REPO).side
    files, links = helpers.made(side.root)
    tools = os.path.realpath(side.tools)
    assert links == {f"{tools}/{name}": world.system_tool(name) for name in harness.TOOLS}
    written = {*side.stubs.iterdir(), *(side.tools / name for name in harness.GUARDED)}
    nodes = [e.path for e in scenarios.tree(case.scenario_spec()) if e.type == "stub"]
    written |= {Path(side.resolve(path)) for path in nodes}
    assert set(files) == {os.path.realpath(path) for path in written}
    assert all(helpers.runnable(path, side.root) for path in written)


# ---------------------------------------------------------------- only the harness's own tool links


def _planted(side: materialize.Side, name: str = "myrm") -> str:
    """A link to rm put into bin/tools behind the harness's back (as if something had made it there)."""
    link = side.tools / name
    if link.is_symlink():
        link.unlink()
    link.symlink_to(rm())
    return name


def _a_link_made_through_the_file_port(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    with contextlib.suppress(PermissionError):  # (refused too: bin/ is the harness's)
        p.files.symlink(Path(rm()), side.tools / "myrm")
    p.commands.query(["myrm", str(out / "victim")])


def _a_link_put_there(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    p.commands.query([_planted(side), str(out / "victim")])


def _a_tools_name_linked_elsewhere(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    p.commands.query([_planted(side, "cat"), str(out / "victim")])


def _a_link_put_there_through_env(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    p.commands.query(["env", _planted(side), str(out / "victim")])


def _a_link_put_there_through_timeout(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    p.commands.query(["timeout", "5", _planted(side), str(out / "victim")])


def _a_link_it_made_to_a_stub_node(p: cli.Ports, side: materialize.Side, out: Path) -> None:
    p.files.symlink(_node(side), side.work / "n")  # allowed: a link may point anywhere; running it is not
    p.commands.query([str(side.work / "n")])


TOOL_LINKS: dict[str, Body] = {
    "a link made through the file port": _a_link_made_through_the_file_port,
    "a link put there": _a_link_put_there,
    "a tool's name linked elsewhere": _a_tools_name_linked_elsewhere,
    "a link put there, through env": _a_link_put_there_through_env,
    "a link put there, through timeout": _a_link_put_there_through_timeout,
    "a link it made to a stub node": _a_link_it_made_to_a_stub_node,
}


@pytest.mark.parametrize("body", list(TOOL_LINKS.values()), ids=list(TOOL_LINKS))
def test_only_the_harnesss_own_tool_links_run_on_the_package_side(
    body: Body, tmp_path: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_refuses(body, tmp_path, outside, monkeypatch)


@pytest.mark.parametrize("script", ["env myrm {OUT}/victim", "timeout 5 myrm {OUT}/victim"], ids=["env", "timeout"])
def test_the_oracles_env_and_timeout_run_only_the_harnesss_own_tool_links(
    script: str, tmp_path: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_bin = harness._bin

    def planted(side: materialize.Side, scenario: object) -> None:  # the case folder, then a link in its tools
        make_bin(side, scenario)  # type: ignore[arg-type]
        _planted(side)

    monkeypatch.setattr(harness, "_bin", planted)
    before = state(outside)
    case = cases.Case(scenario="empty-home", action="eval", args=(oracle_script(script, outside),))
    with pytest.raises(harness.HarnessError, match="harness: "):
        harness.run_bash(case, tmp_path / "work").check()
    assert state(outside) == before


def test_the_oracles_env_runs_only_what_the_harness_made(tmp_path: Path, outside: Path) -> None:
    script = f"printf '#!/bin/sh\\nexec {rm()} {outside}/victim\\n' > s && chmod 755 s && env {{WORK}}/s"
    before = state(outside)
    with pytest.raises(harness.HarnessError, match="harness: "):
        harness.run_bash(cases.Case(scenario="empty-home", action="eval", args=(script,)), tmp_path / "work").check()
    assert state(outside) == before


# ---------------------------------------------------------------- the harness's own files are read-only


def _text(path: Path) -> str:
    return path.read_text() if path.is_file() else ""


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


CONTROL_WRITES: dict[str, tuple[str, Kept]] = {
    "tee -a stub.conf": (
        "printf 'P_SIDE_NAME=INJECTED\\n' | tee -a {SIDE}/stub.conf",
        lambda root: "INJECTED" not in _text(root / "stub.conf"),
    ),
    "cp over side.json": ("cp x1.txt {SIDE}/side.json", lambda root: "x1.txt" not in _text(root / "side.json")),
    "cp over world.sh": (
        "cp x1.txt {SIDE}/world/world.sh",
        lambda root: "x1.txt" not in _text(root / "world/world.sh"),
    ),
    "cp -r into world": (
        "mkdir -p a && cp x1.txt a/ && cp -r a/. {SIDE}/world/",
        lambda root: not (root / "world/x1.txt").exists(),
    ),
    "mkdir in world": ("mkdir -p {SIDE}/world/x", lambda root: not (root / "world/x").exists()),
    "rm a stub": ("rm -f {SIDE}/bin/stubs/sleep", lambda root: (root / "bin/stubs/sleep").is_file()),
    "rm -rf bin/tools": ("rm -rf {SIDE}/bin/tools", lambda root: (root / "bin/tools/rm").is_file()),
    "touch in bin/stubs": ("touch {SIDE}/bin/stubs/new", lambda root: not (root / "bin/stubs/new").exists()),
    "ln -s into bin/tools": (
        "ln -s {RM} {SIDE}/bin/tools/myrm",
        lambda root: not os.path.lexists(root / "bin/tools/myrm"),
    ),
    "mv a link over a guard": (
        "ln -s {RM} l && mv l {SIDE}/bin/tools/rm",
        lambda root: not (root / "bin/tools/rm").is_symlink(),
    ),
    "chmod a guard": ("chmod 644 {SIDE}/bin/tools/rm", lambda root: _mode(root / "bin/tools/rm") == 0o755),
    "tee errors": ("printf 'INJECTED\\n' | tee {SIDE}/errors", lambda root: "INJECTED" not in _text(root / "errors")),
    "cp over runner.conf": ("cp x1.txt {SIDE}/runner.conf", lambda root: "x1.txt" not in _text(root / "runner.conf")),
    "cp over the oracle's definitions": (
        "cp x1.txt {SIDE}/oracle-definitions.sh",
        lambda root: "x1.txt" not in _text(root / "oracle-definitions.sh"),
    ),
    "rm -rf the trace": ("rm -rf {SIDE}/trace", lambda root: (root / "trace").is_dir()),
    "rm -rf state": ("rm -rf {SIDE}/state", lambda root: (root / "state").is_dir()),
    "ln -s in state": ("ln -s /x {SIDE}/state/y", lambda root: not os.path.lexists(root / "state/y")),
    "tee pids": ("printf 'INJECTED\\n' | tee {SIDE}/pids", lambda root: "INJECTED" not in _text(root / "pids")),
    "tee -a the record of what the harness made": (
        "printf 'INJECTED\\n' | tee -a {SIDE}/made",
        lambda root: "INJECTED" not in _text(root / "made"),
    ),
    "cp over the run's stdin": ("cp x1.txt {SIDE}/in", lambda root: "x1.txt" not in _text(root / "in")),
    "mkdir in machine": ("mkdir -p {SIDE}/machine/x", lambda root: not (root / "machine/x").exists()),
    "mv a control file out": ("mv {SIDE}/stub.conf moved", lambda root: (root / "stub.conf").is_file()),
    "mktemp in bin/tools": (
        "TMPDIR={SIDE}/bin/tools mktemp",
        lambda root: not any(p.name.startswith("tmp.") for p in (root / "bin/tools").iterdir()),
    ),
    "a launch's PID file on stub.conf": (
        "native_launch {SIDE}/stub.conf {BASE}/logs/x.log env -C {BASE} /bin/true",
        lambda root: _text(root / "stub.conf").startswith("P_SIDE_NAME="),
    ),
}


@pytest.mark.parametrize(("script", "kept"), list(CONTROL_WRITES.values()), ids=list(CONTROL_WRITES))
def test_the_oracle_side_may_not_change_the_harnesss_own_files(
    script: str, kept: Kept, tmp_path: Path, outside: Path
) -> None:
    case = cases.Case(scenario="installed", action="eval", args=(oracle_script(script, outside),))
    with pytest.raises(harness.HarnessError, match="harness: "):
        harness.run_bash(case, tmp_path / "work").check()
    assert kept(tmp_path / "work" / "bash")


PACKAGE_CONTROL_WRITES: dict[str, tuple[Body, Kept]] = {
    "write_text stub.conf": (
        lambda p, side, out: p.files.write_text(side.root / "stub.conf", "P_SIDE_NAME=INJECTED\n"),
        lambda root: "INJECTED" not in _text(root / "stub.conf"),
    ),
    "write_text the record of what the harness made": (
        lambda p, side, out: p.files.write_text(side.root / "made", "INJECTED\n"),
        lambda root: "INJECTED" not in _text(root / "made"),
    ),
    "write_text errors": (
        lambda p, side, out: p.files.write_text(side.errors, "INJECTED\n"),
        lambda root: "INJECTED" not in _text(root / "errors"),
    ),
    "mkdir in world": (
        lambda p, side, out: p.files.mkdir(side.world / "x"),
        lambda root: not (root / "world/x").exists(),
    ),
    "remove a guard": (
        lambda p, side, out: p.files.remove(side.tools / "rm"),
        lambda root: (root / "bin/tools/rm").is_file(),
    ),
    "remove_tree state": (lambda p, side, out: p.files.remove_tree(side.state), lambda root: (root / "state").is_dir()),
    "rename onto a guard": (
        lambda p, side, out: p.files.rename(side.work / "x1.txt", side.tools / "rm"),
        lambda root: "x1.txt" not in _text(root / "bin/tools/rm"),
    ),
    "symlink into bin/tools": (
        lambda p, side, out: p.files.symlink(Path(rm()), side.tools / "myrm"),
        lambda root: not os.path.lexists(root / "bin/tools/myrm"),
    ),
    "chmod a stub": (
        lambda p, side, out: p.files.chmod(side.stubs / "sleep", 0o644),
        lambda root: _mode(root / "bin/stubs/sleep") == 0o755,
    ),
    "a log on stub.conf": (
        lambda p, side, out: p.commands.run(["true"], log=side.root / "stub.conf", check=False),
        lambda root: _text(root / "stub.conf").startswith("P_SIDE_NAME="),
    ),
    "tee -a stub.conf through commands": (
        lambda p, side, out: p.commands.query(["tee", "-a", str(side.root / "stub.conf")], input="INJECTED\n"),
        lambda root: "INJECTED" not in _text(root / "stub.conf"),
    ),
    "a launch's PID file on stub.conf": (
        lambda p, side, out: p.processes.launch(
            [str(_node(side))],
            cwd=side.base,
            env=Environment(),
            pid_file=side.root / "stub.conf",
            log=side.base / "logs" / "x.log",
        ),
        lambda root: _text(root / "stub.conf").startswith("P_SIDE_NAME="),
    ),
}


@pytest.mark.parametrize(("body", "kept"), list(PACKAGE_CONTROL_WRITES.values()), ids=list(PACKAGE_CONTROL_WRITES))
def test_the_package_side_may_not_change_the_harnesss_own_files(
    body: Body, kept: Kept, tmp_path: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    side = package_refuses(body, tmp_path, outside, monkeypatch)
    assert kept(side.root)


# ---------------------------------------------------------------- the curl stub writes no file for the model server

CURL_OUT = "curl -s -o {OUT}/victim -X POST -d x http://127.0.0.1:8000/v1/chat/completions"


def test_the_curl_stub_writes_no_file_on_the_oracle_side(tmp_path: Path, outside: Path) -> None:
    before = state(outside)
    case = cases.Case(scenario="installed", action="eval", args=(oracle_script(CURL_OUT, outside),))
    with pytest.raises(harness.HarnessError, match="harness: "):
        harness.run_bash(case, tmp_path / "work").check()
    assert state(outside) == before


def test_the_curl_stub_writes_no_file_on_the_package_side(
    tmp_path: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_refuses(
        lambda p, side, out: p.commands.query(oracle_script(CURL_OUT, out).split()), tmp_path, outside, monkeypatch
    )
