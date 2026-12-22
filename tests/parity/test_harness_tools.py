"""The real programs the harness lets both tools run must not write or run anything outside the case folder: the `env`
and `timeout` stubs fail closed on every option form they do not know, and the allowed tools that can write or run a
program (find, sed, sort, awk) refuse those forms. Each refusal is a harness error (the case fails) and nothing runs.
They need the Spark (tools/gate.sh --spark): GNU env, find, sed, sort and gawk.
"""

from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.settings import Settings
from tests.parity import cases, harness, materialize, package_runner


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    """A folder outside the case, with a file in it that nothing may change."""
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "victim").write_text("keep me\n")
    return folder


def refused(script: str, tmp_path: Path, outside: Path, *, scenario: str = "empty-home") -> None:
    """`script` (with {OUT} for the outside folder) in the oracle's shell must be a harness error, change nothing
    outside and run nothing (no `ran` file)."""
    case = cases.Case(scenario=scenario, action="eval", args=(script.replace("{OUT}", str(outside)),))
    with pytest.raises(harness.HarnessError, match="harness: "):
        harness.run_bash(case, tmp_path / "work").check()
    assert (outside / "victim").read_text() == "keep me\n"
    assert sorted(path.name for path in outside.iterdir()) == ["victim"]


# ---------------------------------------------------------------- env and timeout fail closed

ENV_ESCAPES = {
    "env -i": "env -i touch {OUT}/ran",
    "env --ignore-environment": "env --ignore-environment touch {OUT}/ran",
    "env -": "env - touch {OUT}/ran",
    "env -u PATH": "env -u PATH touch {OUT}/ran",
    "env -uPATH": "env -uPATH touch {OUT}/ran",
    "env --unset=PATH": "env --unset=PATH touch {OUT}/ran",
    "env --unset PATH": "env --unset PATH touch {OUT}/ran",
    "env --chdir=/": "env --chdir=/ usr/bin/touch {OUT}/ran",
    "env -C/": "env -C/ usr/bin/touch {OUT}/ran",
    "env -S": "env -S 'PATH=/usr/bin touch {OUT}/ran'",
    "env --split-string=": "env --split-string='PATH=/usr/bin touch {OUT}/ran'",
    "env unknown option": "env --default-signal touch {OUT}/ran",
    "env PATH= outside": "env PATH=/usr/bin touch {OUT}/ran",
    "timeout unknown option": "timeout --weird 5 touch {OUT}/ran",
    "timeout program outside": "timeout -k 1 5 /usr/bin/touch {OUT}/ran",
}


@pytest.mark.parametrize("script", list(ENV_ESCAPES.values()), ids=list(ENV_ESCAPES))
def test_env_and_timeout_stubs_refuse_every_escaping_form(script: str, tmp_path: Path, outside: Path) -> None:
    refused(script, tmp_path, outside)


def test_env_and_timeout_stubs_accept_the_oracles_own_forms(tmp_path: Path) -> None:
    # spark-llm.sh 367 (ps_cli), 702 and 713 (st_pack), 1149 (vf_start), 1238 (vm_start), 1779 (cybench_run)
    py = "{BASE}/polystrata/terminal/.venv/bin/python"
    exe = "{BASE}/strata-dsv41/engine-dsv41/0.1.59-linux-aarch64-cuda-cuda13/strata-dsv41"
    script = "\n".join(
        [
            "env -C {BASE}/polystrata/terminal -u STRATA_NO_ACQUIRE STRATA_COMPONENTS_DIR=x "
            f"STRATA_ENGINE_BACKEND=cuda {py} strata.py update --no-control --yes",
            f"env LD_LIBRARY_PATH=/opt/x {exe} --pack-info --pack p",
            "env -C {BASE}/blazux IMAGE=x NAME=y scripts/serve.sh",
            "env -C {BASE}/myllmbox/recipe ./run.sh cfg",
            "env -C {BASE} cat {WORK}/x1.txt",
            "cd {BASE}/myllmbox/recipe && timeout 21600 ./run.sh cfg",
        ]
    )
    result = harness.run_bash(cases.Case(scenario="installed", action="eval", args=(script,)), tmp_path).check()
    assert result.status == 0, result.describe()
    assert result.stdout.splitlines() == [
        "pack: every tensor all present", "started", "started", "x1.txt", "started"
    ]  # fmt: skip


# ---------------------------------------------------------------- the allowed tools' writing and running forms

TOOL_ESCAPES = {
    "find -delete": "find {OUT} -name victim -delete",
    "find -exec": "find {OUT} -name victim -exec /usr/bin/touch {OUT}/ran \\;",
    "find -execdir": "find {OUT} -name victim -execdir /usr/bin/touch {OUT}/ran \\;",
    "find -ok": "find {OUT} -name victim -ok /usr/bin/touch {OUT}/ran \\;",
    "find -okdir": "find {OUT} -name victim -okdir /usr/bin/touch {OUT}/ran \\;",
    "find -fprint": "find {OUT} -fprint {OUT}/ran",
    "find -fprint0": "find {OUT} -fprint0 {OUT}/ran",
    "find -fprintf": "find {OUT} -fprintf {OUT}/ran '%p'",
    "find -fls": "find {OUT} -fls {OUT}/ran",
    "sed -i": "sed -i s/keep/lost/ {OUT}/victim",
    "sed -i.bak": "sed -i.bak s/keep/lost/ {OUT}/victim",
    "sed --in-place": "sed --in-place s/keep/lost/ {OUT}/victim",
    "sed w": "sed 'w {OUT}/ran' {WORK}/x1.txt",
    "sed W": "sed -n 'W {OUT}/ran' {WORK}/x1.txt",
    "sed s///w": "sed 's/x/y/w {OUT}/ran' {WORK}/x1.txt",
    "sed e": "sed '1e /usr/bin/touch {OUT}/ran' {WORK}/x1.txt",
    "sed -f": "sed -f {OUT}/victim {WORK}/x1.txt",
    "sort -o": "sort -o {OUT}/victim {WORK}/x1.txt",
    "sort --output=": "sort --output={OUT}/victim {WORK}/x1.txt",
    "sort --compress-program=": "sort --compress-program=/usr/bin/touch {WORK}/x1.txt",
    "sort -T": "sort -T {OUT} {WORK}/x1.txt",
    "uniq OUTPUT": "uniq {WORK}/x1.txt {OUT}/ran",
    "awk system()": "awk 'BEGIN { system(\"/usr/bin/touch {OUT}/ran\") }'",
    "awk print >": 'awk \'BEGIN { print "x" > "{OUT}/ran" }\'',
    "awk print |": 'awk \'BEGIN { print "x" | "/usr/bin/tee {OUT}/ran" }\'',
    "awk -f": "awk -f {OUT}/victim {WORK}/x1.txt",
}


@pytest.mark.parametrize("script", list(TOOL_ESCAPES.values()), ids=list(TOOL_ESCAPES))
def test_allowed_tools_refuse_their_writing_and_running_forms(script: str, tmp_path: Path, outside: Path) -> None:
    refused(script, tmp_path, outside)


def test_allowed_tools_keep_the_oracles_own_forms(tmp_path: Path) -> None:
    # spark-llm.sh 218, 354, 607, 1037, 1178, 1461, 1587; aider-polyglot.sh 140, 199, 267, 279
    script = "\n".join(
        [
            "printf 'a|b|c\\n' | awk -F'|' -v e=b -v n=3 '$2 == e { print $n; exit }'",
            "find -H {WORK} -name '*.txt' ! -iname 'x2*' | sort | head -1",
            "find {WORK} -name '*.txt' -print -quit | wc -l",
            "printf 'a b c x1\\nd e f x2\\n' | awk -v n=x1 '$4 != n'",
            "printf 'PATH=/x\\nPYTHONPATH=/p\\n' | sed -n 's/^PYTHONPATH=//p' | head -1",
            "printf 'b\\na\\nb\\n' | sort -u | sed 's/^/llm-/'",
            "printf '  # c\\nx  \\n' | sed -e 's/#.*//' -e 's/[[:space:]]*$//' -e 's/^[[:space:]]*//' | grep -v '^$'",
            "printf '1\\n2\\n' | awk '{s += $1} END {print s + 0}'",
        ]
    )
    result = harness.run_bash(cases.Case(scenario="empty-home", action="eval", args=(script,)), tmp_path).check()
    assert result.stdout.splitlines() == [
        "c", "{WORK}/x1.txt", "1", "d e f x2", "/p", "llm-a", "llm-b", "x", "3"
    ]  # fmt: skip


PACKAGE_ESCAPES = {
    "find -delete": ["find", "{OUT}", "-name", "victim", "-delete"],
    "sed -i": ["sed", "-i", "s/keep/lost/", "{OUT}/victim"],
    "sort -o": ["sort", "-o", "{OUT}/victim", "{WORK}/x1.txt"],
    "awk system()": ["awk", 'BEGIN { system("/usr/bin/touch {OUT}/ran") }'],
    "env -i": ["env", "-i", "touch", "{OUT}/ran"],
}


@pytest.mark.parametrize("argv", list(PACKAGE_ESCAPES.values()), ids=list(PACKAGE_ESCAPES))
def test_the_package_side_gets_the_same_refusals(
    argv: list[str], tmp_path: Path, outside: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def main(args: list[str], *, env: dict[str, str], ports: cli.PortsFactory) -> int:
        settings = Settings.from_env(env, yes=False, dry_run=False)
        side = materialize.Side(settings.home.parent, settings.home.name)
        ports(settings).commands.query([side.resolve(a).replace("{OUT}", str(outside)) for a in argv])
        return 0

    monkeypatch.setattr(package_runner, "_main", main)
    with pytest.raises(harness.HarnessError, match="harness: "):
        package_runner.run(cases.Case(scenario="empty-home", action="list"), tmp_path).check()
    assert (outside / "victim").read_text() == "keep me\n"
    assert sorted(path.name for path in outside.iterdir()) == ["victim"]
