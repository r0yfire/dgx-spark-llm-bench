"""The parity harness's bumps (Task 31): the pins the package moved and the oracle (v1.0.0) keeps.

The comparator reads each moved value the package writes as the oracle's (compare.BumpPin), and the package's side
gets the oracle's machine with each such value read as the package's (tests/parity/bumps.py). Both use the exact
values differences.toml names: the declared one, and the oracle's as written there. These tests run on the Mac: they
build worlds and compare made-up results, and run nothing of the oracle but its constants (world.oracle_facts).
"""

import json
from pathlib import Path
from typing import Any

import pytest

from spark_llm.registry import Registry
from tests.parity import bumps, cases, compare, harness, scenario, trace, world
from tests.unit.test_allowlists import ORACLE_SCRIPT, oracle_function

REGISTRY = Registry.load()
PARITY = Path(compare.__file__).resolve().parent
SOURCE = Path(world.__file__).resolve().parents[2] / "src" / "spark_llm"
FACTS = world.oracle_facts({})
VELO, TF, VF = (REGISTRY.engines[name].pins for name in ("velogb10", "tensorfold", "vllm-flash"))
ORACLE_VELO = "https://github.com/sf-stav/veloGB10/releases/download"
BUMPED = "bumped-engines"
INSTALL = cases.Case(scenario="empty-home", action="install", args=("flashnext-abl", "tensorfold"))


def record(**fields: Any) -> dict[str, object]:
    return {"kind": "exec", "cwd": "{WORK}", "env": [], "env_values": {}, "stdin": "none", "stdout": "terminal",
            "stderr": "terminal", **fields}  # fmt: skip


def results(
    oracle: list[dict[str, object]],
    package: list[dict[str, object]],
    out: tuple[str, str] = ("", ""),
    tree: tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]] = ({}, {}),
) -> tuple[trace.Result, trace.Result]:
    return (trace.Result("bash", oracle, out[0], "", 0, tree=tree[0]),
            trace.Result("package", package, out[1], "", 0, tree=tree[1]))  # fmt: skip


def answer(built: world.World, *argv: str, cwd: str | None = None, stdin: str | None = None) -> world.Response | None:
    rule = built.rules.get(("W", world.Rule("W", argv, True, cwd, stdin, []).key()))
    return None if rule is None else rule.responses[-1]


# ---------------------------------------------------------------- the values


def test_each_bump_is_a_declared_value_and_the_oracles_own_exactly() -> None:
    expected = {
        (FACTS["PS_REPO"], REGISTRY.setting("PS_REPO").default),
        (FACTS["PS_REF"], REGISTRY.setting("PS_REF").default),
        (FACTS["TF_VERSION"], REGISTRY.setting("TF_VERSION").default),
        (FACTS["TF_SHA256"], TF["tarball_sha256"]),
        (FACTS["VG_VERSION"], VELO["version"]),
        (FACTS["VG_SHA256"], VELO["tarball_sha256"]),
        (ORACLE_VELO, VELO["releases"]),
        (FACTS["VF_REF"], VF["recipe_ref"]),
        (FACTS["VF_IMAGE"].rsplit("-", 1)[1], VF["recipe_ref"][:8]),  # the built image's tag: the commit's 8 chars
    }

    assert {(pin.old, pin.new) for pin in compare.bumps()} == expected
    assert f'u="{ORACLE_VELO}/$VG_VERSION"' in oracle_function("vg_install")
    assert [len(pin.old) for pin in compare.bumps()] == sorted((len(pin.old) for pin in compare.bumps()), reverse=True)


def test_no_value_the_package_moved_to_is_on_the_oracles_side() -> None:
    # the oracle's machine never holds a new value, so the package's maps back to one place only
    sources = [ORACLE_SCRIPT, PARITY / "kits.toml", PARITY / "world.py", *sorted((PARITY / "scenarios").rglob("*.*"))]
    for pin in compare.bumps():
        assert [path.name for path in sources if pin.new in path.read_text()] == [], pin.new


def test_no_value_the_package_moved_from_is_left_in_the_package() -> None:
    # a stale oracle value in the package would read as the oracle's and pass unseen
    files = [path for path in SOURCE.rglob("*") if path.suffix in (".py", ".toml", ".sh", ".json")]
    for pin in compare.bumps():
        assert [str(path.relative_to(SOURCE)) for path in files if pin.old in path.read_text()] == [], pin.old


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ({"bump": "TF_VERSION", "oracle": "1.3.5"}, "the value the oracle has"),  # not the oracle's
        ({"bump": "TF_VERSION", "oracle": ""}, "the value the oracle has"),
        ({"bump": "TF_VERSION"}, "the value the oracle has"),
        ({"bump": "VG_PORT", "oracle": REGISTRY.setting("VG_PORT").default}, "not a value the package moved"),  # same
        ({"bump": "vllm-flash:recipe_ref", "chars": 0, "oracle": "01731a10"}, "chars must be"),
        ({"bump": "vllm-flash:recipe_ref", "chars": True, "oracle": "01731a10"}, "chars must be"),
        ({"bump": "TF_VERSION", "oracle": "1.3.6", "files": ["x"]}, "a pin spec names"),
        ({"bump": "tensorfold:nothing", "oracle": "1.3.6"}, "nothing"),  # no such pin
    ],
)
def test_a_bump_spec_is_refused_unless_it_names_a_moved_value_exactly(spec: dict[str, object], error: str) -> None:
    item = {"id": "x", "reason": "r", "tolerates": {"side": "package", "pins": [spec]}}

    with pytest.raises(ValueError, match=error):
        compare._check(item)


@pytest.mark.parametrize("scope", [{"actions": ["install"]}, {"dry_run": True}])
def test_a_bump_holds_in_every_case(scope: dict[str, object]) -> None:
    # the package's machine holds the bumped value in every case (bumps.py): its tolerance cannot be scoped
    spec = {"bump": "TF_VERSION", "oracle": "1.3.6"}
    item = {"id": "x", "reason": "r", "tolerates": {"side": "package", "pins": [spec], **scope}}

    with pytest.raises(ValueError, match="no actions or dry_run scope"):
        compare._check(item)


# ---------------------------------------------------------------- the comparator


def tf_url(version: str) -> str:
    return (
        f"https://github.com/ashhart/TensorFold/releases/download/v{version}/tensorfold-{version}-linux-aarch64.tar.gz"
    )


def test_each_moved_value_the_package_writes_is_read_as_the_oracles() -> None:
    new, old = REGISTRY.setting("TF_VERSION").default, FACTS["TF_VERSION"]
    folder = "{BASE}/tensorfold"
    oracle = [record(argv=["curl", "-fsSL", "-o", f"{folder}/tensorfold-{old}-linux-aarch64.tar.gz", tf_url(old)]),
              record(kind="launch", argv=[f"{folder}/tensorfold-{old}-linux-aarch64/bin/tensorfold-native", "serve"],
                     pid_file="{BASE}/.tensorfold.pid", log="{BASE}/logs/x.log")]  # fmt: skip
    package = [record(argv=["curl", "-fsSL", "-o", f"{folder}/tensorfold-{new}-linux-aarch64.tar.gz", tf_url(new)]),
               record(kind="launch", argv=[f"{folder}/tensorfold-{new}-linux-aarch64/bin/tensorfold-native", "serve"],
                      pid_file="{BASE}/.tensorfold.pid", log="{BASE}/logs/x.log")]  # fmt: skip
    theirs = json.dumps({"tf_version": old, "tf_sha256": FACTS["TF_SHA256"], "ps_ref": FACTS["PS_REF"]})
    ps_ref = REGISTRY.setting("PS_REF").default
    ours = json.dumps({"tf_version": new, "tf_sha256": TF["tarball_sha256"], "ps_ref": ps_ref})
    tree = (
        {f"{folder}/tensorfold-{old}-linux-aarch64.tar.gz": {"change": "created", "type": "file", "size": 9},
         "{BASE}/.active.json": {"change": "created", "type": "file", "size": len(theirs), "content": theirs},
         "{BASE}/latest": {"change": "created", "type": "symlink", "target": f"tensorfold-{old}-linux-aarch64"}},
        {f"{folder}/tensorfold-{new}-linux-aarch64.tar.gz": {"change": "created", "type": "file", "size": 9},
         "{BASE}/.active.json": {"change": "created", "type": "file", "size": len(ours), "content": ours},
         "{BASE}/latest": {"change": "created", "type": "symlink", "target": f"tensorfold-{new}-linux-aarch64"}},
    )  # fmt: skip
    said = (f"Installing TensorFold {old} (native)\n", f"Installing TensorFold {new} (native)\n")

    found = compare.compare(*results(oracle, package, said, tree), case=INSTALL)

    assert found.ok, found.report()
    assert BUMPED in found.applied


@pytest.mark.parametrize("side", ["another value on the package's side", "the new value on the oracle's side"])
def test_another_value_or_the_new_one_on_the_oracles_side_is_still_reported(side: str) -> None:
    new, old = REGISTRY.setting("TF_VERSION").default, FACTS["TF_VERSION"]
    if side.startswith("another"):
        oracle, package = [record(argv=["curl", tf_url(old)])], [record(argv=["curl", tf_url("1.4.8")])]
    else:
        oracle, package = [record(argv=["curl", tf_url(new)])], [record(argv=["curl", tf_url(new)])]

    assert not compare.compare(*results(oracle, package), case=INSTALL).ok


def test_a_value_the_package_never_moved_is_not_read_as_anything() -> None:
    assert compare.oracle_form(["git", "checkout", "-q", "0" * 40]) == ["git", "checkout", "-q", "0" * 40]
    assert compare.oracle_form({"vg": VELO["version"]}) == {"vg": FACTS["VG_VERSION"]}


# ---------------------------------------------------------------- the package's machine


def tree_of(machine: scenario.Scenario) -> dict[str, scenario.Entry]:
    return {entry.path: entry for entry in scenario.tree(machine)}


def test_the_package_machine_holds_at_its_pins_what_the_oracles_holds_at_its_own() -> None:
    oracle = cases.Case(scenario="installed", action="status").scenario_spec()
    package = bumps.machine(oracle)
    new, old = REGISTRY.setting("TF_VERSION").default, FACTS["TF_VERSION"]
    ps_ref = REGISTRY.setting("PS_REF").default

    theirs, ours = tree_of(oracle), tree_of(package)
    assert f"{{BASE}}/tensorfold/tensorfold-{old}-linux-aarch64/bin/tensorfold-native" in theirs
    assert ours[f"{{BASE}}/tensorfold/tensorfold-{new}-linux-aarch64/bin/tensorfold-native"].type == "stub"
    assert not any(old in path for path in ours)
    assert ours["{BASE}/velogb10/" + f"velogb10-{VELO['version']}-gb10-sm121.tar.gz"].size == 150000000
    for path in ("{BASE}/polystrata/.git/HEAD", "{BASE}/polystrata/build-poly-spark/.built-from"):
        assert (theirs[path].content, ours[path].content) == (FACTS["PS_REF"] + "\n", ps_ref + "\n")
    assert ours["{BASE}/blazux/.git/HEAD"].content == VF["recipe_ref"] + "\n"
    assert f"qwen38-flash-dgx:v0.33-{VF['recipe_ref'][:8]}" in scenario.images(package)
    assert FACTS["VF_IMAGE"] not in scenario.images(package)
    assert len(ours) == len(theirs) and package.env == oracle.env
    assert bumps.machine(oracle, ()) is oracle  # nothing moved: the oracle's machine as it is


def test_the_package_world_answers_the_package_at_its_pins() -> None:
    built = bumps.answers(world.build_world(INSTALL))
    new, sha = REGISTRY.setting("TF_VERSION").default, TF["tarball_sha256"]
    tarball, folder = f"tensorfold-{new}-linux-aarch64.tar.gz", "{BASE}/tensorfold"
    ps, ps_ref = "{BASE}/polystrata", REGISTRY.setting("PS_REF").default

    fetched = answer(built, "curl", "-fsSL", "-o", f"{folder}/{tarball}", tf_url(new))
    assert fetched is not None and fetched.create == [{"path": f"{folder}/{tarball}", "size": 1000}]
    checked = answer(built, "sha256sum", "-c", "--quiet", "-", cwd=folder, stdin=f"data:{sha}  {tarball}\n")
    assert checked is not None and checked.status == 0
    unpacked = answer(built, "tar", "-xzf", f"{folder}/{tarball}", "-C", folder)
    binary = f"{folder}/tensorfold-{new}-linux-aarch64/bin/tensorfold-native"
    assert unpacked is not None and {str(entry["path"]) for entry in unpacked.create} == {binary}
    assert answer(built, "git", "clone", "-q", REGISTRY.setting("PS_REPO").default, ps) is not None
    assert answer(built, "git", "-C", ps, "fetch", "-q", "origin", ps_ref) is not None
    checkout = answer(built, "git", "-C", ps, "checkout", "-q", ps_ref)
    assert checkout is not None and checkout.create == [{"path": f"{ps}/.git/HEAD", "content": f"{ps_ref}\n"}]
    velo = f"velogb10-{VELO['version']}-gb10-sm121.tar.gz"
    assert answer(built, "curl", "-fsSL", "-o", f"{{BASE}}/velogb10/{velo}",
                  f"{VELO['releases']}/{VELO['version']}/{velo}") is not None  # fmt: skip
    every = json.dumps([[rule.argv, rule.cwd, rule.stdin, [vars(r) for r in rule.responses]]
                        for rule in built.rules.values()])  # fmt: skip
    assert [pin.old for pin in compare.bumps() if pin.old in every] == []  # every oracle value moved


# ---------------------------------------------------------------- the images bumped since the Spark was recorded


@pytest.mark.parametrize("key", [("vllm", "VLLM_IMAGE"), ("llamacpp", "LLAMA_IMAGE")])
def test_the_recorded_tag_of_the_image_a_pin_was_bumped_from_answers_the_pin(key: tuple[str, str]) -> None:
    pin = next(pin for pin in REGISTRY.image_pins() if pin.key == key)
    args = ("qwen27b-abl", "vllm") if key[0] == "vllm" else ("cybertiel", "llamacpp")
    built = world.build_world(cases.Case(scenario="spark", action="start", args=args))

    held = answer(built, "docker", "image", "inspect", "-f", "{{.Id}}", pin.tag)
    assert held is not None and held.stdout.strip() == world.BUMPED_IMAGE_IDS[pin.reference]
    assert world.PINNED_IMAGE_IDS[pin.reference] != world.BUMPED_IMAGE_IDS[pin.reference]
    for argv in (["docker", "image", "inspect"], ["docker", "image", "inspect", "-f", "{{.Id}}"]):
        tag, ref = answer(built, *argv, pin.tag), answer(built, *argv, pin.reference)
        assert tag is not None and ref is not None and (ref.stdout, ref.status) == (tag.stdout, tag.status)


def test_a_recorded_tag_of_neither_image_does_not_answer_the_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    pin = next(pin for pin in REGISTRY.image_pins() if pin.key == ("vllm", "VLLM_IMAGE"))
    monkeypatch.setitem(world.BUMPED_IMAGE_IDS, pin.reference, "sha256:" + "f" * 64)
    built = world.build_world(cases.Case(scenario="spark", action="start", args=("qwen27b-abl", "vllm")))

    assert answer(built, "docker", "image", "inspect", pin.tag) is not None
    assert answer(built, "docker", "image", "inspect", pin.reference) is None


def test_a_bumped_image_names_a_declared_pin_whose_id_is_read() -> None:
    pinned = {pin.reference for pin in REGISTRY.image_pins()}
    assert set(world.BUMPED_IMAGE_IDS) <= pinned & set(world.PINNED_IMAGE_IDS)


# ---------------------------------------------------------------- each side's machine, for the harness and its tests


def test_each_side_gets_its_own_machine_and_world() -> None:
    # harness.prepare materializes side_scenario and compiles side_world; a test that reads what the package side
    # was given reads them too (review of Task 31, I1: test_harness_made read the oracle's scenario for the package)
    case = cases.Case(scenario="installed", action="list")
    oracle, package = harness.side_scenario(case, "bash"), harness.side_scenario(case, "package")
    stubs = {side: {e.path for e in scenario.tree(machine) if e.type == "stub"}
             for side, machine in (("bash", oracle), ("package", package))}  # fmt: skip
    old, new = (f"{{BASE}}/tensorfold/tensorfold-{v}-linux-aarch64/bin/tensorfold-native"
                for v in (FACTS["TF_VERSION"], REGISTRY.setting("TF_VERSION").default))  # fmt: skip

    assert oracle == case.scenario_spec() and package == bumps.machine(case.scenario_spec())
    assert stubs["bash"] - stubs["package"] == {old} and stubs["package"] - stubs["bash"] == {new}
    theirs, ours = harness.side_world(case, "bash"), harness.side_world(case, "package")
    assert set(theirs.rules) != set(ours.rules) and len(theirs.rules) == len(ours.rules)
    assert set(ours.rules) == set(bumps.answers(world.build_world(case)).rules)
    assert set(theirs.rules) == set(world.build_world(case).rules)


def test_the_harness_prepares_each_side_from_its_own_machine() -> None:
    # prepare reads the case's machine only through side_scenario and side_world, never case.scenario_spec() itself
    source = Path(harness.__file__).read_text()
    body = source[source.index("def prepare(") : source.index("\ndef ", source.index("def prepare(") + 1)]
    assert "side_scenario(case, side_name)" in body and "side_world(case, side_name)" in body
    assert "scenario_spec()" not in body and "build_world(" not in body
