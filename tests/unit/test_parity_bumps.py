"""The parity harness's bumps (Task 31): the pins the package moved and the oracle (v1.0.0) keeps.

The comparator reads each moved value the package writes as the oracle's (compare.BumpPin), and the package's side
gets the oracle's machine with each such value read as the package's (tests/parity/bumps.py). Both use the exact
values differences.toml names: the declared one, and the oracle's as written there. These tests run on the Mac: they
build worlds and compare made-up results, and run nothing of the oracle but its constants (world.oracle_facts).
"""

import json
import re
from collections.abc import Callable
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
        (FACTS["VF_REF"], VF["recipe_ref"]),
        (FACTS["VF_IMAGE"].rsplit("-", 1)[1], VF["recipe_ref"][:8]),  # the built image's tag: the commit's 8 chars
    }

    assert {(pin.old, pin.new) for pin in compare.bumps()} == expected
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


def test_velogb10_is_held_at_the_oracles_release_url_and_folder() -> None:
    # R31-12: v1.0.0 finds its server by the binary's path (VG_MARK), so the package keeps its release, its download URL
    # (GitHub redirects the old name) and its folder; only pins check asks under the repo's new name (renamed_to)
    assert (VELO["version"], VELO["tarball_sha256"], VELO["releases"]) == (FACTS["VG_VERSION"], FACTS["VG_SHA256"],
                                                                          ORACLE_VELO)  # fmt: skip
    assert f'u="{ORACLE_VELO}/$VG_VERSION"' in oracle_function("vg_install")
    assert REGISTRY.engines["velogb10"].paths["folder"] == FACTS["VG_DIR"].removeprefix("{BASE}/")
    named = [spec for item in compare.differences() for spec in (item.get("tolerates") or {}).get("pins", [])]
    assert [spec for spec in named if "velogb10" in str(spec.get("bump", spec.get("move", "")))] == []


# ---------------------------------------------------------------- the folders the package keeps elsewhere (R31-11)


PS_FOLDER = "{BASE}/" + REGISTRY.engines["polystrata"].paths["folder"]
VF_FOLDER = "{BASE}/" + REGISTRY.engines["vllm-flash"].paths["recipe"]


def test_each_move_is_a_declared_folder_and_the_oracles_own() -> None:
    expected = {(FACTS["PS_DIR"], PS_FOLDER), (FACTS["VF_DIR"], VF_FOLDER)}

    assert {(move.old, move.new) for move in compare.moves()} == expected
    assert (FACTS["PS_DIR"], FACTS["VF_DIR"]) == ("{BASE}/polystrata", "{BASE}/blazux")
    for move in compare.moves():  # a folder of the package's own: never one the oracle names
        assert move.new.replace("{BASE}", "$BASE") not in ORACLE_SCRIPT.read_text(), move.new


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ({"move": "polystrata:folder", "oracle": "polystra"}, "a folder the oracle names"),  # part of a name only
        ({"move": "polystrata:folder", "oracle": "nothing"}, "a folder the oracle names"),
        ({"move": "polystrata:folder"}, "a folder the oracle names"),
        ({"move": "tensorfold:folder", "oracle": "tensorfold"}, "not a folder the package moved"),  # the same folder
        ({"move": "polystrata:data", "oracle": "polystrata"}, "not a folder the package moved"),  # one the oracle has
        ({"move": "polystrata:nothing", "oracle": "polystrata"}, "nothing"),  # no such path
        ({"move": "polystrata:folder", "oracle": "polystrata", "chars": 8}, "a pin spec names"),
        ({"move": "polystrata:folder", "oracle": "polystrata", "under": "version"}, "a pin spec names"),
    ],
)
def test_a_move_spec_is_refused_unless_it_names_a_moved_folder_exactly(spec: dict[str, object], error: str) -> None:
    item = {"id": "x", "reason": "r", "tolerates": {"side": "package", "pins": [spec]}}

    with pytest.raises(ValueError, match=error):
        compare._check(item)


@pytest.mark.parametrize("scope", [{"actions": ["install"]}, {"dry_run": True}])
def test_a_move_holds_in_every_case(scope: dict[str, object]) -> None:
    spec = {"move": "polystrata:folder", "oracle": "polystrata"}
    item = {"id": "x", "reason": "r", "tolerates": {"side": "package", "pins": [spec], **scope}}

    with pytest.raises(ValueError, match="no actions or dry_run scope"):
        compare._check(item)


MOVE = {"move": "polystrata:folder", "oracle": "polystrata"}
BUMP = {"bump": "TF_VERSION", "oracle": "1.3.6"}


def entry(name: str, *specs: dict[str, object]) -> dict[str, object]:
    return {"id": name, "reason": "r", "tolerates": {"side": "package", "pins": list(specs)}}


def test_a_move_comes_before_every_bump() -> None:
    # a move reads the package's own path, which may hold a value a bump reads as the oracle's (a version or a commit
    # in a folder's name): the pins are read in the file's order, entry by entry and within an entry (review of fix
    # round 2, M4)
    compare._check_order([entry("m", MOVE), entry("b", BUMP)])
    compare._check_order([entry("mb", MOVE, BUMP)])
    with pytest.raises(ValueError, match="m: a move must come before the bumps"):
        compare._check_order([entry("b", BUMP), entry("m", MOVE)])
    with pytest.raises(ValueError, match="bm: a move must come before the bumps"):
        compare._check_order([entry("bm", BUMP, MOVE)])
    compare._check_order(compare.differences())


def test_a_moved_folder_is_read_as_a_whole_path() -> None:
    move = compare.Moved("{BASE}/blazux", "{BASE}/blazux-checkout")

    assert move.text("{BASE}/blazux-checkout") == "{BASE}/blazux"
    assert move.text("cd {BASE}/blazux-checkout/scripts && x '{BASE}/blazux-checkout' {BASE}/blazux-hf") == (
        "cd {BASE}/blazux/scripts && x '{BASE}/blazux' {BASE}/blazux-hf"
    )
    assert move.text("{BASE}/blazux-checkoutx {BASE}/blazux-checkout.old") == (
        "{BASE}/blazux-checkoutx {BASE}/blazux-checkout.old"
    )
    assert move.forward("{BASE}/blazux") == "{BASE}/blazux-checkout"
    assert move.forward('{"a": "{BASE}/blazux/.git/HEAD", "b": "{BASE}/blazux-hf/hub"}') == (
        '{"a": "{BASE}/blazux-checkout/.git/HEAD", "b": "{BASE}/blazux-hf/hub"}'
    )
    assert move.argv(["git", "-C", "{BASE}/blazux-checkout", "fetch"]) == ["git", "-C", "{BASE}/blazux", "fetch"]
    assert move.under("/srv/x").text("/srv/x/blazux-checkout/a {BASE}/blazux-checkout") == (
        "/srv/x/blazux/a {BASE}/blazux-checkout"
    )


def state_folder_names() -> set[str]:
    """The names at the top of the state folder in the parity machines: the Spark's tree and the kits'."""
    parity = Path(compare.__file__).parent
    paths = [json.loads(line)["path"] for line in (parity / "scenarios/spark/tree.jsonl").read_text().splitlines()]
    paths += re.findall(r'path = "([^"]+)"', (parity / "kits.toml").read_text())
    return {path.split("/")[1] for path in paths if path.startswith("{BASE}/")}


@pytest.mark.parametrize(
    "order",
    [str, lambda name: ("".join(c for c in name if c.isalnum()).lower(), name)],
    ids=["by byte (C)", "punctuation ignored (en_US.UTF-8's first level)"],
)
def test_a_moved_folder_sorts_where_the_oracles_does(order: Callable[[str], object]) -> None:
    # cleanup's `du -sh "$BASE" "$BASE"/*` (spark-llm.sh 1840) lists the state folder in the glob's order; read back
    # as the oracle's, the package's listing must keep the oracle's lines in their order
    for move in compare.moves():
        old, new = (path.removeprefix("{BASE}/").split("/")[0] for path in (move.old, move.new))
        names = state_folder_names() | {old}
        package = [old if name == new else name for name in sorted(names - {old} | {new}, key=order)]
        assert package == sorted(names, key=order), move


PS_INSTALL = cases.Case(scenario="installed", action="install", args=("cybertiel", "polystrata"))


def checkout(folder: str) -> tuple[list[dict[str, object]], str, dict[str, dict[str, object]]]:
    """A PolyStrata install's records, output and tree changes in the checkout `folder`, with its pack in the data
    folder both tools use."""
    stamp = f"{folder}/build-poly-spark/.built-from"
    records = [record(argv=["git", "-C", folder, "checkout", "-q", "x"]),
               record(argv=["cmake", "-S", f"{folder}/engine", "-B", f"{folder}/build-poly-spark"])]  # fmt: skip
    text = f"stamp in {stamp}\nexe {folder}/build-poly-spark/strata-poly\n"
    config = json.dumps({"exe": f"{folder}/build-poly-spark/strata-poly", "pack": "{BASE}/polystrata-data/packs/x"})
    tree = {stamp: {"change": "created", "type": "file", "size": 4, "content": "x\n"},
            "{BASE}/polystrata-data/strata-x.json": {"change": "created", "type": "file", "size": len(config),
                                                     "content": config}}  # fmt: skip
    return records, text, tree


def test_the_checkout_the_package_writes_is_read_as_the_oracles() -> None:
    records, said, tree = checkout("{BASE}/polystrata")
    ours = checkout(PS_FOLDER)

    found = compare.compare(*results(records, ours[0], (said, ours[1]), (tree, ours[2])), case=PS_INSTALL)

    assert found.ok, found.report()
    assert "polystrata-checkout" in found.applied


def test_the_package_naming_the_oracles_own_folder_is_reported_not_read_as_its_own() -> None:
    # review of fix round 2, M3: a path in v1.0.0's own checkout is never read as the package's moved one, so a
    # package that wrote or ran something there (a Files write needs no world rule to miss) fails the case
    records, said, tree = checkout("{BASE}/polystrata")
    for named in ("record", "output", "tree path", "file content"):
        ours = checkout(PS_FOLDER)
        if named == "record":
            ours[0][0]["argv"] = ["git", "-C", "{BASE}/polystrata", "checkout", "-q", "x"]
        elif named == "output":
            ours = (ours[0], ours[1].replace(PS_FOLDER, "{BASE}/polystrata", 1), ours[2])
        elif named == "tree path":
            stamp = "/build-poly-spark/.built-from"
            ours[2]["{BASE}/polystrata" + stamp] = ours[2].pop(PS_FOLDER + stamp)
        else:
            content = json.dumps({"exe": "{BASE}/polystrata/build-poly-spark/strata-poly",
                                  "pack": "{BASE}/polystrata-data/packs/x"})  # fmt: skip
            ours[2]["{BASE}/polystrata-data/strata-x.json"] = {"change": "created", "type": "file",
                                                               "size": len(content), "content": content}  # fmt: skip

        found = compare.compare(*results(records, ours[0], (said, ours[1]), (tree, ours[2])), case=PS_INSTALL)

        assert not found.ok, named
        assert compare.OWN_FOLDER in found.report(), named


@pytest.mark.parametrize("same", [True, False], ids=["the same change", "another change"])
def test_two_package_paths_read_as_one_fail_the_comparison(same: bool) -> None:
    # review of fix round 2, M3: two package tree paths read as one oracle path never collapse into one (here a
    # package that wrote the oracle's version beside its own); the failure names the oracle path and both of the
    # package's (review of fix round 3, N2)
    new, old = REGISTRY.setting("TF_VERSION").default, FACTS["TF_VERSION"]
    made = {"change": "created", "type": "file", "size": 1, "content": "y"}
    theirs = {f"{{BASE}}/tensorfold/tensorfold-{old}.tar.gz": made}
    ours = {f"{{BASE}}/tensorfold/tensorfold-{new}.tar.gz": made,
            f"{{BASE}}/tensorfold/tensorfold-{old}.tar.gz": made if same else {**made, "content": "z"}}  # fmt: skip

    with pytest.raises(compare.ParityMismatch, match="read as one oracle path") as failed:
        compare.compare(*results([], [], tree=(theirs, ours)), case=INSTALL)

    said = str(failed.value)
    assert said.count(f"{{BASE}}/tensorfold/tensorfold-{old}.tar.gz") == 2, said  # the key, and the package's own
    assert f"{{BASE}}/tensorfold/tensorfold-{new}.tar.gz" in said, said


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
    assert compare.oracle_form({"vg": VELO["version"]}) == {"vg": VELO["version"]}  # held (R31-12)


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
    assert ours["{BASE}/velogb10/velogb10/gb10_inference"].type == "stub"  # held where the oracle has it (R31-12)
    for path in (".git/HEAD", "build-poly-spark/.built-from"):
        theirs_at, ours_at = theirs[f"{{BASE}}/polystrata/{path}"], ours[f"{PS_FOLDER}/{path}"]
        assert (theirs_at.content, ours_at.content) == (FACTS["PS_REF"] + "\n", ps_ref + "\n")
    assert ours[f"{VF_FOLDER}/.git/HEAD"].content == VF["recipe_ref"] + "\n"
    for folder in ("{BASE}/polystrata/", "{BASE}/blazux/"):  # none of the oracle's
        assert [path for path in ours if path.startswith(folder)] == [], folder
    shared = [path for path in theirs if path.startswith(("{BASE}/polystrata-data/", "{BASE}/blazux-hf/"))]
    assert shared and all(path in ours for path in shared)  # the folders both use stay where they are
    assert f"qwen38-flash-dgx:v0.33-{VF['recipe_ref'][:8]}" in scenario.images(package)
    assert FACTS["VF_IMAGE"] not in scenario.images(package)
    assert len(ours) == len(theirs) and package.env == oracle.env
    assert bumps.machine(oracle, ()) is oracle  # nothing moved: the oracle's machine as it is


def test_the_package_world_answers_the_package_at_its_pins() -> None:
    built = bumps.answers(world.build_world(INSTALL))
    new, sha = REGISTRY.setting("TF_VERSION").default, TF["tarball_sha256"]
    tarball, folder = f"tensorfold-{new}-linux-aarch64.tar.gz", "{BASE}/tensorfold"
    ps, ps_ref = PS_FOLDER, REGISTRY.setting("PS_REF").default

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
    every = json.dumps([[rule.argv, rule.cwd, rule.stdin, [vars(r) for r in rule.responses]]
                        for rule in built.rules.values()])  # fmt: skip
    assert [pin.old for pin in compare.bumps() if pin.old in every] == []  # every oracle value moved
    for folder in ("{BASE}/polystrata/", "{BASE}/blazux/"):  # every oracle folder too
        assert folder not in every and f'"{folder.rstrip("/")}"' not in every, folder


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
    velo = "{BASE}/velogb10/velogb10/gb10_inference"  # held where the oracle has it (R31-12)
    assert stubs["bash"] - stubs["package"] >= {old} and stubs["package"] - stubs["bash"] >= {new}
    assert velo in stubs["bash"] & stubs["package"]
    assert len(stubs["bash"]) == len(stubs["package"])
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
