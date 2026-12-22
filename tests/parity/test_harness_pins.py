"""The comparator's `pins` tolerance and the world's answers for pinned images (Task 24, ruling R24-7).

A pin tolerance maps only the exact values the declarations pin back to the oracle's unpinned form, on the package's
side: the pin difference is tolerated, while another revision, another digest, a stray argument, or the same pin on
the oracle's side is still reported.
"""

import json

import pytest

from spark_llm.registry import Registry
from tests.parity import cases, compare, scenario, trace, world

REGISTRY = Registry.load()
ABL = REGISTRY.resolve("qwen27b-abl", "tensorfold")
HF = "{BASE}/venv/bin/hf"
LOCAL = "{BASE}/models/qwen27b-abl-mlx"
VLLM = next(pin for pin in REGISTRY.image_pins() if pin.key == ("vllm", "VLLM_IMAGE"))
CYBENCH = next(pin for pin in REGISTRY.image_pins() if pin.key == ("cybench", "agent"))
OTHER_DIGEST = VLLM.reference.rsplit(":", 1)[0] + ":" + "0" * 64
OTHER_REVISION = "0" * 40
INSTALL = cases.Case(scenario="installed", action="install", args=("qwen27b-abl", "tensorfold"))
DRY_INSTALL = cases.Case(scenario="installed", action="install", args=("qwen27b-abl", "tensorfold"), dry_run=True)
CLEANUP = cases.Case(scenario="installed", action="cleanup", args=("containers",))
STATUS = cases.Case(scenario="installed", action="status")


def run(argv: list[str]) -> dict[str, object]:
    return {"kind": "exec", "argv": argv, "cwd": "{WORK}", "env": [], "env_values": {}, "stdin": "none",
            "stdout": "terminal", "stderr": "terminal"}  # fmt: skip


def sides(
    oracle: list[list[str]],
    package: list[list[str]],
    out: tuple[str, str] = ("", ""),
    tree: tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]] = ({}, {}),
    before: dict[str, dict[str, object]] | None = None,
) -> tuple[trace.Result, trace.Result]:
    bash = trace.Result("bash", [run(argv) for argv in oracle], out[0], "", 0, tree=tree[0])
    pkg = trace.Result("package", [run(argv) for argv in package], out[1], "", 0, tree=tree[1], before=before or {})
    return bash, pkg


def download(*more: str) -> list[str]:
    return [HF, "download", ABL.repo, "--include", "4-bit/*", *more, "--local-dir", LOCAL]


# ---------------------------------------------------------------- revisions


def test_a_pinned_revision_is_tolerated_in_an_install() -> None:
    assert ABL.revision is not None
    said = f"Downloading {ABL.repo} at {ABL.revision} (4-bit/*)\n"
    bash, pkg = sides([download()], [download("--revision", ABL.revision)], (f"Downloading {ABL.repo} (4-bit/*)\n",
                                                                              said))  # fmt: skip

    found = compare.compare(bash, pkg, case=INSTALL)

    assert found.ok, found.report()
    assert found.applied == ["pinned-model-revisions"]


def test_a_pinned_revision_is_tolerated_in_a_dry_run_line() -> None:
    assert ABL.revision is not None
    line = " ".join(download())
    pinned = " ".join(download("--revision", ABL.revision))
    bash, pkg = sides([], [], (f"+ {line}\n", f"+ {pinned}\n"))

    assert compare.compare(bash, pkg, case=DRY_INSTALL).ok


@pytest.mark.parametrize(
    "package",
    [
        download("--revision", OTHER_REVISION),  # another revision
        download("--revision", REGISTRY.resolve("cybertiel", "llamacpp").revision or ""),  # another build's
        download("--revision", ABL.revision or "", "--force-download"),  # a stray argument
        download("--revision", ABL.revision or "", "--revision", ABL.revision or ""),  # twice
        download("--revision"),  # half of it
    ],
    ids=["other-revision", "other-builds-revision", "stray-arg", "twice", "half"],
)
def test_anything_but_the_exact_pin_is_still_reported(package: list[str]) -> None:
    bash, pkg = sides([download()], [package])

    assert not compare.compare(bash, pkg, case=INSTALL).ok


def test_a_pin_is_tolerated_only_where_its_entry_applies() -> None:
    # outside an install (its scope), and on the oracle's side (the oracle never pins), the revision is reported
    bash, pkg = sides([download()], [download("--revision", ABL.revision or "")])
    assert not compare.compare(bash, pkg, case=STATUS).ok
    oracle, package = sides([download("--revision", ABL.revision or "")], [download()])
    assert not compare.compare(oracle, package, case=INSTALL).ok


def test_a_downloading_line_with_another_revision_is_reported() -> None:
    bash, pkg = sides([], [], (f"Downloading {ABL.repo}\n", f"Downloading {ABL.repo} at {OTHER_REVISION}\n"))

    assert not compare.compare(bash, pkg, case=INSTALL).ok


# ---------------------------------------------------------------- images


def test_a_pinned_image_is_tolerated_in_argv_output_and_active_json() -> None:
    meta = {"image": VLLM.tag, "image_id": "sha256:" + "1a" * 32}
    pinned = dict(meta, image=VLLM.reference)

    def active(content: dict[str, str]) -> dict[str, dict[str, object]]:
        text = json.dumps(content, indent=1)
        return {"{BASE}/.active.json": {"change": "added", "type": "file", "mode": "0o644", "size": len(text),
                                        "content": text}}  # fmt: skip

    bash, pkg = sides(
        [["docker", "pull", VLLM.tag], ["docker", "run", "--name", "llm-x", VLLM.tag]],
        [["docker", "pull", VLLM.reference], ["docker", "run", "--name", "llm-x", VLLM.reference]],
        (f"image {VLLM.tag}\n", f"image {VLLM.reference}\n"),
        (active(meta), active(pinned)),
    )

    found = compare.compare(bash, pkg, case=cases.Case(scenario="installed", action="start", args=("x", "vllm")))

    assert found.ok, found.report()
    assert found.applied == ["pinned-images"]


@pytest.mark.parametrize("dry", [False, True], ids=["real", "dry"])
def test_cleanup_removing_both_names_is_tolerated(dry: bool) -> None:
    both = ["docker", "rmi", VLLM.reference, VLLM.tag]
    if dry:
        bash, pkg = sides([], [], (f"+ docker rmi {VLLM.tag}\n", f"+ {' '.join(both)}\n"))
    else:
        bash, pkg = sides([["docker", "rmi", VLLM.tag]], [both])

    assert compare.compare(bash, pkg, case=CLEANUP).ok


@pytest.mark.parametrize(
    "package",
    [
        ["docker", "rmi", OTHER_DIGEST, VLLM.tag],  # another digest
        ["docker", "rmi", VLLM.reference, VLLM.tag, "extra"],  # a stray argument
        ["docker", "rmi", VLLM.tag, VLLM.reference],  # the other order is not the package's form
        ["docker", "rmi", VLLM.reference, CYBENCH.tag],  # another image's tag
        # the reference only: it untags the digest of an image the Bash tool pulled by its tag and leaves the image
        # (review of Task 24, F1), where the oracle's `docker rmi <tag>` removes it
        ["docker", "rmi", VLLM.reference],
    ],
    ids=["other-digest", "stray-arg", "order", "other-tag", "reference-only"],
)
def test_a_removal_that_is_not_the_pinned_form_is_reported(package: list[str]) -> None:
    bash, pkg = sides([["docker", "rmi", VLLM.tag]], [package])

    assert not compare.compare(bash, pkg, case=CLEANUP).ok


def test_a_dry_removal_of_the_reference_only_is_reported() -> None:
    bash, pkg = sides([], [], (f"+ docker rmi {VLLM.tag}\n", f"+ docker rmi {VLLM.reference}\n"))

    assert not compare.compare(bash, pkg, case=CLEANUP).ok


def test_the_reference_set_by_the_user_is_removed_by_that_name_on_both_sides() -> None:
    # VLLM_IMAGE set to the pinned reference: the oracle removes that name, and so does the package (review of Task
    # 24, F5), with nothing to map
    bash, pkg = sides([["docker", "rmi", VLLM.reference]], [["docker", "rmi", VLLM.reference]])

    assert compare.compare(bash, pkg, case=CLEANUP).ok


def test_another_digest_in_a_pull_is_reported() -> None:
    bash, pkg = sides([["docker", "pull", VLLM.tag]], [["docker", "pull", OTHER_DIGEST]])

    assert not compare.compare(bash, pkg, case=INSTALL).ok


def script(image: str) -> dict[str, object]:
    text = f'#!/bin/bash\n# SPARK_PATCHED\nimage_name="{image}"\n'
    return {"type": "file", "mode": "0o755", "size": len(text), "content": text}


def test_run_task_sh_rewritten_only_to_pin_the_image_is_no_change() -> None:
    # the recorded Spark's checkout, patched by the Bash tool: the oracle leaves run_task.sh alone, the package pins
    # its image; mapped back, the package's change is the file as it was
    path = "{BASE}/cybench/run_task.sh"
    setup = cases.Case(scenario="installed", action="cybench-setup")
    bash, pkg = sides([], [], tree=({}, {path: {"change": "changed", **script(CYBENCH.reference)}}),
                      before={path: script(CYBENCH.tag)})  # fmt: skip

    assert compare.compare(bash, pkg, case=setup).ok
    other = CYBENCH.reference.rsplit(":", 1)[0] + ":" + "0" * 64
    bash, pkg = sides([], [], tree=({}, {path: {"change": "changed", **script(other)}}),
                      before={path: script(CYBENCH.tag)})  # fmt: skip
    assert not compare.compare(bash, pkg, case=setup).ok


# ---------------------------------------------------------------- tools


@pytest.mark.parametrize(("version", "ok"), [(REGISTRY.tools["huggingface_hub"], True), ("0.0.1", False)])
def test_a_pinned_tool_is_tolerated_and_another_version_is_not(version: str, ok: bool) -> None:
    pip = ["{BASE}/venv/bin/pip", "install", "-q", "-U"]
    bash, pkg = sides([[*pip, "huggingface_hub[cli]"]], [[*pip, f"huggingface_hub[cli]=={version}"]])

    assert compare.compare(bash, pkg, case=INSTALL).ok == ok


# ---------------------------------------------------------------- the entries and the declarations


def test_the_pin_entries_cover_exactly_what_the_oracle_leaves_unpinned() -> None:
    # every build the oracle's MODELS table has without @revision is in pinned-model-revisions, and nothing else
    entries = {item["id"]: item["tolerates"]["pins"] for item in compare.differences() if "pins" in item["tolerates"]}
    rows = world.oracle_facts({})["models"].split("\n")
    floating = {f"{row.split('|')[0]}:{row.split('|')[1]}" for row in rows if "@" not in row.split("|")[3]}
    assert {spec["build"] for spec in entries["pinned-model-revisions"]} == floating
    images = {(pin.reference, pin.tag) for pin in REGISTRY.image_pins()}
    resolved = {compare.resolve_pin(spec) for spec in entries["pinned-images"]}
    assert {(pin.reference, pin.tag) for pin in resolved if isinstance(pin, compare.ImagePin)} == images


@pytest.mark.parametrize(
    "spec",
    [{"build": "qwen27b:tensorfold"}, {"build": "nope:vllm"}, {"setting": "VLLM_GPU_UTIL"}, {"image": "vllm:X"},
     {"tool": "nope"}, {"build": "qwen27b-abl:tensorfold", "tool": "ninja"}],
    ids=["oracle-pinned-build", "unknown-build", "not-a-pin", "unknown-image", "unknown-tool", "two-kinds"],
)  # fmt: skip
def test_a_pin_spec_that_names_no_new_pin_is_refused(spec: dict[str, str]) -> None:
    # qwen27b:tensorfold is pinned in the oracle too: its spec resolves (both sides pass the revision), so an entry
    # naming it would only hide the oracle's pin; the test of the entries above keeps it out
    if spec == {"build": "qwen27b:tensorfold"}:
        assert isinstance(compare.resolve_pin(spec), compare.RevisionPin)
        return
    with pytest.raises((KeyError, ValueError)):
        compare.resolve_pin(spec)


# ---------------------------------------------------------------- the world


def answer(built: world.World, *argv: str) -> world.Response | None:
    rule = built.rules.get(("W", world.Rule("W", argv, True, None, None, []).key()))
    return None if rule is None else rule.responses[-1]


@pytest.mark.parametrize("name", ["installed", "spark"])
def test_the_world_answers_a_pinned_reference_as_its_tag(name: str) -> None:
    # a synthetic machine whose kit lists the image under both names, and the recorded Spark (its tag's image ID is
    # the one the pin was read with)
    case = cases.Case(scenario=name, action="start", args=("qwen27b-abl", "vllm"))
    built = world.build_world(case)
    for argv in (["docker", "image", "inspect"], ["docker", "image", "inspect", "-f", "{{.Id}}"]):
        tag, ref = answer(built, *argv, VLLM.tag), answer(built, *argv, VLLM.reference)
        assert tag is not None and ref is not None
        assert (ref.stdout, ref.stderr, ref.status) == (tag.stdout, tag.stderr, tag.status)


def test_a_synthetic_image_without_the_pinned_digest_does_not_answer_it() -> None:
    # the tag there, its image carrying another digest (listed by the tag only): the reference is a missing image
    image = scenario.kits()["img-vllm"].images[VLLM.tag]
    machine = scenario.Scenario.model_validate({"name": "t", "description": "d", "images": {VLLM.tag: image}})
    built = world.World()
    world._docker(built, STATUS, world.oracle_facts({}), machine)

    tag = answer(built, "docker", "image", "inspect", VLLM.tag)
    ref = answer(built, "docker", "image", "inspect", VLLM.reference)
    assert tag is not None and tag.status == 0
    assert ref is not None
    assert (ref.status, ref.stderr) == (1, f"Error response from daemon: No such image: {VLLM.reference}\n")


def test_a_recorded_tag_of_another_image_does_not_answer_the_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    # neither the pin's image nor the one it was bumped from (Task 31: tests/unit/test_parity_bumps.py)
    monkeypatch.setitem(world.PINNED_IMAGE_IDS, VLLM.reference, "sha256:" + "f" * 64)
    monkeypatch.setitem(world.BUMPED_IMAGE_IDS, VLLM.reference, "sha256:" + "e" * 64)
    built = world.build_world(cases.Case(scenario="spark", action="start", args=("qwen27b-abl", "vllm")))

    assert answer(built, "docker", "image", "inspect", VLLM.tag) is not None
    assert answer(built, "docker", "image", "inspect", VLLM.reference) is None


def test_each_kit_image_listed_by_digest_is_the_pin_of_its_tag() -> None:
    pins = {pin.reference: pin.tag for pin in REGISTRY.image_pins()}
    for kit in scenario.kits().values():
        for name, image in kit.images.items():
            if name in pins:
                assert kit.images.get(pins[name]) == image, (kit.name, name)
    listed = {name for kit in scenario.kits().values() for name in kit.images}
    assert set(pins) <= listed


def test_the_pinned_image_ids_name_only_declared_pins() -> None:
    assert set(world.PINNED_IMAGE_IDS) <= {pin.reference for pin in REGISTRY.image_pins()}


def test_the_world_answers_a_pinned_download_as_the_oracles() -> None:
    # an install's `hf download` (a build's, the drafter's) and the Hugging Face CLI's pip, in the package's pinned
    # form, get the oracle's answer (its effects: the weights kit), for the pins the oracle lacks only
    built = world.build_world(cases.Case(scenario="empty-home", action="install", args=("qwen27b-abl", "tensorfold")))
    drafter = REGISTRY.setting("DRAFTER_27B_REPO")
    assert ABL.revision is not None and drafter.revision is not None
    pairs = [
        (download(), download("--revision", ABL.revision)),
        ([HF, "download", drafter.default, "--local-dir", "{BASE}/models/qwen27b-dflash2"],
         [HF, "download", drafter.default, "--revision", drafter.revision, "--local-dir",
          "{BASE}/models/qwen27b-dflash2"]),
        (["{BASE}/venv/bin/pip", "install", "-q", "-U", "huggingface_hub[cli]"],
         ["{BASE}/venv/bin/pip", "install", "-q", "-U", f"huggingface_hub[cli]=={REGISTRY.tools['huggingface_hub']}"]),
    ]  # fmt: skip
    for oracle, package in pairs:
        assert answer(built, *oracle) is not None
        assert answer(built, *package) == answer(built, *oracle)
    assert answer(built, *download("--revision", OTHER_REVISION)) is None  # another revision: no answer
    stock = REGISTRY.resolve("qwen27b", "tensorfold")  # pinned in the oracle too: one form only, the oracle's
    assert stock.revision is not None
    stock_dl = [
        HF,
        "download",
        stock.repo,
        "--revision",
        stock.revision,
        "--local-dir",
        "{BASE}/models/" + stock.folder,
    ]
    assert answer(built, *stock_dl) is not None
    assert answer(built, *stock_dl[:-2], "--revision", stock.revision, *stock_dl[-2:]) is None
