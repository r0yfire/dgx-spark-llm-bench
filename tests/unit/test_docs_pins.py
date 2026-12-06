"""The pin values the docs write by hand are the declarations' (docs/pins.md, "Bumping a pin"): README.md's "What is
pinned" table and its `VLLM_IMAGE` and `LLAMA_IMAGE` defaults, Cybench's pins on its page, Aider's commits on its page
and vllm-flash's image tag on its page. So a bumped pin fails here until its docs follow. And no full commit hash or
image digest written in README.md or docs/ (code blocks aside) is one that no declaration holds."""

import re
from collections.abc import Iterator
from pathlib import Path

from spark_llm.registry import Registry
from tests.unit.machine import registry
from tests.unit.test_pins import SPARK_DRAFTER, SPARK_IMAGES, SPARK_REVISIONS, SPARK_TOOLS

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "spark_llm"
README = ROOT / "README.md"
HASHES = re.compile(r"(?<![0-9a-f])(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})(?![0-9a-f])")
FENCE = re.compile(r"^ {0,3}(```|~~~)")


def section(text: str, heading: str) -> list[str]:
    """The lines of the `## <heading>` section."""
    lines = text.splitlines()
    start = lines.index(f"## {heading}") + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start:end]


def table(lines: list[str]) -> list[list[str]]:
    """The data rows of the first table in `lines`, as cells (header and separator left out)."""
    rows = [line.strip().strip("|").split("|") for line in lines if line.startswith("|")]
    return [[cell.strip() for cell in row] for row in rows[2:]]


def code(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def pin_table_problems(readme: str, reg: Registry) -> tuple[list[str], set[object]]:
    """What in the README's "What is pinned" table is not the declarations' value, and the pins its rows name."""
    problems: list[str] = []
    named: set[object] = set()
    images = {pin.key: pin for pin in reg.image_pins()}
    for what, _where, _bash, pinned in table(section(readme, "What is pinned")):
        [value] = code(pinned)
        build = re.match(r"([\w-]+) on ([\w ]+?): ", what)
        if build:
            for engine in build.group(2).split(" and "):
                named.add((build.group(1), engine))
                if reg.resolve(build.group(1), engine).revision != value:
                    problems.append(f"{build.group(1)} on {engine}: the README says {value}")
        elif "DRAFTER_27B_REPO" in what:
            named.add(SPARK_DRAFTER[0])
            if reg.setting("DRAFTER_27B_REPO").revision != value:
                problems.append(f"the drafter: the README says {value}")
        elif what.startswith(("`VLLM_IMAGE`", "`LLAMA_IMAGE`")) or what.startswith("Cybench's image"):
            key = ("cybench", "agent") if what.startswith("Cybench") else next(k for k in images if f"`{k[1]}`" in what)
            named.add(key)
            tag = re.search(r"the tag `([^`]+)`", what)
            if (images[key].reference, images[key].tag) != (value, tag.group(1) if tag else None):
                problems.append(f"{key}: the README says {value} (the tag {tag.group(1) if tag else None})")
        elif what == "The Cybench checkout":
            named.add("cybench commit")
            if reg.benchmarks["cybench"].pins["commit"] != value:
                problems.append(f"the Cybench checkout: the README says {value}")
        elif what.startswith(("The Hugging Face CLI", "ninja")):
            tool = "huggingface_hub" if what.startswith("The Hugging Face CLI") else "ninja"
            named.add(tool)
            if reg.tools[tool] != value:
                problems.append(f"{tool}: the README says {value}")
        else:
            problems.append(f"a row this test does not know (add it here): {what}")
    return problems, named


def test_the_readme_pin_table_is_the_declarations() -> None:
    problems, named = pin_table_problems(README.read_text(), registry())

    assert problems == []
    wanted = {*SPARK_REVISIONS, SPARK_DRAFTER[0], *SPARK_IMAGES, "cybench commit", *SPARK_TOOLS}
    assert named == wanted  # every pin the package added over the Bash tool, and nothing else


def test_a_stale_value_in_the_pin_table_is_found() -> None:
    reg = registry()
    readme = README.read_text()
    revision = reg.resolve("qwen27b-abl", "vllm").revision
    assert revision is not None and readme.count(revision) == 1
    stale = readme.replace(revision, "0" * 40)

    problems, _ = pin_table_problems(stale, reg)

    assert problems == [f"qwen27b-abl on vllm: the README says {'0' * 40}"]


def test_the_readme_image_defaults_are_the_declarations() -> None:
    reg = registry()
    rows = {row[0]: row for row in table(section(README.read_text(), "Settings"))}

    for name in ("VLLM_IMAGE", "LLAMA_IMAGE"):
        [pin] = [pin for pin in reg.image_pins() if pin.key[1] == name]
        assert code(rows[f"`{name}`"][1]) == [reg.setting(name).default, pin.tag]


def test_the_benchmark_and_engine_pages_name_the_declared_pins() -> None:
    reg = registry()
    cybench = (ROOT / "docs" / "benchmarks" / "cybench.md").read_text()
    aider = (ROOT / "docs" / "benchmarks" / "aider.md").read_text()
    vllm_flash = (ROOT / "docs" / "engines" / "vllm-flash.md").read_text()
    spec = reg.engines["vllm-flash"]

    pins = section(cybench, "Pins")
    assert code(" ".join(pins))[:3] == [
        reg.benchmarks["cybench"].pins["commit"],
        reg.benchmarks["cybench"].images["agent"],
        reg.benchmarks["cybench"].image_tags["agent"],
    ]
    [aider_short, exercises_short] = re.findall(r"Aider at `([0-9a-f]+)`.*the exercises at `([0-9a-f]+)`", aider)[0]
    assert reg.benchmarks["aider"].pins["aider_ref"].startswith(aider_short)
    assert reg.benchmarks["aider"].pins["polyglot_ref"].startswith(exercises_short)
    assert f"`{spec.images['built_prefix']}-{spec.pins['recipe_ref'][:8]}`" in vllm_flash


def prose(text: str) -> Iterator[str]:
    """The lines outside fenced code blocks."""
    inside = False
    for line in text.splitlines():
        if FENCE.match(line):
            inside = not inside
        elif not inside:
            yield line


def test_no_hash_or_digest_in_the_docs_is_one_no_declaration_holds() -> None:
    declared = {found for path in PACKAGE.rglob("*.toml") for found in HASHES.findall(path.read_text())}
    docs = [README, *sorted((ROOT / "docs").rglob("*.md"))]

    stale = [
        f"{path.relative_to(ROOT)}: {found}"
        for path in docs
        for line in prose(path.read_text())
        for found in HASHES.findall(line)
        if found not in declared
    ]

    assert stale == []
    assert len(declared) > 20
