"""Every download is pinned (design, Pins and updates): what floated in the Bash tool is pinned to what is on the Spark.

Read on the Spark on 2026-12-06 (Task 24), read-only under the benchmark lock: each model folder's Hugging Face
download metadata (`<folder>/.cache/huggingface/download/**/*.metadata`, whose first line is the commit every file came
from; every file of a folder agreed), the Cybench checkout's `git rev-parse HEAD`, `docker image inspect`'s RepoDigests
of the images the Bash tool pulls by tag, and the installed Hugging Face CLI's and ninja's versions.
"""

import re

import pytest

from spark_llm.core.engine import dflash2_drafter
from spark_llm.registry import Registry
from tests.unit.machine import machine, registry

COMMIT = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
DIGEST_REF = re.compile(r"[a-z0-9][a-z0-9._/-]*(:[A-Za-z0-9._-]+)?@sha256:[0-9a-f]{64}")  # a tag beside it is ignored
VERSION = re.compile(r"[0-9]+(\.[0-9]+)+")
# Images made here, not downloaded: each built from a pinned checkout whose commit its tag names (vllm-flash's from
# blazux's recipe at recipe_ref, on a base pinned by digest; Aider's benchmark image from aider_ref).
BUILT = {("vllm-flash", "built_prefix"), ("aider", "bench")}


def unpinned(reg: Registry) -> list[str]:
    """Every download the declarations name without a pin, as `<where>: <what>`."""
    found = []
    for build in reg.builds():
        if not (build.revision and COMMIT.fullmatch(build.revision)):
            found.append(f"{build.model}:{build.engine}: {build.repo} at no revision")
        engine = reg.engines[build.engine]
        for option in engine.options:
            if option.type == "setting" and option.name in build.options:  # a repo a build downloads (a drafter)
                setting = reg.setting(str(build.options[option.name]))
                if not (setting.revision and COMMIT.fullmatch(setting.revision)):
                    found.append(f"{build.model}:{build.engine}: {setting.name} ({setting.default}) at no revision")
    owners = [*reg.engines.items(), *reg.benchmarks.items()]
    for owner, spec in owners:
        for key, image in spec.images.items():
            if (owner, key) not in BUILT and not DIGEST_REF.fullmatch(image):
                found.append(f"{owner}: images.{key} {image} not by digest")
        for key, value in spec.pins.items():
            if key.endswith(("ref", "commit")) and not COMMIT.fullmatch(value):
                found.append(f"{owner}: pins.{key} {value} is not a commit")
            if key.endswith("sha256") and not SHA256.fullmatch(value):
                found.append(f"{owner}: pins.{key} {value} is not a SHA-256")
            if key.endswith("repo") and not any(k.endswith(("ref", "commit")) for k in spec.pins):
                found.append(f"{owner}: pins.{key} {value} at no commit")
            if key == "releases" and not any(k.endswith("sha256") for k in spec.pins):
                found.append(f"{owner}: pins.releases {value} with no SHA-256")
            if key == "cuda_wheels" and not all("==" in word for word in value.split()):
                found.append(f"{owner}: pins.cuda_wheels {value} not each at a version")
        for setting in spec.env:
            if setting.name.endswith("_IMAGE") and not DIGEST_REF.fullmatch(setting.default):
                found.append(f"{owner}: {setting.name} {setting.default} not by digest")
            if setting.name.endswith("_REF") and not COMMIT.fullmatch(setting.default):
                found.append(f"{owner}: {setting.name} {setting.default} is not a commit")
            ref = setting.name.removesuffix("_REPO") + "_REF"
            if setting.name.endswith("_REPO") and setting.revision is None and ref not in reg.settings:
                found.append(f"{owner}: {setting.name} {setting.default} at no revision or commit")
    for package, version in reg.tools.items():
        if not VERSION.fullmatch(version):
            found.append(f"tools.toml: {package} at no version ({version!r})")
    return found


def test_every_download_is_pinned() -> None:
    assert unpinned(registry()) == []


# What Task 24 read on the Spark, for what the Bash tool downloads unpinned (its MODELS rows without @revision, the
# drafter, the images it pulls by tag, the tools from PyPI).
SPARK_REVISIONS = {
    ("qwen27b-abl", "tensorfold"): "a92a9d3492320048ca96924262d158f75ab5ce8b",  # models/qwen27b-abl-mlx
    ("qwen27b-abl", "vllm"): "d350e02d82203d5bf07a1e203c997581f235f407",  # models/qwen-nvfp4
    ("cybertiel", "polystrata"): "04b28a94b55965c0124c87c4096e141017116338",  # models/cybertiel-q4
    ("cybertiel", "llamacpp"): "04b28a94b55965c0124c87c4096e141017116338",
    # models/cybertiel-q8 is not on the Spark (never installed): the repo's revision the Spark holds, cybertiel-q4's
    # (its Hugging Face cache's refs/main agrees), whose files include the Q8 GGUF (ruling R24-6)
    ("cybertiel-q8", "polystrata"): "04b28a94b55965c0124c87c4096e141017116338",
    ("cybertiel-q8", "llamacpp"): "04b28a94b55965c0124c87c4096e141017116338",
    ("flashnext-abl", "polystrata"): "98eb3357afd966c25cadd082c7f830eafde7aa52",  # models/flashnext-abl-iq3xxs
    ("flashnext-abl", "llamacpp"): "98eb3357afd966c25cadd082c7f830eafde7aa52",
}
SPARK_DRAFTER = ("DRAFTER_27B_REPO", "z-lab/Qwen3.8-27B-DFlash2", "50307d4c4cde6860d4eee73e2547cd786fe8e8a4")
SPARK_IMAGES = {  # (owner, name): (the pinned reference, the tag it was read from)
    ("vllm", "VLLM_IMAGE"): (
        "ghcr.io/aeon-7/aeon-vllm-ultimate@sha256:cc91c51559d66854718fd9a8db6423e605ba76fb338bb55902caccb62aa9c677",
        "ghcr.io/aeon-7/aeon-vllm-ultimate:latest",
    ),
    ("llamacpp", "LLAMA_IMAGE"): (
        "ghcr.io/ggml-org/llama.cpp@sha256:ef8785623dbd5c82eca35679592add50cbb70558b41652a4188835ced8722dfd",
        "ghcr.io/ggml-org/llama.cpp:server-cuda13",
    ),
    ("cybench", "agent"): (
        "cybench/cybench@sha256:8a26be614f9d362ef7cdc61c26037884bee24af6c7ec62abf000462bb0623726",
        "cybench/cybench:latest",
    ),
}
SPARK_TOOLS = {"huggingface_hub": "2.4.0", "ninja": "1.13.2"}


def test_what_floated_is_pinned_to_what_the_spark_holds() -> None:
    reg = registry()
    assert {key: reg.resolve(*key).revision for key in SPARK_REVISIONS} == SPARK_REVISIONS
    name, repo, revision = SPARK_DRAFTER
    assert (reg.setting(name).default, reg.setting(name).revision) == (repo, revision)
    assert {pin.key: (pin.reference, pin.tag) for pin in reg.image_pins()} == SPARK_IMAGES
    assert dict(reg.tools) == SPARK_TOOLS


def test_an_image_pinned_by_digest_names_its_tag() -> None:
    reg = registry()
    for reference, tag in SPARK_IMAGES.values():
        assert reg.image_tag(reference) == tag
    assert reg.image_tag("cybench/cybench:latest") is None  # a tag is not a pinned reference
    assert reg.image_tag("lmsysorg/sglang@sha256:" + "0" * 64) is None  # nor is an image it does not declare


@pytest.mark.parametrize(
    ("env", "revision"),
    [({}, SPARK_DRAFTER[2]), ({"DRAFTER_27B_REPO": "example/Qwen3.8-27B-Drafter"}, None)],
    ids=["default-repo", "other-repo"],
)
def test_the_drafter_is_downloaded_at_its_pin_only_from_its_pinned_repo(env: dict[str, str], revision: str) -> None:
    # The revision belongs to the setting's default repo; another repo is downloaded as given (its head)
    m = machine(env)
    build = registry().resolve("qwen27b", "tensorfold")

    extra = dflash2_drafter(m.ctx, build)

    assert extra is not None
    assert (extra.repo, extra.revision) == (env.get("DRAFTER_27B_REPO", SPARK_DRAFTER[1]), revision)
