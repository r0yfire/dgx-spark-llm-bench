"""The environment allow-lists, read out of the Bash functions they come from (scrub_env, vf_env_keep) and run
against them."""

import re
import secrets
import shutil
import subprocess
from pathlib import Path

from spark_llm.core.allowlists import NATIVE, RECIPE, AllowList, native_env, recipe_env

# The oracle the allow-lists are checked against: the frozen copy in tests/oracle/. The one place its path is named:
# the integration tests import it.
ORACLE_SCRIPT = Path(__file__).resolve().parents[1] / "oracle" / "spark-llm.sh"


def oracle_function(name: str) -> str:
    """The definition of the Bash function `name` in the oracle, from `name(){` to its closing brace."""
    lines = ORACLE_SCRIPT.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"{name}(){{"))
    if lines[start].rstrip().endswith("}"):  # a one-line function
        return lines[start]
    end = next(i for i in range(start, len(lines)) if lines[i] == "}")
    return "\n".join(lines[start : end + 1])


def oracle_allow_list(function: str) -> AllowList:
    """The names and prefixes a Bash `case` allow-list keeps: every arm but the final `*)`, which must drop."""
    arms = [(patterns.split("|"), action.strip()) for patterns, action in re.findall(r"([\w*|]+)\)([^;]*);;", function)]
    drops = [action for patterns, action in arms if patterns == ["*"]]
    kept = [(patterns, action) for patterns, action in arms if patterns != ["*"]]
    assert len(drops) == 1
    assert drops[0].startswith("unset") or drops[0] == "return 1"
    assert kept
    assert all(action in ("", "return 0") for _, action in kept)
    patterns = [pattern for arm, _ in kept for pattern in arm]
    assert all(re.fullmatch(r"[A-Z_]+\*?", pattern) for pattern in patterns)  # only names and `PREFIX*`
    assert len(set(patterns)) == len(patterns)
    return AllowList(
        names=frozenset(pattern for pattern in patterns if not pattern.endswith("*")),
        prefixes=tuple(pattern.removesuffix("*") for pattern in patterns if pattern.endswith("*")),
    )


def test_native_allowlist_matches_oracle() -> None:
    oracle = oracle_allow_list(oracle_function("scrub_env"))

    assert NATIVE.names == oracle.names
    assert sorted(NATIVE.prefixes) == sorted(oracle.prefixes)
    assert len(set(NATIVE.prefixes)) == len(NATIVE.prefixes)


def test_recipe_allowlist_matches_oracle() -> None:
    oracle = oracle_allow_list(oracle_function("vf_env_keep"))

    assert RECIPE.names == oracle.names
    assert sorted(RECIPE.prefixes) == sorted(oracle.prefixes)
    assert len(set(RECIPE.prefixes)) == len(RECIPE.prefixes)


# Every kind of name a case pattern can get wrong: exact names, near names, prefixes, a prefix alone, credentials.
SOURCE_NAMES = [
    "PATH", "PATHX", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TERM", "TZ", "TMPDIR",
    "LD_LIBRARY_PATH", "LD_PRELOAD", "OMP_NUM_THREADS", "LC_ALL", "LC_", "LCALL", "XDG_RUNTIME_DIR",
    "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NCCL_DEBUG", "CUBLAS_WORKSPACE_CONFIG",
    "PYTORCH_CUDA_ALLOC_CONF", "TORCH_HOME", "TRITON_CACHE_DIR", "PYTHON", "PYTHONPATH", "STRATA_API_KEY",
    "TENSORFOLD_HOME", "DOCKER_HOST", "DOCKER_CONFIG", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY",
    "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "CC", "path",
]  # fmt: skip


def source_env() -> dict[str, str]:
    # Values are made here at runtime: a test never holds a real credential or a token-shaped literal.
    return {name: f"value-{secrets.token_hex(4)}" for name in SOURCE_NAMES}


def kept_by_bash(function: str, keep: str, source: dict[str, str]) -> list[str]:
    """The exported names left after running the oracle's allow-list `function` in bash over `source`."""
    bash = shutil.which("bash")  # found here: the PATH in `source` is test data
    assert bash is not None
    result = subprocess.run([bash, "-c", f"{function}\n{keep}\ncompgen -e"], env=source, capture_output=True, text=True)
    assert result.returncode == 0
    return sorted(result.stdout.split())


def test_native_env_keeps_what_scrub_env_keeps() -> None:
    source = source_env()

    oracle = kept_by_bash(oracle_function("scrub_env"), "scrub_env", source)

    assert native_env(source).names() == oracle
    assert native_env(source).as_dict() == {name: source[name] for name in oracle}


def test_recipe_env_keeps_what_vf_env_keep_keeps() -> None:
    source = source_env()
    keep = 'for v in $(compgen -e); do vf_env_keep "$v" || unset "$v" 2>/dev/null || true; done'  # vf_start's loop

    oracle = kept_by_bash(oracle_function("vf_env_keep"), keep, source)

    assert recipe_env(source).names() == oracle
    assert recipe_env(source).as_dict() == {name: source[name] for name in oracle}


def test_hf_token_never_in_native_env() -> None:
    source = source_env()
    credentials = {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN"}

    for env in (native_env(source), recipe_env(source)):
        assert credentials.isdisjoint(env.names())
        assert not any(source[name] in env.as_dict().values() for name in credentials)


def test_extra_variables_go_on_top_of_the_allow_list() -> None:
    source = {"PATH": "/usr/bin", "LANG": "C.UTF-8", "HF_TOKEN": secrets.token_hex(8)}
    key = secrets.token_hex(8)

    native = native_env(source, STRATA_API_KEY=key, LANG="en_US.UTF-8")
    recipe = recipe_env(source, VLLM_API_KEY=key)

    # Compared into bools and Environments (whose repr shows names only), so no failure prints the key or the token.
    native_as_expected = native.as_dict() == {"PATH": "/usr/bin", "LANG": "en_US.UTF-8", "STRATA_API_KEY": key}
    recipe_as_expected = recipe.as_dict() == {"PATH": "/usr/bin", "LANG": "C.UTF-8", "VLLM_API_KEY": key}
    assert native_as_expected
    assert recipe_as_expected
    ours, theirs = native_env(source), NATIVE.apply(source)
    assert ours == theirs
    ours, theirs = recipe_env(source, VLLM_API_KEY=key), RECIPE.apply(source, VLLM_API_KEY=key)
    assert ours == theirs
