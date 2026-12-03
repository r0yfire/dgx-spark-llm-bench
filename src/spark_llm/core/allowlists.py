"""The environment allow-lists of spark-llm.sh: the only variables of the caller's environment a program the package
starts gets, so credentials exported in the calling shell (HF_TOKEN, cloud keys, OPENAI_API_KEY...) never reach
third-party code. Each list is a Bash `case` allow-list: a name is kept when it is one of `names` or starts with one
of `prefixes` (`LC_*` is the prefix `LC_`)."""

from collections.abc import Mapping
from dataclasses import dataclass

from spark_llm.environment import Environment


@dataclass(frozen=True)
class AllowList:
    names: frozenset[str]
    prefixes: tuple[str, ...]

    def apply(self, source: Mapping[str, str], **extra: str) -> Environment:
        """The variables of `source` this list keeps, with `extra` added on top (replacing any of the same name)."""
        return Environment.scrubbed(source, names=self.names, prefixes=self.prefixes).with_(**extra)


# The names both lists keep.
_SHELL = frozenset({"PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TERM", "TZ", "TMPDIR"})

# scrub_env: what a native engine's server (and auth-proxy.py) gets.
NATIVE = AllowList(
    names=_SHELL | {"LD_LIBRARY_PATH", "OMP_NUM_THREADS"},
    prefixes=(
        "LC_",
        "XDG_",
        "CUDA_",
        "NVIDIA_",
        "NCCL_",
        "CUBLAS_",
        "PYTORCH_",
        "TORCH_",
        "TRITON_",
        "PYTHON",
        "STRATA_",
        "TENSORFOLD_",
    ),
)

# vf_env_keep: what a recipe's own start script (blazux's serve.sh, myllmbox's run.sh) gets.
RECIPE = AllowList(names=_SHELL, prefixes=("LC_", "DOCKER_"))


def native_env(source: Mapping[str, str], **extra: str) -> Environment:
    """A native server's environment: `source` reduced to NATIVE, plus `extra` (its key variable, its settings)."""
    return NATIVE.apply(source, **extra)


def recipe_env(source: Mapping[str, str], **extra: str) -> Environment:
    """A recipe script's environment: `source` reduced to RECIPE, plus `extra` (VLLM_API_KEY, its settings)."""
    return RECIPE.apply(source, **extra)
