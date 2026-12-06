"""The environment allow-lists of spark-llm.sh: the only variables of the caller's environment a program the package
starts gets, so credentials exported in the calling shell (HF_TOKEN, cloud keys, OPENAI_API_KEY...) never reach
third-party code. Each list is a Bash `case` allow-list: a name is kept when it is one of `names` or starts with one
of `prefixes` (`LC_*` is the prefix `LC_`)."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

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

# What `pins check`'s `git ls-remote` gets (not the oracle's: a lookup of the package's own): the shell's, the proxy
# and certificate settings a network may need, and nothing else (no HF_TOKEN, no cloud key, no GIT_DIR). lookup_env adds
# what makes the lookup anonymous, as pins check's HTTP requests are: no git configuration of the user's, the system's
# or a repository's (so no credential helper, no extra header and no `insteadOf` turning the URL into another), no
# .netrc (git's HTTP transport lets libcurl answer a 401 with the login $HOME/.netrc names, so HOME is the lookup's own
# empty folder) and no prompt, so a repository that asks for credentials fails at once.
LOOKUP = AllowList(
    names=_SHELL
    | {"http_proxy", "https_proxy", "no_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY"}
    | {"SSL_CERT_FILE", "SSL_CERT_DIR", "GIT_SSL_CAINFO", "GIT_SSL_CAPATH"},
    prefixes=("LC_",),
)


def native_env(source: Mapping[str, str], **extra: str) -> Environment:
    """A native server's environment: `source` reduced to NATIVE, plus `extra` (its key variable, its settings)."""
    return NATIVE.apply(source, **extra)


def lookup_env(source: Mapping[str, str], *, folder: Path) -> Environment:
    """`git ls-remote`'s environment for pins check, run in `folder` (an empty folder of its own): `source` reduced to
    LOOKUP, reading no git configuration (the global one is /dev/null, the system one skipped, and no repository's:
    git looks for a repository in `folder` only, never in a folder above it, GIT_CEILING_DIRECTORIES), no .netrc (HOME
    is `folder`: libcurl reads $HOME/.netrc, and the account's own home when HOME is unset) and never prompting."""
    return LOOKUP.apply(
        source,
        HOME=str(folder),
        GIT_TERMINAL_PROMPT="0",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL="/dev/null",
        GIT_CEILING_DIRECTORIES=str(folder.parent),
    )


def recipe_env(source: Mapping[str, str], **extra: str) -> Environment:
    """A recipe script's environment: `source` reduced to RECIPE, plus `extra` (VLLM_API_KEY, its settings)."""
    return RECIPE.apply(source, **extra)
