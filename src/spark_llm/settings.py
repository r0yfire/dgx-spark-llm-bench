"""The settings every module receives by injection: the documented environment variables, read once."""

import os
import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from spark_llm.errors import SparkLlmError

DEFAULT_PORT = "8000"
DEFAULT_BIND = "0.0.0.0"
DEFAULT_CTX = "262144"

# Bash's own check, [[ $BIND =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]]: it accepts 999.1.1.1 too. [0-9], not \d (which
# matches non-ASCII digits), and fullmatch, not $ (which lets a trailing newline through).
_IPV4 = re.compile(r"[0-9]{1,3}(\.[0-9]{1,3}){3}")


def hf_token(env: Mapping[str, str]) -> str | None:
    """The Hugging Face token, HF_TOKEN in the run's environment (Settings.env), or None when it is unset or empty: the
    one place the package reads it. `hf` reads it from its own environment; `pins check` sends it to huggingface.co
    only. Never printed, logged or put in an argv."""
    return env.get("HF_TOKEN") or None


def _read_only(env: Mapping[str, str]) -> Mapping[str, str]:
    # A view of a copy that nothing else holds, so the environment cannot change after it was read.
    return MappingProxyType(dict(env))


def _absolute(path: Path | None) -> Path | None:
    if path is not None and not path.is_absolute():
        raise ValueError("home and cwd must be absolute paths (from_env makes a relative home absolute)")
    return path


class Settings(BaseModel):
    """What the user asked for, from the environment and the command line.

    PORT, BIND and CTX are the text the Bash script keeps (`${PORT:-8000}`, `${BIND:-0.0.0.0}`, `${CTX:-262144}`), and
    nothing is checked when they are read, as in the script, which runs any command with any of them: a start calls
    `check_bind`, PORT is never checked, and the engines that check CTX check it at their start, each with its own
    message. `home` is always absolute, so every port can require absolute paths. `cwd` is the folder the run started
    in when it was read (a relative SPARK_LLM_HOME is read against it), else None; `folder()` gives it, looking it up
    only when it is needed: where the oracle globs an engine's unquoted *_EXTRA words (`${LLAMA_EXTRA:-...}` holding
    `x*` names the files of the current folder)."""

    # env may hold secrets (HF_TOKEN, API keys): repr=False keeps it out of repr() and str(), exclude=True out of
    # model_dump() and model_dump_json(), and hide_input_in_errors keeps pydantic from printing the input of a failed
    # validation.
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    home: Annotated[Path, AfterValidator(_absolute)]
    cwd: Annotated[Path | None, AfterValidator(_absolute)] = None
    port: str = DEFAULT_PORT
    bind: str = DEFAULT_BIND
    ctx: str = DEFAULT_CTX
    ctx_asked: bool
    yes: bool
    dry_run: bool
    env: Annotated[Mapping[str, str], AfterValidator(_read_only)] = Field(repr=False, exclude=True)

    def __hash__(self) -> int:
        # A frozen model's default hash hashes every field, and a mapping is not hashable: env goes in as its items.
        fields = tuple((name, value) for name, value in self.__dict__.items() if name != "env")
        return hash((fields, frozenset(self.env.items())))

    @classmethod
    def from_env(cls, env: Mapping[str, str], *, yes: bool, dry_run: bool) -> Self:
        """Read the settings from `env` (only cli.py passes os.environ in). An empty value means the default, as in
        Bash's `${VAR:-default}`. A relative SPARK_LLM_HOME (or HOME) is taken from the current folder, which is what
        the script's relative BASE names before any `cd`: joined to it, no link followed and no `..` removed. The
        state folder is a Path, relative or not, so its `.` parts, repeated slashes and a trailing slash are dropped
        (`.` is the current folder, `/x/proj/.` is `/x/proj`), where the oracle keeps BASE as written: every message
        and argv names the absolute, normalized folder (listed: differences.toml, relative-home and
        home-trailing-slash; cleanup's resolved guard keeps `all` off the current folder, the home and their parents).
        Raises SparkLlmError only when neither SPARK_LLM_HOME nor HOME is set (Bash: `HOME: unbound variable`)."""
        home = env.get("SPARK_LLM_HOME")
        if not home:
            if "HOME" not in env:
                raise SparkLlmError("cannot find the state folder: set SPARK_LLM_HOME or HOME")
            home = f"{env['HOME']}/spark-llm"
        path = Path(home)
        ctx = env.get("CTX", "")
        cwd = None if path.is_absolute() else Path(os.getcwd())  # read only for a relative home
        return cls(
            home=path if cwd is None else cwd / path,
            cwd=cwd,
            port=env.get("PORT") or DEFAULT_PORT,
            bind=env.get("BIND") or DEFAULT_BIND,
            ctx=ctx or DEFAULT_CTX,
            ctx_asked=bool(ctx),
            yes=yes,
            dry_run=dry_run,
            env=env,
        )

    def folder(self) -> Path | None:
        """The folder the run is in: `cwd` when it was read, else looked up now; None when it is gone (a removed
        folder), where a glob, as bash's, finds nothing."""
        if self.cwd is not None:
            return self.cwd
        try:
            return Path(os.getcwd())
        except OSError:
            return None

    def check_bind(self) -> None:
        """The oracle's check_bind, which only a start runs (start_model): SparkLlmError (exit 1) unless BIND looks
        like an IPv4 address."""
        if _IPV4.fullmatch(self.bind) is None:
            raise SparkLlmError(
                "BIND must be an IPv4 address: 0.0.0.0 (all interfaces) or 127.0.0.1 (this machine only)"
            )
