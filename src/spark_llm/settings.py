"""The settings every module receives by injection: the documented environment variables, read once."""

import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from spark_llm.errors import SparkLlmError

DEFAULT_PORT = 8000
DEFAULT_BIND = "0.0.0.0"
DEFAULT_CTX = 262144

# Bash's own check, [[ $BIND =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]]: it accepts 999.1.1.1 too. [0-9], not \d (which
# matches non-ASCII digits), and fullmatch, not $ (which lets a trailing newline through).
_IPV4 = re.compile(r"[0-9]{1,3}(\.[0-9]{1,3}){3}")
_DIGITS = re.compile(r"[0-9]+")


def _whole_number(value: str, message: str) -> int:
    if _DIGITS.fullmatch(value) is None:
        raise SparkLlmError(message)
    try:
        return int(value)
    except ValueError:  # more digits than int() converts (4300 by default): still a message, not a traceback
        raise SparkLlmError(message) from None


def _read_only(env: Mapping[str, str]) -> Mapping[str, str]:
    # A view of a copy that nothing else holds, so the environment cannot change after it was read.
    return MappingProxyType(dict(env))


class Settings(BaseModel):
    """What the user asked for, from the environment and the command line."""

    # env may hold secrets (HF_TOKEN, API keys): repr=False keeps it out of repr() and str(), exclude=True out of
    # model_dump() and model_dump_json(), and hide_input_in_errors keeps pydantic from printing the input of a failed
    # validation.
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    home: Path
    port: int = DEFAULT_PORT
    bind: str = DEFAULT_BIND
    ctx: int = DEFAULT_CTX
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
        Bash's `${VAR:-default}`. Raises SparkLlmError (exit 1) for a BIND, PORT or CTX that is not usable."""
        home = env.get("SPARK_LLM_HOME")
        if not home:
            if "HOME" not in env:
                raise SparkLlmError("cannot find the state folder: set SPARK_LLM_HOME or HOME")
            home = f"{env['HOME']}/spark-llm"
        port = env.get("PORT") or str(DEFAULT_PORT)
        bind = env.get("BIND") or DEFAULT_BIND
        ctx = env.get("CTX", "")
        if _IPV4.fullmatch(bind) is None:
            raise SparkLlmError(
                "BIND must be an IPv4 address: 0.0.0.0 (all interfaces) or 127.0.0.1 (this machine only)"
            )
        return cls(
            home=Path(home),
            port=_whole_number(port, f"PORT must be a port number, not '{port}'"),
            bind=bind,
            ctx=_whole_number(ctx, f"CTX must be a whole number of tokens, not '{ctx}'") if ctx else DEFAULT_CTX,
            ctx_asked=bool(ctx),
            yes=yes,
            dry_run=dry_run,
            env=env,
        )
