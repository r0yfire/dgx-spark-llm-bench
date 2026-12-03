"""The environment of a process the package starts: always a complete, explicit value, never an overlay.

A process gets exactly `as_dict()`. Nothing here reads `os.environ`: the caller's environment reaches this module only
as the mapping cli.py puts in `Settings.env`, and only when a caller passes it to `inherit` or `scrubbed`.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self


def _checked(name: object, value: object) -> tuple[str, str]:
    # Messages name the variable, never its value: values can be secrets.
    if not isinstance(name, str) or not name or "=" in name or "\0" in name:
        raise ValueError(f"not a usable environment variable name: {name!r}")
    if not isinstance(value, str):
        raise TypeError(f"the value of the environment variable {name} is not text")
    if "\0" in value:
        raise ValueError(f"the value of the environment variable {name} holds a NUL character")
    return name, value


@dataclass(frozen=True, init=False, repr=False)
class Environment:
    """A set of environment variables, immutable. Its repr and str show the names only."""

    _pairs: tuple[tuple[str, str], ...]  # sorted by name, so equal environments compare and hash equal

    def __init__(self, variables: Mapping[str, str] | None = None) -> None:
        """`Environment()` is empty; `Environment(mapping)` holds a copy of `mapping`."""
        pairs = (_checked(name, value) for name, value in (variables or {}).items())
        object.__setattr__(self, "_pairs", tuple(sorted(pairs)))

    @classmethod
    def inherit(cls, source: Mapping[str, str]) -> Self:
        """Every variable of `source`, copied: the explicit way to pass a caller's whole environment on."""
        return cls(source)

    @classmethod
    def scrubbed(cls, source: Mapping[str, str], *, names: frozenset[str], prefixes: tuple[str, ...]) -> Self:
        """The variables of `source` whose name is in `names` or starts with one of `prefixes`: a Bash `case`
        allow-list, where `PATH` is a name and `LC_*` is the prefix `LC_` (spark-llm.sh's scrub_env, vf_env_keep)."""
        return cls({name: value for name, value in source.items() if name in names or name.startswith(prefixes)})

    def with_(self, **pairs: str) -> Self:
        """A new environment with `pairs` added, or replacing the variables of the same names."""
        return type(self)(dict(self._pairs) | pairs)

    def names(self) -> list[str]:
        return [name for name, _ in self._pairs]

    def as_dict(self) -> dict[str, str]:
        """The variables as a new dict: exactly what the process gets."""
        return dict(self._pairs)

    def __repr__(self) -> str:
        return f"Environment(names={self.names()!r})"
