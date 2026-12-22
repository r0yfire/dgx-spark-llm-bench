"""The active model: `.active` (`<model> <engine> <bind>`) and `.active.json` (the configuration the server was
started with, which the speed benchmark records and the Aider runner reads), written, read and removed as the oracle's
write_active, read_active and stop_all do (spark-llm.sh 1568-1625, 1479)."""

import contextlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from spark_llm.core.apikey import ApiKey
from spark_llm.core.context import Ctx
from spark_llm.errors import SparkLlmError
from spark_llm.ports import has_content
from spark_llm.schema import Build

# What `date +%Y-%m-%dT%H:%M:%S%z` prints: the oracle's `started`, which the package takes from its clock
# (tests/parity/differences.toml, clock-not-date)
STARTED_FORMAT = "%Y-%m-%dT%H:%M:%S%z"
DEFAULT_BIND = "0.0.0.0"  # read_active's ${ACTIVE_B:-0.0.0.0}
# Bash's default IFS splits `read`'s fields on spaces and tabs (a newline ends the line first).
_FIELDS = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class Active:
    """What `.active` names: the build that serves, and the address it listens on."""

    build: Build
    bind: str

    @property
    def model(self) -> str:
        return self.build.model

    @property
    def engine(self) -> str:
        return self.build.engine


def _unwrap_version(meta: dict[str, object]) -> None:
    """The oracle's `meta["vllm_version"] = json.loads(meta["vllm_version"])["version"]`, keeping the value as it came
    on KeyError, ValueError or TypeError (no such key, no answer, not JSON, no "version" in it)."""
    raw = meta.get("vllm_version")
    if not isinstance(raw, str):  # no such key (KeyError); a run config's values are text
        return
    with contextlib.suppress(KeyError, ValueError, TypeError):
        meta["vllm_version"] = json.loads(raw)["version"]


# The shortest key whose text is looked for inside a run config's values and names (a generated key is `sk-local-` and
# 32 hex digits, 41 characters): a shorter, hand-made key (`test`, `4`) is part of a path, a flag or an image ID by
# chance, and is refused only as a whole field (differences.toml, active-json-key-check).
SCANNED_KEY_LENGTH = 16


def _holds(value: object, key: str) -> bool:
    """Whether `key` is in any text of `value`: a string, or the names and values of what it holds."""
    if isinstance(value, str):
        return key in value
    if isinstance(value, dict):
        return any(_holds(name, key) or _holds(item, key) for name, item in value.items())
    if isinstance(value, list):
        return any(_holds(item, key) for item in value)
    return False


class ActiveState:
    """`.active` and `.active.json` in the state folder."""

    def __init__(self, ctx: Ctx) -> None:
        self._ctx = ctx

    def write(self, build: Build, context: str, run_config: Callable[[], Mapping[str, str]]) -> None:
        """write_active, once the server answers: `.active` first (`<model> <engine> <bind>`, a newline after it),
        then `started` from the clock, then `run_config()` (the engine's own keys, whose queries come after
        `started`), then `.active.json`: the keys model, engine, served, ctx (`context`, the CTX text the engine
        passes on: strata's 1048576 when CTX is unset), bind and started, then the run config's (a run config key
        of the same name wins, as in the oracle's dict), `vllm_version` unwrapped from the server's /version JSON,
        written with `json.dump(meta, f, indent=1, sort_keys=True)` (no newline at the end).
        A run config never holds the API key: one that does, in a field's name or anywhere in its value (after the
        unwrapping), is a bug, refused with SparkLlmError (`internal: ...`, naming the field, never the value) before
        `.active.json` is written, so no `.active.json` ever holds the key; the common keys are written as they are,
        whatever key file the user made. A key shorter than SCANNED_KEY_LENGTH is refused only as a whole field name
        or value: inside a longer text it is a coincidence (`test` in a state folder's path), which must not fail a
        start whose server is up. The oracle checks nothing here (differences.toml, active-json-key-check). A start
        returns before this under --dry-run, so getting here then is a bug too."""
        ctx = self._ctx
        if ctx.settings.dry_run:
            raise SparkLlmError("internal: write_active under --dry-run")
        bind = ctx.settings.bind
        ctx.files.write_text(ctx.paths.active, f"{build.model} {build.engine} {bind}\n")
        meta: dict[str, object] = {
            "model": build.model,
            "engine": build.engine,
            "served": build.served,
            "ctx": context,
            "bind": bind,
            "started": ctx.clock.now().strftime(STARTED_FORMAT),
        }
        config = dict(run_config())
        meta.update(config)
        _unwrap_version(meta)
        key = self._key()
        scanned = len(key) >= SCANNED_KEY_LENGTH
        for name in config if key else ():
            in_name = key in name if scanned else key == name
            in_value = _holds(meta[name], key) if scanned else meta[name] == key
            field = "a field's name" if in_name else name if in_value else None
            if field is not None:
                raise SparkLlmError(
                    f"internal: the run config of {build.model} ({build.engine}) holds the API key in {field}:"
                    " .active.json is not written"
                )
        ctx.files.write_text(ctx.paths.active_meta, json.dumps(meta, indent=1, sort_keys=True))

    def read(self) -> Active:
        """read_active: the build and bind address `.active` names. SparkLlmError `no model is running (use
        --start)` when the file is missing or empty; the oracle's `<path> says '<contents>', which this version cannot
        read ...` when its first line does not name a model (not an alias) and an engine it runs on. Its first line
        is split on spaces and tabs as `read -r M E B _` splits it; an empty bind is 0.0.0.0."""
        ctx = self._ctx
        path = ctx.paths.active
        if not has_content(ctx.files, path):  # [ -s "$ACTIVE" ]
            raise SparkLlmError("no model is running (use --start)")
        # a folder there: `read` and `cat` read nothing (and say so on stderr), so it names nothing
        text = "" if ctx.files.is_dir(path) else ctx.files.read_bytes(path).decode("utf-8", "replace")
        fields = _FIELDS.split(text.split("\n", 1)[0].strip(" \t"))
        model, engine, bind = [*fields, "", "", ""][:3]
        found = ctx.registry.models.get(model)
        build = next((b for b in found.builds if b.engine == engine), None) if found is not None else None
        if build is None:
            shown = text.rstrip("\n")  # $(cat "$ACTIVE"): every line, the trailing newlines dropped
            raise SparkLlmError(
                f"{path} says '{shown}', which this version cannot read (written by an older version?):"
                " run --start again"
            )
        return Active(build, bind or DEFAULT_BIND)

    def shown(self) -> str:
        """`.active` as status and the menu show it, `$(cat "$ACTIVE" 2>/dev/null || echo none)`: the file's text
        without its trailing newlines, or `none` when it cannot be read (missing, a folder)."""
        try:
            return self._ctx.files.read_bytes(self._ctx.paths.active).decode("utf-8", "replace").rstrip("\n")
        except OSError:
            return "none"

    def clear(self) -> None:
        """stop_all's `[ "$DRY" = 1 ] || rm -f "$ACTIVE" "$ACTIVE_META"`: both files go, except under --dry-run."""
        if self._ctx.settings.dry_run:
            return
        self._ctx.files.remove(self._ctx.paths.active)
        self._ctx.files.remove(self._ctx.paths.active_meta)

    def _key(self) -> str:
        """The API key when the state folder has one (never made here), else "". A regular file with something in it,
        not `has_content`'s `[ -s ]` (a folder there holds no key): the package's own check that no key reaches
        .active.json, which the oracle does not make (differences.toml, active-json-key-check)."""
        files, key_file = self._ctx.files, self._ctx.paths.key_file
        if not files.is_file(key_file) or files.size(key_file) == 0:
            return ""
        return ApiKey(self._ctx).read()
