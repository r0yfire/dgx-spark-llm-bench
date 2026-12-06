"""The schemas of the declaration files: models/*.toml, engines/<name>/engine.toml, benchmarks/<name>/benchmark.toml.

Every model is strict (a TOML value is taken as the type it is, never converted), frozen, and refuses fields it does
not know, so a typo in a file is a load error that names the file and the field (registry.py adds the file).
"""

import json
import re
import string
from collections.abc import Mapping
from typing import Annotated, Literal, Self, assert_never, get_args

from pydantic import BaseModel, ConfigDict, Field, PlainValidator, model_validator

# "setting" is a str that names a declared environment setting (the registry checks it names one).
OptionType = Literal["str", "int", "bool", "list", "map", "setting"]
OptionValue = str | int | bool | list[str] | dict[str, str]


def value_has_type(value: object, type_: OptionType) -> bool:
    """Whether `value` is of the option type `type_` (a bool is not an int)."""
    match type_:
        case "str":
            return isinstance(value, str)
        case "int":
            return isinstance(value, int) and not isinstance(value, bool)
        case "bool":
            return isinstance(value, bool)
        case "list":
            return isinstance(value, list) and all(isinstance(item, str) for item in value)
        case "map":
            return isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in value.items())
        case "setting":
            return isinstance(value, str)
        case _:
            assert_never(type_)


def option_type_of(value: object) -> OptionType | None:
    """The option type `value` has, or None when it has none of them (a str is "str", the first that fits)."""
    return next((type_ for type_ in get_args(OptionType) if value_has_type(value, type_)), None)


def _option_value(value: object) -> OptionValue:
    if option_type_of(value) is None:
        raise ValueError(
            "an option is a string, a whole number, true or false, a list of strings or a table of strings"
        )
    return value  # type: ignore[return-value]  # option_type_of checked it is one of the OptionValue kinds


def compact_json(value: object) -> str:
    """`value` as the oracle writes such JSON: compact, keys in their order (thinking_off, CYBENCH_EXTRA_BODY): speed's
    --extra-body from thinking_off (spark-llm.sh 1651, 1662) and, from Task 22, Cybench's CYBENCH_EXTRA_BODY (1750),
    whose JSON tests/unit/test_declarations.py checks against the oracle's."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


class _Schema(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")


COMMIT = re.compile(r"[0-9a-f]{40}")
# An image pinned by digest: `<repo>@sha256:<64 hex digits>` (the form `docker image inspect` prints in RepoDigests).
PINNED_IMAGE = re.compile(r"(?P<repo>[a-z0-9][a-z0-9._/:-]*)@sha256:[0-9a-f]{64}")


def check_image_tags(
    image_tags: Mapping[str, str], images: Mapping[str, str], env: list[EnvSetting], *, table: str = "image_tags"
) -> None:
    """Each `image_tags` entry: the tag an image pinned by digest was read from (Task 24), keyed by the image's name
    in its file (an `images` key, or the setting whose default it is). The image must be pinned by digest, and the tag
    a tag of the same repo (`<repo>:<tag>`). `tracks` entries are checked the same way (`table` names the table)."""
    defaults = {setting.name: setting.default for setting in env}
    for name, tag in image_tags.items():
        image = images.get(name, defaults.get(name))
        if image is None:
            raise ValueError(f"{table}.{name} names no image or setting of this file")
        pinned = PINNED_IMAGE.fullmatch(image)
        if pinned is None:
            raise ValueError(f"{table}.{name}: {image!r} is not pinned by digest")
        repo = pinned.group("repo")
        if not (tag.startswith(f"{repo}:") and "@" not in tag and "/" not in tag.removeprefix(f"{repo}:")):
            raise ValueError(f"{table}.{name}: {tag!r} is not a tag of {repo}")


# A `tracks` value that holds its pin: `held: <why it must not move>` (ruling R25-7).
HELD = "held: "


def check_tracks(
    tracks: Mapping[str, str],
    image_tags: Mapping[str, str],
    images: Mapping[str, str],
    pins: Mapping[str, str],
    env: list[EnvSetting],
) -> None:
    """Each `tracks` entry: what `spark-llm pins check` follows upstream, where the file does not say it otherwise.
    Either the tag of an image pinned by digest that has no `image_tags` entry (cleanup removes such an image by its
    digest alone, as the oracle does: the tag is only what the digest was read from), checked as an `image_tags` entry
    is (an image has one or the other); or `held: <reason>` for any pin of the file (a [pins] key, an image, a setting)
    that must not move: pins check reports what upstream has and why it is held, never that it is outdated."""
    tags = {}
    for name, value in tracks.items():
        if not value.startswith(HELD):
            tags[name] = value
        elif not value.removeprefix(HELD).strip():
            raise ValueError(f"tracks.{name}: a held pin needs its reason (`held: <reason>`)")
        elif name not in pins and name not in images and name not in {setting.name for setting in env}:
            raise ValueError(f"tracks.{name} names no pin, image or setting of this file")
    check_image_tags(tags, images, env, table="tracks")
    for name in tags:
        if name in image_tags:
            raise ValueError(f"tracks.{name}: already in image_tags, whose tag pins check follows")


class Build(_Schema):
    """One row of the oracle's MODELS table: a model on one engine, and the engine options that build takes."""

    model: str
    engine: str
    title: str
    repo: str  # the Hugging Face repo, without a revision
    revision: str | None = None  # the part after `@`; None: not pinned yet
    include: list[str] = []  # the `--include` patterns, in order
    folder: str  # under models/ in the state folder
    served: str  # the served model name
    disk_gb: int = 80  # GB an install needs (disk_gb; DeepSeek's is computed by its engine)
    options: dict[str, Annotated[OptionValue, PlainValidator(_option_value)]] = {}


class AiderSettings(_Schema):
    """A model's settings for Aider's benchmark (aider-polyglot.sh model_settings, 93-133, whose `case` on the model's
    name they replace): its recommended sampling, the same as for Cybench, and its chat template's thinking switches.
    Nothing is converted: each value is written into Aider's model settings as the TOML gives it."""

    temperature: float  # use_temperature
    top_p: float | None = None  # extra_params.top_p; None: not sent (the model's own default)
    extra_body: dict[str, int | float] = {}  # sampling sent in extra_body, before chat_template_kwargs, in order
    enable_thinking: bool = False  # the template's switch: `enable_thinking: true` or `false` with thinking on or off
    thinking_off_effort: str | None = None  # a template without that switch: the effort that stands for thinking off
    efforts: list[str] = []  # the reasoning_effort words the template takes (sent quoted)
    effort_number: str | None = None  # a pattern for the whole of a numeric effort the template takes (sent as is)
    effort_message: str  # the refusal of any other AIDER_EFFORT; `{effort}` is the value given

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.effort_number is not None:
            try:
                re.compile(self.effort_number)
            except re.error as error:
                raise ValueError(f"effort_number {self.effort_number!r} is not a regular expression: {error}") from None
        if self.enable_thinking and self.thinking_off_effort is not None:
            raise ValueError("a template turns thinking off by enable_thinking or by an effort, not both")
        return self


class Model(_Schema):
    """A model: its names, its request settings, and its builds, the first being its default engine."""

    id: str
    aliases: list[str] = []
    thinking_off: dict[str, object]  # the request field that turns its thinking off (thinking_off)
    # Cybench sampling (write_env): None when the oracle has none for the model (it then refuses to run Cybench).
    cybench_temperature: float | None = None
    cybench_extra: dict[str, object] | None = None
    # Aider's model settings: None when the oracle has none for the model (it then refuses to run Aider).
    aider: AiderSettings | None = None
    builds: list[Build] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.cybench_temperature is None) != (self.cybench_extra is None):
            raise ValueError("cybench_temperature and cybench_extra go together")
        for build in self.builds:
            if build.model != self.id:
                raise ValueError(f"build of model '{build.model}' listed under '{self.id}'")
        return self


class EnvSetting(_Schema):
    """An environment variable an engine (or benchmark) reads, with the oracle's default and check.

    `message` is the oracle's message, with `{NAME}` where it shows the value of the variable NAME (this setting, PORT,
    or another setting): `problem` fills them in.
    """

    name: str
    default: str
    keep_empty: bool = False  # True: Bash's ${NAME-default}, an empty value stays empty; False: ${NAME:-default}
    choices: list[str] | None = None
    pattern: str | None = None  # a regular expression the whole value must match (Bash's ^...$)
    differs_from: str | None = None  # the value must not equal this other variable's (VG_PORT and PORT)
    message: str | None = None
    # When the oracle checks it: on every start whatever the engine, on a start of this engine, on its install.
    checked: Literal["start", "engine_start", "install"] = "start"
    # A Hugging Face repo setting (a drafter's): the commit its default repo is downloaded at. Another repo is
    # downloaded as given, at its head: the pin is the default's.
    revision: str | None = None

    @model_validator(mode="after")
    def _rules(self) -> Self:
        if self.revision is not None and not COMMIT.fullmatch(self.revision):
            raise ValueError(f"revision {self.revision!r} is not a commit (40 hex digits)")
        ruled = self.choices is not None or self.pattern is not None or self.differs_from is not None
        if ruled and self.message is None:
            raise ValueError("a rule needs its message (the oracle's)")
        if not ruled and self.message is not None:
            raise ValueError("a message goes with a rule (choices, pattern or differs_from)")
        if self.choices is not None and self.default not in self.choices:
            raise ValueError(f"the default '{self.default}' is not one of the choices")
        if self.pattern is not None:
            try:
                re.compile(self.pattern)
            except re.error as error:
                raise ValueError(f"pattern {self.pattern!r} is not a regular expression: {error}") from None
        return self

    def is_set(self, env: Mapping[str, str]) -> bool:
        """Whether `env` gives the value, rather than the default standing in: the variable is set, and not empty
        unless keep_empty (`${NAME:-default}` takes an empty value as unset)."""
        value = env.get(self.name)
        return value is not None and (value != "" or self.keep_empty)

    def value_in(self, env: Mapping[str, str]) -> str:
        """The value the oracle uses: the variable's, or the default when it is unset (or empty, unless keep_empty)."""
        return env[self.name] if self.is_set(env) else self.default

    def problem(self, value: str, context: Mapping[str, str]) -> str | None:
        """The oracle's message when `value` breaks this setting's rule, else None. `context` holds the other values the
        rule or the message names (PORT, TF_VERSION)."""
        ok = (
            (self.choices is None or value in self.choices)
            and (self.pattern is None or re.fullmatch(self.pattern, value) is not None)
            and (self.differs_from is None or value != context[self.differs_from])
        )
        if ok or self.message is None:
            return None
        return self.message.format_map({**context, self.name: value})

    def message_fields(self) -> set[str]:
        """The variables the message shows."""
        if self.message is None:
            return set()
        return {field for _, field, _, _ in string.Formatter().parse(self.message) if field is not None}


class ModelFile(_Schema):
    """A models/<family>.toml file: the family's models, and the settings its builds name (a drafter's repo)."""

    env: list[EnvSetting] = []
    models: list[Model] = Field(min_length=1)


class OptionSpec(_Schema):
    """An option an engine's builds can (or must) carry."""

    name: str
    type: OptionType
    required: bool = False
    choices: list[str] | None = None  # for type str: the values it takes

    @model_validator(mode="after")
    def _choices(self) -> Self:
        if self.choices is not None and self.type != "str":
            raise ValueError("choices go with type str")
        return self

    def problem(self, value: object) -> str | None:
        """What is wrong with `value` for this option ("int, not str"), or None."""
        got = option_type_of(value) or type(value).__name__
        if self.choices is not None:
            if isinstance(value, str) and value in self.choices:
                return None
            shown = f"'{value}'" if isinstance(value, str) else got
            return f"one of {' '.join(self.choices)}, not {shown}"
        return None if value_has_type(value, self.type) else f"{self.type}, not {got}"


class EngineSpec(_Schema):
    """An engine's facts: engines/<folder>/engine.toml."""

    name: str
    title: str
    order: int  # its place wherever the engines are listed (status, stop, cleanup)
    kind: Literal["docker", "native"]
    formats: list[str]
    auth: Literal["native", "middleware", "proxy"]  # the server's own key option, vLLM's middleware, or the key proxy
    must_refuse_extra: list[str] = []  # routes beyond /v1/chat/completions that must refuse a request without the key
    max_ctx: int | None = None
    default_ctx: int | None = None  # None: the global default (CTX)
    images: dict[str, str] = {}
    # The tag each image pinned by digest was read from (check_image_tags): cleanup removes it with the digest.
    image_tags: dict[str, str] = {}
    # What `pins check` follows where the file does not say it otherwise: an image's tag, or `held: <reason>`
    # (check_tracks).
    tracks: dict[str, str] = {}
    pins: dict[str, str] = {}  # what its pinned sources fix: commits, versions, SHA-256s, URLs, names
    paths: dict[str, str] = {}  # its files and folders, relative to the state folder (SPARK_LLM_HOME)
    env: list[EnvSetting] = []
    options: list[OptionSpec] = []

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_image_tags(self.image_tags, self.images, self.env)
        check_tracks(self.tracks, self.image_tags, self.images, self.pins, self.env)
        if self.default_ctx is not None and self.max_ctx is not None and self.default_ctx > self.max_ctx:
            raise ValueError(f"default_ctx {self.default_ctx} is above max_ctx {self.max_ctx}")
        names = [option.name for option in self.options]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f"option {name} is declared twice")
        for key, path in self.paths.items():
            if not _inside_state_folder(path):
                raise ValueError(f"paths.{key}: {path!r} is not a path inside the state folder")
        return self


def _inside_state_folder(path: str) -> bool:
    """Whether `path`, joined to the state folder (Engine.path), names something strictly inside it, spelled one
    way: relative, and every `/`-separated part a name, not empty (`a//b`, `a/`), blank, `.` or `..`. `.` alone would
    be the state folder itself, which `cleanup weights` would then remove (checkpoint 4, F1)."""
    return not path.startswith("/") and all(part.strip() and part not in (".", "..") for part in path.split("/"))


class BenchmarkSpec(_Schema):
    """A benchmark's facts: benchmarks/<folder>/benchmark.toml."""

    name: str
    title: str
    images: dict[str, str] = {}
    image_tags: dict[str, str] = {}  # as EngineSpec's
    tracks: dict[str, str] = {}  # as EngineSpec's
    pins: dict[str, str] = {}
    env: list[EnvSetting] = []

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_image_tags(self.image_tags, self.images, self.env)
        check_tracks(self.tracks, self.image_tags, self.images, self.pins, self.env)
        return self


class ToolPins(_Schema):
    """tools.toml: the tools installed from PyPI, each at its pinned version (the Spark's, Task 24; "" would install
    the latest, as the oracle does, and tests/unit/test_pins.py refuses it)."""

    pypi: dict[str, str]
