"""The registry: the engines, models and benchmarks the package declares, found by folder and checked as they load.

Layout, inside the package:
  engines/<folder>/engine.toml        one engine; <folder> is its name with "-" as "_" (vllm-flash: engines/vllm_flash/)
  models/<NN-family>.toml             a family's models and their builds, read in file-name order, and the settings
                                      its builds name (DRAFTER_27B_REPO)
  benchmarks/<folder>/benchmark.toml  one benchmark (its class: plugin.py beside it, app.benchmark_class)
  tools.toml                          the tools installed from PyPI

A file that does not fit its schema, a build on an engine that has no folder, a build whose options do not match its
engine's declared options, or a setting declared twice stops the load with a message naming the file and the field.
"""

import tomllib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from importlib.resources import files
from importlib.resources.abc import Traversable
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ValidationError

from spark_llm.errors import SparkLlmError
from spark_llm.schema import BenchmarkSpec, Build, EngineSpec, EnvSetting, Model, ModelFile, ToolPins

# The global settings (settings.py): a setting's message may show them besides the declared settings.
GLOBAL_SETTINGS = frozenset({"PORT", "BIND", "CTX"})
# The header line of the oracle's `--list` (list_models).
LIST_HEADER = ("MODEL", "ENGINE", "TITLE   (first engine of a model = its default)")


@dataclass(frozen=True)
class ImagePin:
    """An image pinned by digest and the tag it was read from (an `image_tags` entry): `key` is its owner (an engine
    or a benchmark) and its name there (an `images` key or the setting whose default it is)."""

    key: tuple[str, str]
    reference: str  # `<repo>@sha256:<digest>`
    tag: str  # `<repo>:<tag>`
    setting: str | None = None  # the setting whose default it is; None for an `images` entry


class RegistryError(SparkLlmError):
    """A declaration file is wrong: the message names the file and the field."""


def _where(loc: Sequence[str | int]) -> str:
    path = ""
    for part in loc:
        path += f"[{part}]" if isinstance(part, int) else (f".{part}" if path else part)
    return path


def _validate[T: BaseModel](schema: type[T], data: object, file: str) -> T:
    try:
        return schema.model_validate(data)
    except ValidationError as error:
        problems = [f"{file}: {_where(e['loc']) or '(file)'}: {e['msg']}" for e in error.errors()]
        raise RegistryError("\n".join(problems)) from None


def _read_toml(node: Traversable, file: str) -> dict[str, Any]:
    try:
        text = node.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise RegistryError(f"{file}: cannot read it: {error}") from None
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise RegistryError(f"{file}: not valid TOML: {error}") from None


def _folders(root: Traversable, name: str) -> Iterator[Traversable]:
    folder = root.joinpath(name)
    if folder.is_dir():
        yield from sorted((child for child in folder.iterdir() if child.is_dir()), key=lambda child: child.name)


@dataclass(frozen=True)
class Registry:
    """Everything the package declares. Engines are in their `order`; models and builds in the oracle's order."""

    engines: Mapping[str, EngineSpec]
    models: Mapping[str, Model]
    benchmarks: Mapping[str, BenchmarkSpec] = field(default_factory=dict)
    tools: Mapping[str, str] = field(default_factory=dict)
    # Every environment setting by name (engines in order, benchmarks, then model files), and the file declaring it.
    settings: Mapping[str, EnvSetting] = field(default_factory=dict)
    declared_in: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, root: Traversable | None = None) -> Registry:
        """Load and check the declarations under `root` (the installed package's, by default)."""
        root = files("spark_llm") if root is None else root
        engines = _load_engines(root)
        benchmarks = _load_benchmarks(root)
        model_files = _load_model_files(root)
        settings, declared_in = _check_settings(
            [(f"engines/{_folder(e.name)}/engine.toml", e.env) for e in engines.values()]
            + [(f"benchmarks/{_folder(b.name)}/benchmark.toml", b.env) for b in benchmarks.values()]
            + [(file, model_file.env) for file, model_file in model_files]
        )
        models = _check_models(model_files, engines, settings)
        tools = _validate(ToolPins, _read_toml(root.joinpath("tools.toml"), "tools.toml"), "tools.toml")
        return cls(
            engines=MappingProxyType(engines),
            models=MappingProxyType(models),
            benchmarks=MappingProxyType(benchmarks),
            tools=MappingProxyType(dict(tools.pypi)),
            settings=MappingProxyType(settings),
            declared_in=MappingProxyType(declared_in),
        )

    def builds(self) -> list[Build]:
        """Every build, in the oracle's MODELS order."""
        return [build for model in self.models.values() for build in model.builds]

    def resolve(self, name: str, engine: str | None = None) -> Build:
        """The build `name` (a model or an alias) runs on `engine`, or on its first engine when none is given: the
        oracle's norm and engine_for, with their messages."""
        aliases = {alias: model.id for model in self.models.values() for alias in model.aliases}
        model = self.models.get(aliases.get(name, name))
        if model is None:
            raise SparkLlmError(f"unknown model '{name}' (see --list)")
        if not engine:
            return model.builds[0]
        for build in model.builds:
            if build.engine == engine:
                return build
        runs_on = " ".join(build.engine for build in model.builds)
        raise SparkLlmError(f"{model.id} does not run on '{engine}' (it runs on: {runs_on})")

    def setting(self, name: str) -> EnvSetting:
        """The environment setting `name`, whichever engine, benchmark or model file declares it (KeyError if none)."""
        return self.settings[name]

    def image_pins(self) -> list[ImagePin]:
        """Every image pinned by digest whose tag the declarations name (their `image_tags`), engines first."""
        found = []
        owners: list[tuple[str, EngineSpec | BenchmarkSpec]] = [*self.engines.items(), *self.benchmarks.items()]
        for owner, spec in owners:
            defaults = {setting.name: setting.default for setting in spec.env}
            for name, tag in spec.image_tags.items():
                setting = None if name in spec.images else name
                found.append(ImagePin((owner, name), spec.images.get(name, defaults.get(name, "")), tag, setting))
        return found

    def image_tag(self, image: str, env: Mapping[str, str]) -> str | None:
        """The tag the image pinned by digest `image` was read from, when that pin is in effect as declared: an
        `images` entry, or a setting's default while `env` does not set the setting. Cleanup removes both (Docker
        removes an image only once no tag references it, and the Bash tool pulled these by their tags). None for any
        other image, and for a setting `env` sets, even to the pinned reference: that value is used as given, and
        cleanup removes it by that name alone, as the oracle does (review of Task 24, F5)."""
        for pin in self.image_pins():
            if pin.reference == image and not (pin.setting is not None and self.settings[pin.setting].is_set(env)):
                return pin.tag
        return None

    def list_lines(self) -> list[str]:
        """The oracle's `--list` (list_models): a header, then one line per build."""
        rows = [LIST_HEADER, *((build.model, build.engine, build.title) for build in self.builds())]
        return [f"  {model:<14} {engine:<11} {title}" for model, engine, title in rows]


def _folder(name: str) -> str:
    return name.replace("-", "_")


def _load_engines(root: Traversable) -> dict[str, EngineSpec]:
    found: list[tuple[str, EngineSpec]] = []
    for folder in _folders(root, "engines"):
        if not folder.joinpath("engine.toml").is_file():
            continue
        file = f"engines/{folder.name}/engine.toml"
        engine = _validate(EngineSpec, _read_toml(folder.joinpath("engine.toml"), file), file)
        if _folder(engine.name) != folder.name:
            raise RegistryError(f"{file}: name: engine '{engine.name}' must be in engines/{_folder(engine.name)}/")
        for other_file, other in found:
            if other.order == engine.order:
                raise RegistryError(f"{file}: order: {engine.order} is also the order of {other_file}")
        found.append((file, engine))
    return {engine.name: engine for _, engine in sorted(found, key=lambda pair: pair[1].order)}


def _load_benchmarks(root: Traversable) -> dict[str, BenchmarkSpec]:
    benchmarks: dict[str, BenchmarkSpec] = {}
    for folder in _folders(root, "benchmarks"):
        if not folder.joinpath("benchmark.toml").is_file():
            continue
        file = f"benchmarks/{folder.name}/benchmark.toml"
        benchmark = _validate(BenchmarkSpec, _read_toml(folder.joinpath("benchmark.toml"), file), file)
        if _folder(benchmark.name) != folder.name:
            raise RegistryError(
                f"{file}: name: benchmark '{benchmark.name}' must be in benchmarks/{_folder(benchmark.name)}/"
            )
        benchmarks[benchmark.name] = benchmark
    return benchmarks


def _check_settings(
    declared: list[tuple[str, list[EnvSetting]]],
) -> tuple[dict[str, EnvSetting], dict[str, str]]:
    """Each variable is declared once, and each message shows only variables that exist. Returns the settings by name
    and the file declaring each."""
    owner: dict[str, str] = {}
    by_name: dict[str, EnvSetting] = {}
    for file, settings in declared:
        for index, setting in enumerate(settings):
            if setting.name in owner:
                raise RegistryError(
                    f"{file}: env[{index}].name: {setting.name} is also declared in {owner[setting.name]}"
                )
            owner[setting.name] = file
            by_name[setting.name] = setting
    known = set(owner) | GLOBAL_SETTINGS
    for file, settings in declared:
        for index, setting in enumerate(settings):
            unknown = sorted(setting.message_fields() - known)
            if unknown:
                raise RegistryError(f"{file}: env[{index}].message: {{{unknown[0]}}} names no setting")
            if setting.differs_from is not None and setting.differs_from not in known:
                raise RegistryError(f"{file}: env[{index}].differs_from: {setting.differs_from} names no setting")
    return by_name, owner


def _load_model_files(root: Traversable) -> list[tuple[str, ModelFile]]:
    folder = root.joinpath("models")
    nodes = [node for node in folder.iterdir() if node.name.endswith(".toml")] if folder.is_dir() else []
    loaded = []
    for node in sorted(nodes, key=lambda node: node.name):
        file = f"models/{node.name}"
        data = _read_toml(node, file)
        _give_builds_their_model(data, file)
        loaded.append((file, _validate(ModelFile, data, file)))
    return loaded


def _check_models(
    model_files: list[tuple[str, ModelFile]], engines: Mapping[str, EngineSpec], settings: Mapping[str, EnvSetting]
) -> dict[str, Model]:
    loaded: list[tuple[str, int, Model]] = []  # file, index in it, model
    for file, model_file in model_files:
        for index, model in enumerate(model_file.models):
            where = f"{file}: models[{index}]"
            for other_file, _, other in loaded:
                if other.id == model.id:
                    raise RegistryError(f"{where}.id: {model.id} is also in {other_file}")
            engines_seen: set[str] = set()
            for number, build in enumerate(model.builds):
                place = f"{where}.builds[{number}]"
                if build.engine not in engines:
                    raise RegistryError(f"{place}.engine: no engine '{build.engine}' (engines: {' '.join(engines)})")
                if build.engine in engines_seen:
                    raise RegistryError(f"{place}.engine: {model.id} has two builds on '{build.engine}'")
                engines_seen.add(build.engine)
                _check_options(build, engines[build.engine], place, settings)
            loaded.append((file, index, model))
    ids = {model.id for _, _, model in loaded}
    alias_of: dict[str, str] = {}
    for file, index, model in loaded:
        for alias in model.aliases:
            if alias in ids:
                raise RegistryError(f"{file}: models[{index}].aliases: {alias} already names a model")
            if alias in alias_of:
                raise RegistryError(f"{file}: models[{index}].aliases: {alias} is also an alias of {alias_of[alias]}")
            alias_of[alias] = model.id
    return {model.id: model for _, _, model in loaded}


def _give_builds_their_model(data: dict[str, Any], file: str) -> None:
    """A build is written under its model: it takes the model's id (and may not name one of its own)."""
    models = data.get("models")
    if not isinstance(models, list):
        return
    for index, model in enumerate(models):
        if not isinstance(model, dict) or not isinstance(model.get("builds"), list):
            continue
        for number, build in enumerate(model["builds"]):
            if isinstance(build, dict) and isinstance(model.get("id"), str):
                if "model" in build:
                    raise RegistryError(
                        f"{file}: models[{index}].builds[{number}].model: a build takes its model from the [[models]] "
                        "entry it is under"
                    )
                build["model"] = model.get("id")


def _check_options(build: Build, engine: EngineSpec, place: str, settings: Mapping[str, EnvSetting]) -> None:
    """The build's options are the engine's: no unknown name, each of its declared type (a "setting" naming a declared
    setting), every required one there."""
    specs = {option.name: option for option in engine.options}
    for name, value in build.options.items():
        spec = specs.get(name)
        if spec is None:
            takes = " ".join(specs) or "none"
            raise RegistryError(
                f"{place}.options.{name}: engine '{engine.name}' has no option {name} (its options: {takes})"
            )
        problem = spec.problem(value)
        if problem is not None:
            raise RegistryError(f"{place}.options.{name}: engine '{engine.name}' takes {name} as {problem}")
        if spec.type == "setting" and value not in settings:
            raise RegistryError(f"{place}.options.{name}: {value} names no setting")
    for spec in engine.options:
        if spec.required and spec.name not in build.options:
            raise RegistryError(f"{place}.options.{spec.name}: engine '{engine.name}' needs option {spec.name}")
