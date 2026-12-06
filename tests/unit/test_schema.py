"""The schemas the declaration files are validated with."""

import re
from typing import get_args

import pytest
from pydantic import ValidationError

from spark_llm.schema import (
    BenchmarkSpec,
    Build,
    EngineSpec,
    EnvSetting,
    Model,
    ModelFile,
    OptionSpec,
    OptionType,
    OptionValue,
    compact_json,
    option_type_of,
    value_has_type,
)

BUILD = {"model": "m", "engine": "e", "title": "T", "repo": "org/repo", "folder": "f", "served": "S"}
MODEL = {"id": "m", "thinking_off": {}, "builds": [BUILD]}
SAMPLES: dict[OptionType, OptionValue] = {
    "str": "x", "int": 8, "bool": True, "list": ["a"], "map": {"K": "v"}, "setting": "SOME_SETTING",
}  # fmt: skip
STRINGS = {"str", "setting"}  # a setting is a str (one that names a declared setting: the registry checks it)


def test_build_defaults() -> None:
    build = Build.model_validate(BUILD)

    assert (build.revision, build.include, build.disk_gb, build.options) == (None, [], 80, {})


def test_build_is_frozen_and_forbids_unknown_fields() -> None:
    build = Build.model_validate(BUILD)

    with pytest.raises(ValidationError, match="frozen"):
        build.title = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Build.model_validate({**BUILD, "revison": "abc"})


def test_build_takes_no_lax_values() -> None:
    with pytest.raises(ValidationError, match="valid integer"):
        Build.model_validate({**BUILD, "disk_gb": "90"})
    with pytest.raises(ValidationError, match="valid string"):
        Build.model_validate({**BUILD, "revision": 5})


@pytest.mark.parametrize("value", [1.5, [1], {"K": 1}, None, [["a"]]])
def test_option_values_are_the_five_kinds(value: object) -> None:
    with pytest.raises(ValidationError) as error:
        Build.model_validate({**BUILD, "options": {"o": value}})

    assert [e["loc"] for e in error.value.errors()] == [("options", "o")]


def test_option_values_keep_their_kind() -> None:
    build = Build.model_validate({**BUILD, "options": dict(SAMPLES)})

    assert build.options == SAMPLES
    assert {name: option_type_of(value) for name, value in build.options.items()} == {
        t: "str" if t in STRINGS else t for t in SAMPLES
    }


def test_every_option_type_is_handled() -> None:
    assert set(get_args(OptionType)) == set(SAMPLES)
    for type_ in get_args(OptionType):
        for kind, sample in SAMPLES.items():
            assert value_has_type(sample, type_) == (kind == type_ or {kind, type_} <= STRINGS)


def test_a_bool_is_not_an_int() -> None:
    assert not value_has_type(True, "int")
    assert option_type_of(False) == "bool"


def test_option_spec_problems() -> None:
    assert OptionSpec(name="o", type="int").problem(8) is None
    assert OptionSpec(name="o", type="int").problem("8") == "int, not str"
    assert OptionSpec(name="o", type="str", choices=["a", "b"]).problem("c") == "one of a b, not 'c'"
    assert OptionSpec(name="o", type="str", choices=["a", "b"]).problem(1) == "one of a b, not int"
    assert OptionSpec(name="o", type="setting").problem("DRAFTER_27B_REPO") is None
    assert OptionSpec(name="o", type="setting").problem(["X"]) == "setting, not list"
    with pytest.raises(ValidationError, match="choices go with type str"):
        OptionSpec(name="o", type="list", choices=["a"])


def test_model_cybench_settings_are_both_or_neither() -> None:
    model = Model.model_validate(MODEL)

    assert (model.cybench_temperature, model.cybench_extra, model.aliases) == (None, None, [])
    assert Model.model_validate({**MODEL, "cybench_temperature": 1, "cybench_extra": {}}).cybench_temperature == 1.0
    with pytest.raises(ValidationError, match="cybench_temperature and cybench_extra go together"):
        Model.model_validate({**MODEL, "cybench_temperature": 0.6})


def test_model_builds_belong_to_it() -> None:
    with pytest.raises(ValidationError, match="build of model 'other' listed under 'm'"):
        Model.model_validate({**MODEL, "builds": [{**BUILD, "model": "other"}]})
    with pytest.raises(ValidationError, match="at least 1 item"):
        Model.model_validate({**MODEL, "builds": []})


def test_a_model_file_may_declare_its_family_settings() -> None:
    family = ModelFile.model_validate({"env": [{"name": "X_REPO", "default": "org/x"}], "models": [MODEL]})

    assert [setting.name for setting in family.env] == ["X_REPO"]
    assert ModelFile.model_validate({"models": [MODEL]}).env == []


def test_compact_json_keeps_key_order() -> None:
    assert compact_json({"top_k": 40, "min_p": 0.05, "top_p": 0.95}) == '{"top_k":40,"min_p":0.05,"top_p":0.95}'
    assert compact_json({"chat_template_kwargs": {"enable_thinking": False}}) == (
        '{"chat_template_kwargs":{"enable_thinking":false}}'
    )
    assert compact_json({}) == "{}"


# ---------------------------------------------------------------- environment settings


def test_setting_value_follows_bash_defaults() -> None:
    plain = EnvSetting(name="X", default="d")  # X="${X:-d}"
    kept = EnvSetting(name="X", default="d", keep_empty=True)  # X="${X-d}"

    assert (plain.value_in({}), plain.value_in({"X": ""}), plain.value_in({"X": "v"})) == ("d", "d", "v")
    assert (kept.value_in({}), kept.value_in({"X": ""}), kept.value_in({"X": "v"})) == ("d", "", "v")


def test_setting_problem_is_the_formatted_message() -> None:
    choice = EnvSetting(name="X", default="on", choices=["on", "off"], message="X must be on or off, not '{X}'")
    port = EnvSetting(
        name="P", default="1", pattern="[0-9]+", differs_from="PORT", message="P other than PORT ({PORT}), not '{P}'"
    )

    assert choice.problem("on", {}) is None
    assert choice.problem("ON", {}) == "X must be on or off, not 'ON'"
    assert port.problem("8001", {"PORT": "8000"}) is None
    assert port.problem("8000", {"PORT": "8000"}) == "P other than PORT (8000), not '8000'"
    assert port.problem("80a", {"PORT": "8000"}) == "P other than PORT (8000), not '80a'"
    assert port.problem("8001\n", {"PORT": "8000"}) is not None  # the whole value, as Bash's ^...$ matches it


def test_setting_rules_need_a_message() -> None:
    with pytest.raises(ValidationError, match="a rule needs its message"):
        EnvSetting(name="X", default="on", choices=["on", "off"])
    with pytest.raises(ValidationError, match="a message goes with a rule"):
        EnvSetting(name="X", default="on", message="X is wrong")
    with pytest.raises(ValidationError, match="the default 'maybe' is not one of the choices"):
        EnvSetting(name="X", default="maybe", choices=["on", "off"], message="m")
    with pytest.raises(ValidationError, match="not a regular expression"):
        EnvSetting(name="X", default="1", pattern="[0-9", message="m")
    assert EnvSetting(name="X", default="1").message_fields() == set()
    assert EnvSetting(name="X", default="1", pattern="[0-9]", message="{X} {PORT}").message_fields() == {"X", "PORT"}


def test_engine_context_limits() -> None:
    base = {"name": "e", "title": "E", "order": 1, "kind": "native", "formats": ["GGUF"], "auth": "native"}

    assert EngineSpec.model_validate(base).max_ctx is None
    assert EngineSpec.model_validate({**base, "max_ctx": 10, "default_ctx": 10}).default_ctx == 10
    with pytest.raises(ValidationError, match="default_ctx 11 is above max_ctx 10"):
        EngineSpec.model_validate({**base, "max_ctx": 10, "default_ctx": 11})
    with pytest.raises(ValidationError, match="Input should be 'docker' or 'native'"):
        EngineSpec.model_validate({**base, "kind": "podman"})
    with pytest.raises(
        ValidationError, match=re.escape("paths.pid_file: '/tmp/x.pid' is not a path inside the state folder")
    ):
        EngineSpec.model_validate({**base, "paths": {"pid_file": "/tmp/x.pid"}})
    with pytest.raises(ValidationError, match=re.escape("paths.folder: '../x' is not a path inside the state folder")):
        EngineSpec.model_validate({**base, "paths": {"folder": "../x"}})
    with pytest.raises(ValidationError, match="option o is declared twice"):
        EngineSpec.model_validate({**base, "options": [{"name": "o", "type": "str"}, {"name": "o", "type": "int"}]})


ENGINE = {"name": "e", "title": "E", "order": 1, "kind": "native", "formats": ["GGUF"], "auth": "native"}


@pytest.mark.parametrize(
    "path",
    ["", " ", "\t", ".", "./", "./x", "a/.", "a/./b", "a//b", "a/", "a/ /b", " /b", "a/\t", "/tmp/x", "..", "a/../b"],
)
def test_an_engine_path_names_something_strictly_inside_the_state_folder(path: str) -> None:
    # Engine.path joins it to the state folder: an empty, blank or `.` part (or `//`, an empty part) would name the
    # state folder itself, or the same folder twice, and `cleanup weights` removes what weight_dirs() names
    # (checkpoint 4, F1).
    with pytest.raises(ValidationError, match=re.escape(f"paths.data: {path!r} is not a path inside the state folder")):
        EngineSpec.model_validate({**ENGINE, "paths": {"data": path}})


@pytest.mark.parametrize("path", ["polystrata-data", ".polystrata.pid", "polystrata/terminal/engine-feed", "a b", "a."])
def test_an_engine_path_inside_the_state_folder_is_accepted(path: str) -> None:
    assert EngineSpec.model_validate({**ENGINE, "paths": {"data": path}}).paths == {"data": path}


# ---------------------------------------------------------------- pins (Task 24)

DIGEST = "sha256:" + "ab" * 32
PINNED = {"name": "IMG", "default": f"org/image@{DIGEST}"}


def test_an_image_pinned_by_digest_names_the_tag_it_was_read_from() -> None:
    by_setting = EngineSpec.model_validate({**ENGINE, "env": [PINNED], "image_tags": {"IMG": "org/image:latest"}})
    by_image = BenchmarkSpec.model_validate(
        {"name": "b", "title": "B", "images": {"agent": f"org/image@{DIGEST}"}, "image_tags": {"agent": "org/image:1"}}
    )

    assert by_setting.image_tags == {"IMG": "org/image:latest"}
    assert by_image.image_tags == {"agent": "org/image:1"}


@pytest.mark.parametrize(
    ("default", "tag", "problem"),
    [
        (f"org/image@{DIGEST}", "other/image:latest", "is not a tag of org/image"),
        (f"org/image@{DIGEST}", f"org/image@{DIGEST}", "is not a tag of org/image"),
        ("org/image:latest", "org/image:latest", "is not pinned by digest"),
        (f"org/image@sha256:{'ab' * 31}", "org/image:latest", "is not pinned by digest"),
    ],
    ids=["other-repo", "digest-as-tag", "tag", "short-digest"],
)
def test_an_image_tag_must_be_a_tag_of_a_digest_pinned_image(default: str, tag: str, problem: str) -> None:
    with pytest.raises(ValidationError, match=problem):
        EngineSpec.model_validate({**ENGINE, "env": [{"name": "IMG", "default": default}], "image_tags": {"IMG": tag}})


def test_an_image_tag_names_an_image_or_a_setting_of_its_file() -> None:
    with pytest.raises(ValidationError, match="names no image or setting"):
        EngineSpec.model_validate({**ENGINE, "env": [PINNED], "image_tags": {"OTHER": "org/image:latest"}})


def test_a_setting_revision_is_a_commit() -> None:
    setting = EnvSetting.model_validate({"name": "R", "default": "org/repo", "revision": "0" * 40})

    assert setting.revision == "0" * 40
    with pytest.raises(ValidationError, match="is not a commit"):
        EnvSetting.model_validate({"name": "R", "default": "org/repo", "revision": "main"})


# ---------------------------------------------------------------- tracks (Task 25: what pins check follows upstream)


def test_a_pinned_image_without_an_image_tag_declares_the_tag_pins_check_follows() -> None:
    # tracks: the tag a digest was read from, for an image cleanup removes by its digest alone (sglang, myllmbox)
    spec = EngineSpec.model_validate({**ENGINE, "images": {"server": f"org/image@{DIGEST}"},
                                      "tracks": {"server": "org/image:v1"}})  # fmt: skip

    assert spec.tracks == {"server": "org/image:v1"}


@pytest.mark.parametrize(
    ("tracks", "problem"),
    [
        ({"server": "other/image:v1"}, "is not a tag of org/image"),
        ({"OTHER": "org/image:v1"}, "names no image or setting"),
        ({"IMG": "org/image:latest"}, "already in image_tags"),
    ],
    ids=["other-repo", "nothing", "both"],
)
def test_a_track_is_a_tag_of_its_pinned_image(tracks: dict[str, str], problem: str) -> None:
    with pytest.raises(ValidationError, match=problem):
        EngineSpec.model_validate({**ENGINE, "env": [PINNED], "images": {"server": f"org/image@{DIGEST}"},
                                   "image_tags": {"IMG": "org/image:latest"}, "tracks": tracks})  # fmt: skip


def test_a_held_pin_names_its_reason_beside_it() -> None:
    # ruling R25-7: a pin the file says must not move (any pin of the file: a [pins] key, an image, a setting)
    spec = EngineSpec.model_validate({**ENGINE, "pins": {"tag": "v1", "releases": "https://github.com/o/r/releases/download"},
                                      "tracks": {"tag": "held: the last release that runs it"}})  # fmt: skip

    assert spec.tracks == {"tag": "held: the last release that runs it"}


@pytest.mark.parametrize(
    ("tracks", "problem"),
    [({"tag": "held: "}, "needs its reason"), ({"other": "held: why"}, "names no pin")],
    ids=["no-reason", "nothing"],
)
def test_a_held_track_needs_a_reason_and_a_pin(tracks: dict[str, str], problem: str) -> None:
    with pytest.raises(ValidationError, match=problem):
        EngineSpec.model_validate({**ENGINE, "pins": {"tag": "v1"}, "tracks": tracks})
