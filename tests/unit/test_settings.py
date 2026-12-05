"""Settings: the environment variables the README documents, read once from the mapping they are given, and kept as
the text the Bash script keeps (checked where the script checks them, not when they are read)."""

import os
import secrets
import shlex
from collections.abc import Mapping
from pathlib import Path

import pytest
from pydantic import ValidationError

from spark_llm.errors import SparkLlmError
from spark_llm.settings import Settings
from tests.unit.oracle_shell import BASE, oracle_calls, oracle_variables

BIND_MESSAGE = "BIND must be an IPv4 address: 0.0.0.0 (all interfaces) or 127.0.0.1 (this machine only)"
ENV = {"HOME": "/home/ada"}


def load(env: Mapping[str, str] = ENV, *, yes: bool = False, dry_run: bool = False) -> Settings:
    return Settings.from_env(env, yes=yes, dry_run=dry_run)


def test_defaults() -> None:
    settings = load()

    assert settings.home == Path("/home/ada/spark-llm")
    assert settings.port == "8000"
    assert settings.bind == "0.0.0.0"
    assert settings.ctx == "262144"
    assert settings.ctx_asked is False
    assert settings.yes is False
    assert settings.dry_run is False
    assert settings.env == ENV


def test_values_come_from_the_environment() -> None:
    env = {"HOME": "/home/ada", "SPARK_LLM_HOME": "/data/llm", "PORT": "8100", "BIND": "127.0.0.1", "CTX": "32768"}
    settings = load(env)

    assert settings.home == Path("/data/llm")
    assert settings.port == "8100"
    assert settings.bind == "127.0.0.1"
    assert settings.ctx == "32768"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PORT", "08000"),
        ("PORT", "http"),
        ("PORT", " 80"),
        ("PORT", "9" * 5000),  # more digits than int() converts: nothing converts it
        ("CTX", "032768"),  # .active.json gets ctx=032768, as the oracle writes it
        ("CTX", "32k"),  # each engine that checks CTX says why, at its start
        ("CTX", "-1"),
        ("BIND", "localhost"),  # only a start checks BIND (check_bind)
        ("BIND", "::1"),
    ],
)
def test_values_are_kept_as_the_text_given_and_nothing_is_checked_when_read(name: str, value: str) -> None:
    settings = load({"HOME": "/home/ada", name: value})

    assert getattr(settings, name.lower()) == value


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"PORT": "", "BIND": "", "CTX": "", "SPARK_LLM_HOME": ""},
        {"PORT": "08000", "BIND": "localhost", "CTX": "32k", "SPARK_LLM_HOME": "/data/llm"},
        {"PORT": "8100", "BIND": "127.0.0.1", "CTX": "262144"},
        {"CTX": "032768"},
    ],
)
def test_settings_are_what_the_oracle_settings_block_gives(env: dict[str, str]) -> None:
    oracle = oracle_variables(["BASE", "PORT", "BIND", "CTX", "CTX_ASKED"], env)
    settings = load({"HOME": BASE.removesuffix("/spark-llm"), **env})

    assert str(settings.home) == oracle["BASE"]
    assert (settings.port, settings.bind, settings.ctx) == (oracle["PORT"], oracle["BIND"], oracle["CTX"])
    assert settings.ctx_asked is bool(oracle["CTX_ASKED"])


def test_ctx_asked_when_set() -> None:
    settings = load({"HOME": "/home/ada", "CTX": "32768"})

    assert settings.ctx_asked is True
    assert settings.ctx == "32768"


def test_empty_values_mean_the_default() -> None:
    settings = load({"HOME": "/home/ada", "SPARK_LLM_HOME": "", "PORT": "", "BIND": "", "CTX": ""})

    assert settings.home == Path("/home/ada/spark-llm")
    assert settings.port == "8000"
    assert settings.bind == "0.0.0.0"
    assert settings.ctx == "262144"
    assert settings.ctx_asked is False


def test_ctx_asked_even_when_it_is_the_default_value() -> None:
    settings = load({"HOME": "/home/ada", "CTX": "262144"})

    assert settings.ctx_asked is True


def test_flags_are_carried() -> None:
    settings = load(yes=True, dry_run=True)

    assert settings.yes is True
    assert settings.dry_run is True


def test_home_needs_spark_llm_home_or_home() -> None:
    with pytest.raises(SparkLlmError, match="SPARK_LLM_HOME"):
        load({})
    assert load({"SPARK_LLM_HOME": "/data/llm"}).home == Path("/data/llm")


def test_an_absolute_home_is_used_as_given() -> None:
    assert load({"SPARK_LLM_HOME": "/data/../llm/"}).home == Path("/data/../llm")  # not normalized, not resolved
    assert load({"HOME": "/home/ada/"}).home == Path("/home/ada/spark-llm")


def test_a_relative_home_is_taken_from_the_current_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # What a relative BASE names in the oracle before any cd: the same path, under the folder it was started in. No
    # link is followed and no `..` removed, so the kernel reads it exactly as it reads the relative one.
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    monkeypatch.chdir(tmp_path)
    here = Path(os.getcwd())

    assert load({"SPARK_LLM_HOME": "state"}).home == here / "state"
    assert load({"SPARK_LLM_HOME": "link/state"}).home == here / "link" / "state"
    assert load({"SPARK_LLM_HOME": "../state"}).home == here / ".." / "state"
    assert load({"SPARK_LLM_HOME": "~/state"}).home == here / "~" / "state"  # no tilde expansion in ${VAR:-...}
    assert load({"HOME": "ada"}).home == here / "ada" / "spark-llm"


def test_a_homes_dot_parts_are_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The state folder is a Path: `.` parts go, relative or not, where the oracle keeps BASE as written (listed:
    # differences.toml, relative-home). The oracle's `rm -rf .` and `rm -rf /x/proj/.` refuse, so cleanup all guards
    # the current folder (test_lifecycle.py, cleanup all's resolved guard).
    monkeypatch.chdir(tmp_path)
    here = Path(os.getcwd())

    assert load({"SPARK_LLM_HOME": "."}).home == here
    assert load({"SPARK_LLM_HOME": "./state/."}).home == here / "state"
    assert load({"SPARK_LLM_HOME": "/x/proj/."}).home == Path("/x/proj")
    assert load({"SPARK_LLM_HOME": "/x/./proj//state"}).home == Path("/x/proj/state")


def test_a_relative_home_given_directly_is_refused() -> None:
    with pytest.raises(ValidationError, match="absolute"):
        Settings(home=Path("state"), ctx_asked=False, yes=False, dry_run=False, env={})


def test_from_env_does_not_read_the_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARK_LLM_HOME", "/from/process")
    monkeypatch.setenv("PORT", "9999")
    monkeypatch.setenv("BIND", "127.0.0.1")
    monkeypatch.setenv("CTX", "1024")

    settings = load()

    assert settings.home == Path("/home/ada/spark-llm")
    assert settings.port == "8000"
    assert settings.bind == "0.0.0.0"
    assert settings.ctx_asked is False


BAD_BINDS = [
    "localhost",
    "::1",
    "1.2.3",
    "1.2.3.4.5",
    "1.2.3.4 ",
    " 1.2.3.4",
    "1.2.3.4\n",
    "1234.1.1.1",
    "a.b.c.d",
    "1.2.3.٤",  # an Arabic-Indic digit: \d would match it, [0-9] does not
    "٣.1.1.1",
]
GOOD_BINDS = ["0.0.0.0", "127.0.0.1", "192.168.1.20", "999.1.1.1"]


@pytest.mark.parametrize("bind", BAD_BINDS)
def test_check_bind_refuses_what_is_not_ipv4(bind: str) -> None:
    settings = load({"HOME": "/home/ada", "BIND": bind})  # read without a word

    with pytest.raises(SparkLlmError) as raised:
        settings.check_bind()

    assert str(raised.value) == BIND_MESSAGE
    assert raised.value.exit_code == 1


@pytest.mark.parametrize("bind", GOOD_BINDS)
def test_check_bind_accepts_what_the_bash_pattern_accepts(bind: str) -> None:
    settings = load({"HOME": "/home/ada", "BIND": bind})

    settings.check_bind()

    assert settings.bind == bind


def test_check_bind_is_the_oracle_check_bind() -> None:
    binds = BAD_BINDS + GOOD_BINDS
    answers = oracle_calls([f"BIND={shlex.quote(bind)}; check_bind" for bind in binds])

    for bind, (status, output) in zip(binds, answers, strict=True):
        settings = load({"HOME": "/home/ada", "BIND": bind})
        if status == 0:
            settings.check_bind()
        else:
            with pytest.raises(SparkLlmError) as raised:
                settings.check_bind()
            assert (status, output) == (raised.value.exit_code, f"error: {raised.value}"), repr(bind)


def test_settings_are_frozen() -> None:
    settings = load()

    with pytest.raises(ValidationError, match="frozen"):
        settings.port = "9000"


def test_env_is_a_copy_of_the_mapping_given() -> None:
    given = {"HOME": "/home/ada", "HF_ENDPOINT": "https://hub.example"}
    settings = load(given)

    given["HF_ENDPOINT"] = "changed"

    assert settings.env == {"HOME": "/home/ada", "HF_ENDPOINT": "https://hub.example"}


def test_env_never_appears_in_repr_or_str() -> None:
    secret = secrets.token_hex(16)  # built at runtime: no token-shaped literal in the file
    settings = load({"HOME": "/home/ada", "HF_TOKEN": secret, "PORT": "8100"})

    assert settings.env["HF_TOKEN"] == secret
    assert secret not in repr(settings)
    assert secret not in str(settings)
    assert "HF_TOKEN" not in repr(settings)
    assert "port='8100'" in repr(settings)


def test_env_never_appears_in_an_error_message() -> None:
    secret = secrets.token_hex(16)

    with pytest.raises(ValidationError) as raised:
        Settings(
            home=Path("/home/ada/spark-llm"),
            ctx_asked=False,
            yes=False,
            dry_run=False,
            env=[("HF_TOKEN", secret)],  # type: ignore[arg-type]  # not a mapping, so validation fails
        )

    assert secret not in str(raised.value)
    assert secret not in repr(raised.value)

    with pytest.raises(SparkLlmError) as invalid:
        load({"HF_TOKEN": secret})  # no HOME and no SPARK_LLM_HOME

    assert secret not in str(invalid.value)


def test_env_is_read_only() -> None:
    settings = load({"HOME": "/home/ada", "PATH": "/usr/bin"})

    with pytest.raises(TypeError):
        settings.env["PATH"] = "/tmp/evil"  # type: ignore[index]  # a Mapping has no item assignment
    with pytest.raises(TypeError):
        del settings.env["PATH"]  # type: ignore[attr-defined]
    assert not hasattr(settings.env, "clear")
    assert settings.env == {"HOME": "/home/ada", "PATH": "/usr/bin"}


def test_settings_are_hashable() -> None:
    first = load({"HOME": "/home/ada", "PORT": "8100"})
    second = load({"HOME": "/home/ada", "PORT": "8100"})

    assert first == second
    assert hash(first) == hash(second)
    assert len({first, second}) == 1


def test_env_never_appears_in_a_dump() -> None:
    secret = secrets.token_hex(16)  # built at runtime: no token-shaped literal in the file
    settings = load({"HOME": "/home/ada", "HF_TOKEN": secret, "PORT": "8100"})

    assert secret not in settings.model_dump_json()
    assert secret not in settings.model_dump_json(include={"env"})
    assert "env" not in settings.model_dump()
    assert "env" not in settings.model_dump(include={"env"})
    assert settings.model_dump()["port"] == "8100"


def test_the_runs_folder_is_looked_up_only_when_needed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # The oracle globs an unquoted ${LLAMA_EXTRA:-...} word (`x*`) in its current folder, and reads a relative
    # SPARK_LLM_HOME against it; with an absolute one, nothing looks at the folder until a word has to be globbed.
    monkeypatch.chdir(tmp_path)
    looked: list[int] = []
    real = os.getcwd
    monkeypatch.setattr(os, "getcwd", lambda: looked.append(1) or real())

    absolute = load()
    assert (absolute.cwd, looked) == (None, [])
    assert absolute.folder() == Path(real())
    assert load({"SPARK_LLM_HOME": "state"}).cwd == Path(real())


def test_from_env_and_the_folder_in_a_removed_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # `cd d && rmdir ../d && spark-llm --dry-run stop`: the oracle never looks at the folder; a glob there matches
    # nothing (its word stays as written), so the folder is None rather than an error
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()

    settings = load()

    assert settings.home == Path("/home/ada/spark-llm")
    assert settings.folder() is None


def test_a_relative_cwd_given_directly_is_refused() -> None:
    with pytest.raises(ValidationError, match="absolute"):
        Settings(home=Path("/s"), cwd=Path("work"), ctx_asked=False, yes=False, dry_run=False, env={})
