"""Settings: the environment variables the README documents, read once from the mapping they are given."""

import re
import secrets
from collections.abc import Mapping
from pathlib import Path

import pytest
from pydantic import ValidationError

from spark_llm.errors import SparkLlmError
from spark_llm.settings import Settings

BIND_MESSAGE = "BIND must be an IPv4 address: 0.0.0.0 (all interfaces) or 127.0.0.1 (this machine only)"
ENV = {"HOME": "/home/ada"}


def load(env: Mapping[str, str] = ENV, *, yes: bool = False, dry_run: bool = False) -> Settings:
    return Settings.from_env(env, yes=yes, dry_run=dry_run)


def test_defaults() -> None:
    settings = load()

    assert settings.home == Path("/home/ada/spark-llm")
    assert settings.port == 8000
    assert settings.bind == "0.0.0.0"
    assert settings.ctx == 262144
    assert settings.ctx_asked is False
    assert settings.yes is False
    assert settings.dry_run is False
    assert settings.env == ENV


def test_values_come_from_the_environment() -> None:
    env = {"HOME": "/home/ada", "SPARK_LLM_HOME": "/data/llm", "PORT": "8100", "BIND": "127.0.0.1", "CTX": "32768"}
    settings = load(env)

    assert settings.home == Path("/data/llm")
    assert settings.port == 8100
    assert settings.bind == "127.0.0.1"
    assert settings.ctx == 32768


def test_home_is_used_as_given_and_not_resolved() -> None:
    assert load({"SPARK_LLM_HOME": "~/state"}).home == Path("~/state")
    assert load({"SPARK_LLM_HOME": "state"}).home == Path("state")
    assert load({"HOME": "/home/ada/"}).home == Path("/home/ada/spark-llm")


def test_flags_are_carried() -> None:
    settings = load(yes=True, dry_run=True)

    assert settings.yes is True
    assert settings.dry_run is True


def test_ctx_asked_when_set() -> None:
    settings = load({"HOME": "/home/ada", "CTX": "32768"})

    assert settings.ctx_asked is True
    assert settings.ctx == 32768


def test_empty_values_mean_the_default() -> None:
    settings = load({"HOME": "/home/ada", "SPARK_LLM_HOME": "", "PORT": "", "BIND": "", "CTX": ""})

    assert settings.home == Path("/home/ada/spark-llm")
    assert settings.port == 8000
    assert settings.bind == "0.0.0.0"
    assert settings.ctx == 262144
    assert settings.ctx_asked is False


def test_ctx_asked_even_when_it_is_the_default_value() -> None:
    settings = load({"HOME": "/home/ada", "CTX": "262144"})

    assert settings.ctx_asked is True


def test_home_needs_spark_llm_home_or_home() -> None:
    with pytest.raises(SparkLlmError, match="SPARK_LLM_HOME"):
        load({})
    assert load({"SPARK_LLM_HOME": "/data/llm"}).home == Path("/data/llm")


def test_from_env_does_not_read_the_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARK_LLM_HOME", "/from/process")
    monkeypatch.setenv("PORT", "9999")
    monkeypatch.setenv("BIND", "127.0.0.1")
    monkeypatch.setenv("CTX", "1024")

    settings = load()

    assert settings.home == Path("/home/ada/spark-llm")
    assert settings.port == 8000
    assert settings.bind == "0.0.0.0"
    assert settings.ctx_asked is False


@pytest.mark.parametrize(
    "bind",
    [
        "localhost",
        "::1",
        "1.2.3",
        "1.2.3.4.5",
        "1.2.3.4 ",
        " 1.2.3.4",
        "1.2.3.4\n",
        "1234.1.1.1",
        "a.b.c.d",
        "1.2.3.\u0664",  # an Arabic-Indic digit: \d would match it, [0-9] does not
        "\u0663.1.1.1",
    ],
)
def test_bind_must_be_ipv4(bind: str) -> None:
    with pytest.raises(SparkLlmError) as raised:
        load({"HOME": "/home/ada", "BIND": bind})

    assert str(raised.value) == BIND_MESSAGE
    assert raised.value.exit_code == 1


@pytest.mark.parametrize("bind", ["0.0.0.0", "127.0.0.1", "192.168.1.20", "999.1.1.1"])
def test_bind_accepts_what_the_bash_pattern_accepts(bind: str) -> None:
    assert load({"HOME": "/home/ada", "BIND": bind}).bind == bind


@pytest.mark.parametrize("port", ["http", "80a", "-1", "+80", "1.5", " 80", "80\n", "8 0", "\u0663", "0x50"])
def test_port_must_be_number(port: str) -> None:
    with pytest.raises(SparkLlmError) as raised:
        load({"HOME": "/home/ada", "PORT": port})

    assert str(raised.value) == f"PORT must be a port number, not '{port}'"
    assert raised.value.exit_code == 1


@pytest.mark.parametrize("ctx", ["big", "32k", "-1", "1.5", " 1", "1\n", "\u0663"])
def test_ctx_must_be_a_whole_number(ctx: str) -> None:
    with pytest.raises(SparkLlmError) as raised:
        load({"HOME": "/home/ada", "CTX": ctx})

    assert str(raised.value) == f"CTX must be a whole number of tokens, not '{ctx}'"
    assert raised.value.exit_code == 1


def test_digits_beyond_what_int_accepts_are_still_a_message_not_a_traceback() -> None:
    digits = "9" * 5000

    with pytest.raises(SparkLlmError, match=re.escape("PORT must be a port number, not '")):
        load({"HOME": "/home/ada", "PORT": digits})
    with pytest.raises(SparkLlmError, match=re.escape("CTX must be a whole number of tokens, not '")):
        load({"HOME": "/home/ada", "CTX": digits})


def test_settings_are_frozen() -> None:
    settings = load()

    with pytest.raises(ValidationError, match="frozen"):
        settings.port = 9000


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
    assert "port=8100" in repr(settings)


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
        load({"HOME": "/home/ada", "HF_TOKEN": secret, "PORT": "http"})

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
    assert settings.model_dump()["port"] == 8100
