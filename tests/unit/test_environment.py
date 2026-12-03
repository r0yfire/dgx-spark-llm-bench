"""Environment: the exact environment a process gets, always an explicit value and never an overlay of the caller's."""

import secrets

import pytest

from spark_llm.environment import Environment

# The allow-lists of spark-llm.sh, used here as data: scrub_env (native engines) and vf_env_keep (serve.sh, run.sh).
SCRUB_NAMES = frozenset(
    {"PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TERM", "TZ", "TMPDIR", "LD_LIBRARY_PATH"}
    | {"OMP_NUM_THREADS"}
)
SCRUB_PREFIXES = ("LC_", "XDG_", "CUDA_", "NVIDIA_", "NCCL_", "CUBLAS_", "PYTORCH_", "TORCH_", "TRITON_", "PYTHON")
SCRUB_PREFIXES += ("STRATA_", "TENSORFOLD_")
VF_NAMES = frozenset({"PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TERM", "TZ", "TMPDIR"})
VF_PREFIXES = ("LC_", "DOCKER_")


def test_environment_scrub_keeps_only_allowed() -> None:
    source = {
        "PATH": "/usr/bin",
        "HOME": "/home/ada",
        "LC_ALL": "C.UTF-8",
        "LC_": "kept: LC_* matches it too",
        "PYTHON": "kept: PYTHON* matches it",
        "PYTHONPATH": "/opt/lib",
        "CUDA_VISIBLE_DEVICES": "0",
        "STRATA_API_KEY": "kept: STRATA_*",
        "HF_TOKEN": secrets.token_hex(8),
        "OPENAI_API_KEY": secrets.token_hex(8),
        "PATHX": "dropped: a name is matched whole",
        "LCALL": "dropped: the prefix is LC_",
        "path": "dropped: names are case-sensitive",
        "CC": "dropped",
    }

    native = Environment.scrubbed(source, names=SCRUB_NAMES, prefixes=SCRUB_PREFIXES)

    assert native.names() == [
        "CUDA_VISIBLE_DEVICES",
        "HOME",
        "LC_",
        "LC_ALL",
        "PATH",
        "PYTHON",
        "PYTHONPATH",
        "STRATA_API_KEY",
    ]
    assert native.as_dict() == {name: source[name] for name in native.names()}

    vf = Environment.scrubbed(source | {"DOCKER_HOST": "unix:///run/docker.sock"}, names=VF_NAMES, prefixes=VF_PREFIXES)

    assert vf.names() == ["DOCKER_HOST", "HOME", "LC_", "LC_ALL", "PATH"]


def test_scrub_with_nothing_allowed_is_empty() -> None:
    assert Environment.scrubbed({"PATH": "/usr/bin"}, names=frozenset(), prefixes=()).as_dict() == {}


def test_environment_never_inherits_implicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARK_LLM_TEST_SENTINEL", "from the process")
    monkeypatch.setenv("PATH", "/from/the/process")

    everything = frozenset({"PATH", "SPARK_LLM_TEST_SENTINEL"})

    assert Environment().as_dict() == {}
    assert Environment().with_(A="1").as_dict() == {"A": "1"}
    assert Environment.scrubbed({}, names=everything, prefixes=("",)).as_dict() == {}  # "" would keep every name
    assert Environment.scrubbed({"PATH": "/usr/bin"}, names=everything, prefixes=()).as_dict() == {"PATH": "/usr/bin"}
    assert Environment.inherit({"HOME": "/home/ada"}).as_dict() == {"HOME": "/home/ada"}


def test_inherit_copies_what_it_is_given() -> None:
    source = {"HOME": "/home/ada", "PATH": "/usr/bin"}
    env = Environment.inherit(source)

    source["PATH"] = "changed"
    source["NEW"] = "added"

    assert env.as_dict() == {"HOME": "/home/ada", "PATH": "/usr/bin"}


def test_with_adds_and_replaces_in_a_new_environment() -> None:
    base = Environment.inherit({"PATH": "/usr/bin", "HOME": "/home/ada"})

    changed = base.with_(PATH="/opt/bin", VLLM_API_KEY="k")

    assert changed.as_dict() == {"PATH": "/opt/bin", "HOME": "/home/ada", "VLLM_API_KEY": "k"}
    assert base.as_dict() == {"PATH": "/usr/bin", "HOME": "/home/ada"}


def test_names_are_sorted_and_as_dict_is_a_copy() -> None:
    env = Environment.inherit({"TERM": "xterm", "HOME": "/home/ada", "LANG": "C"})

    assert env.names() == ["HOME", "LANG", "TERM"]
    copy = env.as_dict()
    copy["HOME"] = "changed"
    assert env.as_dict()["HOME"] == "/home/ada"


def test_repr_and_str_show_names_never_values() -> None:
    secret = secrets.token_hex(16)  # built at runtime: no token-shaped literal in the file
    env = Environment.inherit({"HF_TOKEN": secret, "PATH": "/usr/bin"})

    assert repr(env) == "Environment(names=['HF_TOKEN', 'PATH'])"
    assert str(env) == repr(env)
    assert secret not in repr(env)
    assert "/usr/bin" not in str(env)


def test_environment_is_frozen() -> None:
    env = Environment.inherit({"PATH": "/usr/bin"})

    with pytest.raises(AttributeError):
        env.extra = "x"  # type: ignore[attr-defined]


def test_equal_environments_hash_equal_whatever_the_order() -> None:
    first = Environment.inherit({"A": "1", "B": "2"})
    second = Environment.inherit({"B": "2"}).with_(A="1")

    assert first == second
    assert hash(first) == hash(second)
    assert first != first.with_(A="other")


@pytest.mark.parametrize("name", ["", "A=B", "A\0B"])
def test_a_name_execve_cannot_carry_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="environment variable name"):
        Environment.inherit({name: "value"})


def test_a_value_with_a_nul_is_refused_without_printing_it() -> None:
    secret = secrets.token_hex(16)

    with pytest.raises(ValueError, match="HF_TOKEN") as raised:
        Environment().with_(HF_TOKEN=secret + "\0")

    assert secret not in str(raised.value)


def test_a_value_that_is_not_text_is_refused() -> None:
    with pytest.raises(TypeError, match="PORT"):
        Environment.inherit({"PORT": 8000})  # type: ignore[dict-item]
