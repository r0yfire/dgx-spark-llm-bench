"""A *_EXTRA word the package cannot expand as bash does is refused before anything is stopped (review of Task 15, F1;
differences.toml, extra-word-class-or-backslash): the oracle globs `${LLAMA_EXTRA:-${TIEL_EXTRA:-}}` and the others
unquoted in its start functions, after stop_all; a word with a wildcard and a character class or a backslash is one
fnmatch cannot read as bash does, so the package refuses it, in a real run and a dry run alike, before stop_all, and
the serving model keeps serving."""

import secrets
from collections.abc import Callable
from pathlib import Path

import pytest

from spark_llm import app
from spark_llm.core.engine import Engine
from spark_llm.core.shellwords import check_words
from spark_llm.errors import SparkLlmError
from tests.unit import (
    test_engine_llamacpp,
    test_engine_sglang,
    test_engine_tensorfold,
    test_engine_velogb10,
    test_engine_vllm,
)
from tests.unit.machine import Machine

WORDS = ["[[:digit:]]*", "x\\*"]
PS_ALL = ["docker", "ps", "-a", "--format", "{{.Names}}"]
PS_LABELED = ["docker", "ps", "-a", "--filter", "label=spark-llm=1", "--format", "{{.Names}}"]


def with_env(m: Machine, env: dict[str, str]) -> Machine:
    settings = m.ctx.settings
    object.__setattr__(m.ctx, "settings", settings.model_copy(update={"env": {**settings.env, **env}}))
    return m


def llamacpp(tmp_path: Path, env: dict[str, str]) -> Machine:
    m, _, _ = test_engine_llamacpp.real_start_machine(tmp_path)
    return with_env(m, env)


def vllm(tmp_path: Path, env: dict[str, str]) -> Machine:
    m, _, _ = test_engine_vllm.real_start_machine(tmp_path, "qwen27b", env)
    return m


def velogb10(tmp_path: Path, env: dict[str, str]) -> Machine:
    m = test_engine_velogb10.home_machine(tmp_path, env)
    test_engine_velogb10.install(m, tmp_path)
    m.files.add_file(tmp_path / "spark-llm" / ".api_key", f"sk-local-{secrets.token_hex(16)}\n", mode=0o600)
    return m


def sglang(tmp_path: Path, env: dict[str, str]) -> Machine:
    m, _ = test_engine_sglang.real_start_machine(tmp_path, env)
    return m


def tensorfold(tmp_path: Path, env: dict[str, str]) -> Machine:
    m = test_engine_tensorfold.home_machine(tmp_path, env)
    test_engine_tensorfold.install(m, tmp_path, test_engine_tensorfold.BUILDS[2])
    m.files.add_file(tmp_path / "spark-llm" / ".api_key", f"sk-local-{secrets.token_hex(16)}\n", mode=0o600)
    return m


def tensorfold_serving(m: Machine, tmp_path: Path) -> None:
    """A TensorFold server of ours running (its PID file and marker, TF_DIR/), which stop_all would stop."""
    base = tmp_path / "spark-llm"
    m.processes.running(base / ".tensorfold.pid", [f"{base}/tensorfold/tensorfold-1.3.6-linux-aarch64/bin/x", "serve"])


# variable, the build it starts, a real-start machine where that build is installed and a container of ours runs
REAL: dict[str, tuple[str, str, Callable[[Path, dict[str, str]], Machine]]] = {
    "LLAMA_EXTRA": ("cybertiel", "llamacpp", llamacpp),
    "TIEL_EXTRA": ("cybertiel", "llamacpp", llamacpp),
    "VLLM_EXTRA": ("qwen27b", "vllm", vllm),
    "QWEN_EXTRA": ("qwen27b", "vllm", vllm),
    "VG_EXTRA": ("flashnext-abl", "velogb10", velogb10),
    "SG_EXTRA": ("inkling2mini-heretic", "sglang", sglang),
    "TF_EXTRA": ("flashnext-abl", "tensorfold", tensorfold),
}


@pytest.mark.parametrize(
    ("text", "refused"),
    [("--a 'b c'  x*  \"*\"", None), ("a\\b [ab]", None), ("-x [[:digit:]]* -y", "[[:digit:]]*"),
     ("x\\* y", "x\\*"), ("x\\?", "x\\?"), ("", None)],
    ids=["globs", "no-wildcard-backslash", "class", "backslash-star", "backslash-question", "empty"],
)  # fmt: skip
def test_check_words_refuses_what_shell_words_cannot_expand(text: str, refused: str | None) -> None:
    # the same rule as shell_words', on the text alone: nothing is globbed or read
    if refused is None:
        check_words(text)
        return
    with pytest.raises(SparkLlmError) as raised:
        check_words(text)
    assert str(raised.value) == f"cannot expand the word '{refused}' as bash would (a *_EXTRA value)"


def test_each_engine_names_its_extra_variables(tmp_path: Path) -> None:
    # `${LLAMA_EXTRA:-${TIEL_EXTRA:-}}`, `${VLLM_EXTRA:-${QWEN_EXTRA:-}}`, `${VG_EXTRA:-}`, `${SG_EXTRA:-}`,
    # `${TF_EXTRA:-}` (spark-llm.sh 1518, 1504, 963, 1276, 904); an engine with no such variable (PolyStrata's start
    # passes none: ps_start 537-541) has none
    m = test_engine_llamacpp.home_machine(
        tmp_path,
        {"LLAMA_EXTRA": "-l", "TIEL_EXTRA": "-t", "QWEN_EXTRA": "-q", "VG_EXTRA": "-v", "SG_EXTRA": "-s",
         "TF_EXTRA": "-f", "PS_EXTRA": "-p"},
    )  # fmt: skip
    engines: dict[str, Engine] = {engine.name: engine for engine in app.engines(m.ctx)}
    names = ("llamacpp", "vllm", "velogb10", "sglang", "vllm-flash", "tensorfold", "polystrata")

    assert {name: engines[name].extra() for name in names} == {
        "llamacpp": "-l", "vllm": "-q", "velogb10": "-v", "sglang": "-s", "vllm-flash": "", "tensorfold": "-f",
        "polystrata": "",
    }  # fmt: skip


@pytest.mark.parametrize("word", WORDS, ids=["class", "backslash"])
@pytest.mark.parametrize("variable", list(REAL))
def test_a_refused_word_stops_nothing(variable: str, word: str, tmp_path: Path) -> None:
    model, engine, make = REAL[variable]
    m = make(tmp_path, {variable: word})
    active = tmp_path / "spark-llm" / ".active"
    m.files.add_file(active, "cybertiel llamacpp 0.0.0.0\n")
    tensorfold_serving(m, tmp_path)  # a native server too, which stop_all would stop

    with pytest.raises(SparkLlmError) as raised:
        app.lifecycle(m.ctx).start(model, engine)

    assert str(raised.value) == f"cannot expand the word '{word}' as bash would (a *_EXTRA value)"
    assert m.commands.runs == []  # no docker rm of the serving container, nothing started
    assert m.files.read_text(active) == "cybertiel llamacpp 0.0.0.0\n"  # stop_all would have removed it
    assert (m.processes.launches, m.processes.stops, m.console.texts("say")) == ([], [], [])
    assert not m.files.exists(tmp_path / "spark-llm" / "vllm-auth")  # nothing prepared either


# variable, the build, the machine of the engine's own tests under --dry-run, and the queries its checks make
DRY = {
    "LLAMA_EXTRA": ("cybertiel", "llamacpp", test_engine_llamacpp.home_machine, [test_engine_llamacpp.IMAGE]),
    "VLLM_EXTRA": ("qwen27b", "vllm", test_engine_llamacpp.home_machine, [test_engine_vllm.IMAGE]),
    "VG_EXTRA": ("flashnext-abl", "velogb10", test_engine_velogb10.home_machine, None),
    "SG_EXTRA": ("inkling2mini-heretic", "sglang", test_engine_sglang.home_machine, [test_engine_sglang.IMAGE]),
    "TF_EXTRA": ("flashnext-abl", "tensorfold", test_engine_tensorfold.home_machine, None),
}


@pytest.mark.parametrize("variable", list(DRY))
def test_a_refused_word_ends_a_dry_run_before_stop_alls_lines(variable: str, tmp_path: Path) -> None:
    # The same refusal, at the same point: after the missing-files verdict (said, in a dry run), before stop_all
    # prints its `Stopping` and `+ docker rm -f` lines.
    model, engine, make = DRY[variable][:3]
    images = DRY[variable][3]
    m = make(tmp_path, {variable: WORDS[0]}, dry_run=True)
    tensorfold_serving(m, tmp_path)  # stop_all would say `(dry run: would stop TensorFold, pid N, ...)`
    if images is not None:
        m.commands.answer(["docker", "info"])
        for image in images:
            m.commands.answer(["docker", "image", "inspect", image], returncode=1)
        m.commands.answer(PS_ALL, "llm-old\n")
        m.commands.answer(PS_LABELED, "llm-old\n")

    with pytest.raises(SparkLlmError, match=r"^cannot expand the word "):
        app.lifecycle(m.ctx).start(model, engine)

    said = m.console.texts("say")
    assert len(said) == 1 and said[0].startswith(f"(dry run: {model} on {engine} is not installed yet; missing: ")
    assert m.console.texts("info") == []  # no `+ docker rm -f llm-old`
    assert m.processes.stops == []
