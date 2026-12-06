"""The engine contract's shared pieces (core.engine): the settings check every engine runs on every start, the
words of an *_EXTRA variable (core.shellwords), the CTX limit check, native servers, how app finds each engine's
class, each engine's runtime identities against the oracle's, and the rule that engine code names no model."""

import re
import types
from pathlib import Path

import pytest

import spark_llm
from spark_llm import app
from spark_llm.core.engine import (
    Engine,
    ExtraDownload,
    Identity,
    Launch,
    NativeServer,
    SingleNativeServer,
    check_max_ctx,
    dflash2_drafter,
    weights_missing,
)
from spark_llm.core.shellwords import shell_words
from spark_llm.environment import Environment
from spark_llm.errors import EngineExited, SparkLlmError
from spark_llm.schema import Build
from tests.fakes import ConsoleLine
from tests.parity.cases import INVALID
from tests.unit import shell_cases
from tests.unit.machine import HOME, machine, registry
from tests.unit.oracle_shell import BASH, call, oracle_calls, oracle_lines, oracle_variables, run_oracle

ENGINE_FILES = sorted((Path(spark_llm.__file__).parent / "engines").glob("*/engine.py"))

# ---------------------------------------------------------------- check_settings: every engine, every start

TARGETS = [("cybertiel", "llamacpp"), ("flashnext-abl", "velogb10"), ("inkling2mini-heretic", "sglang"),
           ("flashnext", "polystrata"), ("deepseek41", "strata")]  # fmt: skip
VALUES = [(name, value) for name, (value, _) in INVALID.items() if name != "PS_REFUSAL_PROJECTION"] + [
    ("VG_PORT", "8000"),  # a number, but PORT's
    ("SG_PORT", "8000"),
    ("TF_PROMPT_CACHE_GIB", "16"),  # valid
    ("VG_PREFIX_CACHE", "off"),  # valid
    ("TF_VERSION", "9.9"),  # TF_SHA256 is checked at a TensorFold install only: a start goes on
]


@pytest.mark.parametrize(("name", "value"), VALUES)
@pytest.mark.parametrize(("model", "engine"), TARGETS)
def test_every_engine_checks_settings_on_every_start(model: str, engine: str, name: str, value: str) -> None:
    # check_options (spark-llm.sh 1357-1373) checks every engine's variables whatever engine starts; VG_PORT and
    # SG_PORT only when their engine starts. The package asks every engine, in registry order, with the target.
    env = {name: value}
    m = machine(env)
    target = registry().resolve(model, engine)

    try:
        for each in app.engines(m.ctx):
            each.check_settings(target)
        package = (0, "")
    except SparkLlmError as error:
        package = (1, f"error: {error}")
    [oracle] = oracle_calls([call("check_options", model, engine)], env)

    assert package == oracle


def test_check_settings_reads_the_settings_as_the_run_has_them() -> None:
    m = machine({"VG_PORT": "9001", "PORT": "9001"})
    velogb10 = app.engine_class(registry().engines["velogb10"])(m.ctx, registry().engines["velogb10"])

    with pytest.raises(SparkLlmError, match=r"^VG_PORT must be a port number other than PORT \(9001\), not '9001'$"):
        velogb10.check_settings(registry().resolve("flashnext-abl", "velogb10"))
    velogb10.check_settings(registry().resolve("cybertiel", "llamacpp"))  # VG_PORT: only when veloGB10 starts


# ---------------------------------------------------------------- the words of an *_EXTRA variable

# The bash-comparison cases live in tests/unit/shell_cases.py, which the integration tier runs again against the
# Spark's bash 5.2 (tests/integration/test_bash_cases.py: checkpoint 4, F3); here they run against the first bash on
# PATH (the Mac's 3.2 in the gate). DOT_WORDS run there only: bash 3.2's glob names `.` and `..`, 5.2's and the
# package's do not.


@pytest.mark.parametrize("text", shell_cases.WORDS)
def test_shell_words_split_and_glob_as_bash_does(text: str, tmp_path: Path) -> None:
    shell_cases.check_split_and_glob(text, tmp_path, BASH)


@pytest.mark.parametrize("pattern", shell_cases.ABSOLUTE)
def test_shell_words_keep_an_absolute_words_slashes_as_written(pattern: str, tmp_path: Path) -> None:
    shell_cases.check_absolute(pattern, tmp_path, BASH)


def test_shell_words_up_from_a_sub_folder(tmp_path: Path) -> None:
    shell_cases.check_up_from_a_sub_folder(tmp_path, BASH)


@pytest.mark.parametrize("text", shell_cases.UNREADABLE)
def test_shell_words_under_an_unreadable_folder_match_nothing(text: str, tmp_path: Path) -> None:
    shell_cases.check_unreadable(text, tmp_path, BASH)


def test_shell_words_in_a_removed_folder_match_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    shell_cases.check_removed_folder(tmp_path, BASH, monkeypatch)


@pytest.mark.parametrize("word", ["[[:digit:]]*", "x\\*"])
def test_shell_words_refuse_a_pattern_bash_would_read_otherwise(word: str) -> None:
    # bash globs these (a character class: `1a`; a backslash escaping the star); the package refuses them rather
    # than pass them on differently: listed, tests/parity/differences.toml extra-word-class-or-backslash
    m = machine()

    with pytest.raises(SparkLlmError) as raised:
        shell_words(m.ctx, f"--ok {word}")

    assert str(raised.value) == f"cannot expand the word '{word}' as bash would (a *_EXTRA value)"


# ---------------------------------------------------------------- CTX limits


@pytest.mark.parametrize(
    ("context", "ok"),
    [("262144", True), ("0262144", True), ("262145", False), ("abc", False), ("", False), ("-1", False),
     ("\uff11\uff12", False), ("1 ", False)],  # full-width digits are not [0-9]
)  # fmt: skip
def test_check_max_ctx_is_the_oracles_test(context: str, ok: bool) -> None:
    [(status, _)] = oracle_calls(['[[ "$C" =~ ^[0-9]+$ ]] && [ "$C" -le 262144 ]'], {"C": context})

    if ok:
        check_max_ctx(context, 262144, "too big")
    else:
        with pytest.raises(SparkLlmError, match=r"^too big$"):
            check_max_ctx(context, 262144, "too big")
    assert (status == 0) == ok


# ---------------------------------------------------------------- the weights item of missing_for (S16)


@pytest.mark.parametrize("marker", ["config.json", "model.safetensors.index.json"])
@pytest.mark.parametrize("state", ["content", "empty", "absent", "folder", "no-folder"])
def test_weights_missing_is_the_oracles_weights_item(marker: str, state: str, tmp_path: Path) -> None:
    # missing_for's `[ -s "$d/<marker>" ] || echo "weights ($d)"` (spark-llm.sh 1303, 1329, 1333, 1338, 1344, 1350):
    # a file with something in it is there, and so is a folder (`[ -s ]` takes one); an empty or absent one is not
    folder = tmp_path / "models" / "x"
    m = machine()
    if state != "no-folder":
        folder.mkdir(parents=True)
        m.files.add_dir(folder)
    path = folder / marker
    if state in ("content", "empty"):
        data = b"{}" if state == "content" else b""
        path.write_bytes(data)
        m.files.add_file(path, data)
    elif state == "folder":
        path.mkdir()
        m.files.add_dir(path)
    [(status, oracle)] = oracle_calls([f'[ -s "$D/{marker}" ] || echo "weights ($D)"'], {"D": str(folder)})

    assert status == 0
    assert weights_missing(m.ctx, folder, marker) == ([] if oracle == "" else [oracle])
    assert (oracle == "") == (state in ("content", "folder"))
    if marker == "config.json":  # the marker most engines check, by default
        assert weights_missing(m.ctx, folder) == weights_missing(m.ctx, folder, marker)


# ---------------------------------------------------------------- native servers

SINGLE_SERVER = ["polystrata", "strata", "tensorfold"]  # in registry order


def test_the_single_server_engines_are_the_ones_on_the_shared_base() -> None:
    # Checkpoint 4, F4: the engines whose start runs one native server and nothing beside it share check_alive, stop,
    # status_lines and identities (core.engine.SingleNativeServer); velogb10 and sglang run a key proxy too.
    single = [
        name for name, spec in registry().engines.items() if issubclass(app.engine_class(spec), SingleNativeServer)
    ]

    assert single == SINGLE_SERVER


@pytest.mark.parametrize("engine", SINGLE_SERVER)
def test_stop_and_status_go_through_identities(engine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # The hook the oracle-backed identity tests check (test_identities_match_oracle_for_two_homes) is the one stop and
    # status use: an identity planted there is what they stop and show (checkpoint 4, F6).
    m = machine()
    spec = registry().engines[engine]
    instance = app.engine_class(spec)(m.ctx, spec)
    planted = Identity(HOME / ".planted.pid", f"{HOME}/planted-", "Planted")
    monkeypatch.setattr(instance, "identities", lambda: [planted])
    pid = m.processes.running(planted.pid_file, [planted.marker, "--server"])

    assert instance.status_lines() == [f"Planted: running (pid {pid})"]
    instance.stop()
    assert [(call.pid_file, call.label, call.marker) for call in m.processes.stops] == [
        (planted.pid_file, "Planted", planted.marker)
    ]


@pytest.mark.parametrize("engine", SINGLE_SERVER)
def test_check_alive_shows_the_servers_log_and_names_its_label(engine: str) -> None:
    # wait_ready 1429-1431: `native_alive ... || { tail -40 <log>; die "<label> exited"; }`, the same for the three
    m = machine()
    spec = registry().engines[engine]
    instance = app.engine_class(spec)(m.ctx, spec)
    assert isinstance(instance, SingleNativeServer)
    build = next(build for build in registry().builds() if build.engine == engine)
    log = instance.log(build)
    m.commands.answer(["tail", "-40", str(log)], "the end\n")

    with pytest.raises(EngineExited) as raised:
        instance.check_alive(build, Launch())

    assert raised.value.message == f"{instance.identity().label} exited" and raised.value.cleanup is None
    assert raised.value.show_tail is not None
    raised.value.show_tail()
    assert m.commands.calls[-1].argv == ["tail", "-40", str(log)]


@pytest.mark.parametrize(
    ("text", "home"),
    [('"rev-parse"', "core/checkouts.py"), ('"image_id":', "core/containers.py"),
     ("write_auth_module(self.ctx)", "core/vllm.py"),
     ("show_log_tail(self.ctx, log, self.LOG_TAIL)", "core/engine.py")],
    ids=["checkout head", "image keys", "vLLM prepare", "single server liveness"],
)  # fmt: skip
def test_each_shared_piece_is_spelled_in_one_place(text: str, home: str) -> None:
    # Checkpoint 4, F4 (and the review of Task 20, N2): one checkout_head, one image_keys, one VllmEngine.prepare, one
    # SingleNativeServer.check_alive; no engine keeps a copy
    package = Path(spark_llm.__file__).parent
    found = [str(path.relative_to(package)) for path in sorted(package.rglob("*.py")) if text in path.read_text()]

    assert found == [home]


def test_native_server_launch_find_status_and_stop() -> None:
    m = machine()
    identity = Identity(HOME / ".velogb10.pid", f"{HOME}/velogb10/velogb10/gb10_inference", "veloGB10")
    server = NativeServer(m.ctx, identity)
    log = HOME / "logs" / "velogb10-x.log"

    assert (server.alive(), server.status_line()) == (False, "veloGB10: not running")
    server.launch(["env", "-C", f"{HOME}/velogb10/velogb10", identity.marker, "--server"], env=Environment(), log=log)
    pid = server.pid()
    assert pid is not None and server.status_line() == f"veloGB10: running (pid {pid})"
    assert m.processes.launches[0].log == log and m.processes.launches[0].pid_file == identity.pid_file

    server.stop()

    assert m.console.lines == [ConsoleLine("say", "Stopping veloGB10")]
    assert not server.alive()


# ---------------------------------------------------------------- finding each engine's class


def test_every_engine_folder_has_its_engine_py_naming_its_class() -> None:
    # With strata wired (Task 20) no engine is unwired: every engine the registry declares has
    # engines/<folder>/engine.py naming its class ENGINE, and every engine folder is one the registry declares
    folders = {path.parent.name for path in (Path(spark_llm.__file__).parent / "engines").glob("*/engine.toml")}

    assert folders == {spec.name.replace("-", "_") for spec in registry().engines.values()}
    for spec in registry().engines.values():
        folder = Path(spark_llm.__file__).parent / "engines" / spec.name.replace("-", "_")
        assert (folder / "engine.py").is_file() and (folder / "__init__.py").is_file(), spec.name
        found = app.engine_class(spec)
        assert issubclass(found, Engine) and found is not Engine, spec.name
        assert found.__module__ == app.engine_module(spec), spec.name


def test_an_engine_module_without_its_class_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = registry().engines["sglang"]
    monkeypatch.setattr(app.importlib, "import_module", lambda name: types.ModuleType(name))

    with pytest.raises(SparkLlmError, match=r"^internal: spark_llm\.engines\.sglang\.engine names no Engine class"):
        app.engine_class(spec)


def test_a_declared_engine_without_its_engine_py_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    # engine.toml without engine.py: the package is broken, never a quiet stand-in (R20-7)
    spec = registry().engines["strata"]

    def missing(name: str) -> types.ModuleType:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(app.importlib, "import_module", missing)

    with pytest.raises(SparkLlmError) as raised:
        app.engine_class(spec)
    assert str(raised.value) == (
        "internal: engine 'strata' has no spark_llm.engines.strata.engine (engines/strata/engine.py naming ENGINE)"
    )


def test_a_missing_module_inside_an_engine_is_raised_as_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(name: str) -> types.ModuleType:
        raise ModuleNotFoundError("No module named 'yaml'", name="yaml")

    monkeypatch.setattr(app.importlib, "import_module", broken)

    with pytest.raises(ModuleNotFoundError):
        app.engine_class(registry().engines["sglang"])


# ---------------------------------------------------------------- runtime identities against the oracle's

# native_stop and native_status calls of the oracle: (PID file variable, label, marker variable)
_NATIVE_CALL = re.compile(r'native_(?:stop|status) "\$(\w+)" ("[^"]*"|[\w.-]+) "\$(\w+)"')
_OWNER = {"PS": "polystrata", "ST": "strata", "TF": "tensorfold", "VG": "velogb10", "SG": "sglang"}


def oracle_identities(home: str) -> dict[str, list[Identity]]:
    """Each engine's native processes as the oracle's status names them (1635-1637), in its order, with the PID file
    and marker values the oracle gives them for SPARK_LLM_HOME=`home`."""
    status = "\n".join(line for line in oracle_lines() if line.lstrip().startswith('native_status "$'))
    calls = [(pid, label.strip('"'), mark) for pid, label, mark in _NATIVE_CALL.findall(status)]
    values = oracle_variables(
        sorted({name for pid, _, mark in calls for name in (pid, mark)}), {"SPARK_LLM_HOME": home}
    )
    found: dict[str, list[Identity]] = {name: [] for name in registry().engines}
    for pid, label, mark in calls:
        found[_OWNER[pid.split("_")[0]]].append(Identity(Path(values[pid]), values[mark], label))
    return found


WIRED = list(registry().engines)  # every engine (Task 20 wired the last one)


@pytest.mark.parametrize("home", ["/home/ada/spark-llm", "/srv/spark llm/state"])
@pytest.mark.parametrize("engine", WIRED)
def test_identities_match_oracle_for_two_homes(engine: str, home: str) -> None:
    m = machine({"SPARK_LLM_HOME": home})
    spec = registry().engines[engine]

    assert app.engine_class(spec)(m.ctx, spec).identities() == oracle_identities(home)[engine]


# Other spellings of one state folder. The oracle keeps SPARK_LLM_HOME as written (its markers too: VG_MARK is
# "$VG_DIR/velogb10/gb10_inference"), the package normalizes it (differences.toml, home-spelling-markers).
SPELLED_HOMES = ["/srv/spark-llm/", "/srv//spark-llm", "/srv/./spark-llm/."]


@pytest.mark.parametrize("home", SPELLED_HOMES)
@pytest.mark.parametrize("engine", WIRED)
def test_a_native_server_the_oracle_started_under_another_spelling_of_the_home_is_found(engine: str, home: str) -> None:
    # Checkpoint 3, F1: the package's identities name the oracle's PID files, and its markers find a server whose
    # command line holds the oracle's marker for the same home as written (runs of `/` and `/./` parts collapsed in
    # both), so a stop by the package stops it rather than calling its PID file stale.
    m = machine({"SPARK_LLM_HOME": home})
    spec = registry().engines[engine]
    package = app.engine_class(spec)(m.ctx, spec).identities()
    oracle = oracle_identities(home)[engine]

    assert [(i.pid_file, i.label) for i in package] == [(Path(i.pid_file), i.label) for i in oracle]
    for ours, theirs in zip(package, oracle, strict=True):
        pid = m.processes.running(ours.pid_file, [theirs.marker, "--server"])  # as the oracle launched it
        assert NativeServer(m.ctx, ours).pid() == pid, theirs.marker


@pytest.mark.parametrize("engine", WIRED)
def test_a_native_server_the_oracle_started_under_a_relative_home_is_kept_by_a_stop(engine: str) -> None:
    # Checkpoint 3, F1: with a relative home the oracle's path markers stay relative (`sl/velogb10/...`), so no
    # collapsing finds them; the PID file's START says the process is the one it was written for, so a stop keeps
    # it, PID file and all, and fails, rather than calling the file stale and orphaning the server.
    home = "spark-llm-relative"
    m = machine({"SPARK_LLM_HOME": home})
    spec = registry().engines[engine]
    instance = app.engine_class(spec)(m.ctx, spec)
    package = instance.identities()
    oracle = oracle_identities(home)[engine]
    pairs = list(zip(package, oracle, strict=True))
    pids = [m.processes.running(ours.pid_file, [theirs.marker, "--server"]) for ours, theirs in pairs]
    kept = [ours for ours, theirs in pairs if "/" in theirs.marker]

    assert [(i.pid_file, i.label) for i in package] == [(Path.cwd() / i.pid_file, i.label) for i in oracle]
    if not kept:  # nothing of the engine's is named by a path: found, and stopped
        instance.stop()
        assert not any(m.processes.alive(pid) for pid in pids)
        return
    with pytest.raises(SparkLlmError) as raised:
        instance.stop()
    [first] = kept  # each engine has at most one path marker
    pid = pids[package.index(first)]
    assert str(raised.value) == (
        f"{first.label}: PID {pid} is the process its PID file was written for, but its command line does not name "
        f"{first.marker}: left running; stop it by hand"
    )
    assert m.processes.alive(pid) and m.files.exists(first.pid_file)


def test_the_oracle_names_a_native_identity_for_the_five_native_owners() -> None:
    found = oracle_identities("/home/ada/spark-llm")

    assert {name for name, identities in found.items() if identities} == set(_OWNER.values())
    assert [i.label for i in found["velogb10"]] == ["veloGB10", "veloGB10's key proxy"]


# ---------------------------------------------------------------- engine code names no model


def model_names() -> list[str]:
    return sorted({name for model in registry().models.values() for name in (model.id, *model.aliases)}, key=len)


def names_in(text: str) -> list[str]:
    """The model ids and aliases `text` names, as whole names (a letter, digit or `_` on neither side), any case."""
    return [name for name in model_names() if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", text, re.IGNORECASE)]


def test_no_model_names_in_engine_code() -> None:
    assert len(ENGINE_FILES) == len(WIRED)  # every engine has its engine.py
    for path in ENGINE_FILES:
        assert names_in(path.read_text()) == [], path


def test_the_model_name_scan_finds_a_planted_name() -> None:
    assert names_in("if build.model == 'flashnext-abl':") == ["flashnext", "flashnext-abl"]
    assert names_in("# Qwen and CyberTiel builds") == ["qwen", "cybertiel"]  # any case: a comment too
    assert names_in("# Qwen3.8-Flash-Next") == []  # a title whose words are not whole ids
    assert names_in("x = 'TIEL'") == ["tiel"]


def test_oracle_lines_are_read_for_identities() -> None:
    # the scan above reads native_status lines: the oracle still has the six
    result = run_oracle("declare -f status | grep -c native_status")
    assert result.stdout.strip() == "6"


# ---------------------------------------------------------------- the DFlash2 drafter two engines share (S19)

DRAFTED = [build for build in registry().builds() if "drafter" in build.options]


@pytest.mark.parametrize("repo", [None, "example/Qwen3.8-27B-Drafter"], ids=["default", "repo"])
@pytest.mark.parametrize("build", DRAFTED, ids=[f"{b.model}-{b.engine}" for b in DRAFTED])
def test_the_dflash2_drafter_is_drafter_27b_from_its_repo_setting(build: Build, repo: str | None) -> None:
    # drafter_27b (spark-llm.sh 282) and the download of install_model (288-291), which TensorFold and vLLM share: the
    # folder under models/ the build's option drafter names, the repo the setting its option drafter_repo names holds.
    env = {} if repo is None else {"DRAFTER_27B_REPO": repo}
    m = machine(env)
    [(_, folder), (_, named)] = oracle_calls(
        ["drafter_27b", 'printf "%s" "$DRAFTER_27B_REPO"'], {"SPARK_LLM_HOME": str(HOME), **env}
    )

    # the default repo at its pin (Task 24; the oracle downloads its head), another repo as given
    revision = registry().setting("DRAFTER_27B_REPO").revision if repo is None else None
    assert dflash2_drafter(m.ctx, build) == ExtraDownload("DFlash2 drafter", named, revision, Path(folder))
    assert [b.engine for b in DRAFTED] == ["tensorfold", "vllm", "tensorfold", "vllm"]


def test_a_build_without_a_drafter_has_none() -> None:
    assert dflash2_drafter(machine().ctx, registry().resolve("cybertiel", "llamacpp")) is None


@pytest.mark.parametrize("kept", ["drafter", "drafter_repo"])
@pytest.mark.parametrize("build", DRAFTED, ids=[f"{b.model}-{b.engine}" for b in DRAFTED])
def test_a_drafter_without_its_repo_or_a_repo_without_its_drafter_is_refused(build: Build, kept: str) -> None:
    # Nothing in the schema ties the two options together: a build with one and not the other names half a drafter.
    others = {name: value for name, value in build.options.items() if name not in ("drafter", "drafter_repo")}
    lone = build.model_copy(update={"options": {**others, kept: build.options[kept]}})
    lacking = "drafter_repo" if kept == "drafter" else "drafter"

    with pytest.raises(SparkLlmError) as raised:
        dflash2_drafter(machine().ctx, lone)
    assert str(raised.value) == (
        f"the {build.engine} build of {build.model} has the option {kept} but not {lacking}: a DFlash2 drafter needs "
        "its folder (drafter) and the setting that holds its repo (drafter_repo)"
    )
