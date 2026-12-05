"""What PolyStrata and Strata share (engine map S4, S5, S6): Strata's serve/server.py started with the key in its
environment (spark-llm.sh 537-541, 771-776), the run config the engine's own interpreter writes or prints (436-479 with
490-495 and 531-533; 724-753 with 766-768), and a pack's stamp (374-375, 403, 412; 694-695, 712)."""

import json
import secrets
from pathlib import Path

import pytest

from spark_llm.core.context import Ctx
from spark_llm.core.engine import Identity
from spark_llm.core.strata_server import (
    KEY_VARIABLE,
    RunConfigScript,
    launch_server,
    printed,
    read_json,
    stamp_says,
    write_stamp,
)
from spark_llm.errors import CommandFailed, SparkLlmError
from tests.fakes import ConsoleLine
from tests.unit.machine import HOME, machine
from tests.unit.oracle_shell import oracle_calls

FOLDER = HOME / "polystrata" / "terminal"
PYTHON = FOLDER / ".venv" / "bin" / "python"
SCRIPT = "import sys\nprint(sys.argv[1:])\n"
KEY = f"sk-local-{secrets.token_hex(16)}"  # made at run time: no key-shaped literal in the tests


def script(ctx: Ctx) -> RunConfigScript:
    return RunConfigScript(ctx, python=PYTHON, folder=FOLDER, script=SCRIPT, label="PolyStrata", engine="Strata")


# ---------------------------------------------------------------- S4: serve/server.py


def test_the_server_gets_the_key_in_its_environment_never_in_its_argv() -> None:
    # `STRATA_API_KEY=$key native_launch <pid file> <log> .venv/bin/python serve/server.py --engine strata --config
    # <cfg> --host $BIND --port $PORT`, from a subshell that cd'ed into the folder; native_launch's scrub_env keeps
    # STRATA_* (so the key) and drops the caller's credentials
    m = machine({"BIND": "127.0.0.1", "PORT": "8100", "HF_TOKEN": "canary", "STRATA_DEBUG": "1", "PATH": "/usr/bin"})
    m.files.add_file(HOME / ".api_key", f"{KEY}\n", mode=0o600)
    m.files.add_dir(FOLDER)
    identity = Identity(HOME / ".polystrata.pid", f"{HOME}/polystrata-data/strata-", "PolyStrata")
    config = HOME / "polystrata-data" / "strata-flashnext.json"
    log = HOME / "logs" / "polystrata-server.log"

    launch_server(m.ctx, identity, folder=FOLDER, config=config, log=log, install_hint="flashnext --engine polystrata")

    [started] = m.processes.launches
    assert started.argv == [".venv/bin/python", "serve/server.py", "--engine", "strata", "--config", str(config),
                            "--host", "127.0.0.1", "--port", "8100"]  # fmt: skip
    assert (started.cwd, started.pid_file, started.log) == (FOLDER, identity.pid_file, log)
    assert started.env.names() == ["HOME", "PATH", KEY_VARIABLE, "STRATA_DEBUG"]
    keyed = started.env.as_dict()[KEY_VARIABLE] == KEY  # a bool first: an assertion never shows the key
    assert keyed
    leaked = any(KEY in word for word in started.argv)
    assert not leaked


def test_a_missing_folder_is_refused_with_the_install_hint() -> None:
    # `( cd "$PS_DIR/terminal" || die "missing $PS_DIR/terminal (run --install $m --engine polystrata)"; ...)`
    m = machine()
    m.files.add_file(HOME / ".api_key", f"{KEY}\n", mode=0o600)
    identity = Identity(HOME / ".polystrata.pid", "x", "PolyStrata")

    with pytest.raises(SparkLlmError) as raised:
        launch_server(m.ctx, identity, folder=FOLDER, config=HOME / "c.json", log=HOME / "logs" / "s.log",
                      install_hint="cybertiel --engine polystrata")  # fmt: skip

    assert str(raised.value) == f"missing {FOLDER} (run --install cybertiel --engine polystrata)"
    assert m.processes.launches == []


# ---------------------------------------------------------------- S5: the run config, written or previewed

ARGS = ["a", "b c", ""]


def test_write_runs_the_engines_interpreter_in_its_folder_with_the_script_on_stdin() -> None:
    m = machine()
    m.files.add_dir(FOLDER)
    config = HOME / "polystrata-data" / "strata-flashnext.json"
    argv = [str(PYTHON), "-B", "-", "write", str(config), *ARGS]
    m.commands.answer(argv, cwd=FOLDER, input=SCRIPT)

    script(m.ctx).write("flashnext", config, ARGS)

    [query] = m.commands.queries
    assert (query.show_stderr, query.show_stdout, query.stderr_to_stdout) == (True, False, False)
    assert m.console.lines == []


def test_a_failed_write_shows_the_interpreters_words_then_dies() -> None:
    # `ps_strata_json write ... >&2 || die "could not write the PolyStrata run config of M"`: what the interpreter
    # says goes to stderr (its own sys.exit message), then the error
    m = machine()
    m.files.add_dir(FOLDER)
    config = HOME / "c.json"
    argv = [str(PYTHON), "-B", "-", "write", str(config), *ARGS]
    m.commands.answer(argv, "out\n", cwd=FOLDER, input=SCRIPT, stderr="no usable Strata engine in x\n", returncode=1)

    with pytest.raises(SparkLlmError) as raised:
        script(m.ctx).write("flashnext", config, ARGS)

    assert str(raised.value) == "could not write the PolyStrata run config of flashnext"
    assert m.console.lines == [ConsoleLine("err", "no usable Strata engine in x\n"), ConsoleLine("warn", "out")]


CONFIG = HOME / "polystrata-data" / "strata-flashnext.json"
INSTALLED_UNDER = HOME / "polystrata"


def test_preview_says_where_it_would_write_then_prints_it_and_a_failure_ends_the_run() -> None:
    # `say "(dry run: the run config it would write to <cfg>:)"; ps_strata_json preview M -` inside ps_start's dry
    # branch (and st_start's): its output on the terminal; under set -e a failure ends the script with the
    # interpreter's status and its own message, without an `error:` line (engine map G13)
    m = machine()
    m.files.add_dir(FOLDER)
    argv = [str(PYTHON), "-B", "-", "preview", "-", *ARGS]
    m.commands.answer(argv, '{\n "exe": "x"\n}\n', cwd=FOLDER, input=SCRIPT)
    m.commands.answer(argv, cwd=FOLDER, input=SCRIPT, stderr="Traceback\nValueError\n", returncode=3)

    script(m.ctx).preview(ARGS, config=CONFIG, installed=True, installed_under=INSTALLED_UNDER)
    with pytest.raises(CommandFailed) as raised:
        script(m.ctx).preview(ARGS, config=CONFIG, installed=True, installed_under=INSTALLED_UNDER)

    assert (raised.value.returncode, raised.value.stderr, raised.value.shown) == (3, "", True)
    said = ConsoleLine("say", f"(dry run: the run config it would write to {CONFIG}:)")
    assert m.console.lines == [said, ConsoleLine("out", '{\n "exe": "x"\n}\n'), said,
                               ConsoleLine("err", "Traceback\nValueError\n")]  # fmt: skip


def test_preview_says_why_there_is_no_run_config_to_show() -> None:
    # the other branch (533-535, 769): the engine's interpreter or its engine not installed, nothing run; the line
    # names the engine and its engine program (review of Task 19, F6: one copy of both lines)
    m = machine()

    script(m.ctx).preview(ARGS, config=CONFIG, installed=False, installed_under=INSTALLED_UNDER)

    missing = f"PolyStrata or its Strata engine is not installed under {INSTALLED_UNDER}"
    assert m.console.lines == [ConsoleLine("say", f"(dry run: no run config to show: {missing})")]
    assert m.commands.calls == []


def test_a_folder_that_is_not_there_fails_the_write_as_cd_does() -> None:
    # `( cd "$PS_DIR/terminal" && ... )`: the cd fails, nothing runs, its message goes to stderr, then the error
    m = machine()

    with pytest.raises(SparkLlmError, match=r"^could not write the PolyStrata run config of flashnext$"):
        script(m.ctx).write("flashnext", HOME / "c.json", [])

    assert [line.kind for line in m.console.lines] == ["err"]
    assert m.console.lines[0].text.startswith(f"cd: {FOLDER}: ")


# ---------------------------------------------------------------- S6: a pack's stamp

STAMPS = {
    "same": ("name.gguf \n", "name.gguf ", True),
    "same, newlines after it": ("name.gguf --x\n\n\n", "name.gguf --x", True),
    "same, no newline": ("name.gguf --x", "name.gguf --x", True),
    "trailing space lost": ("name.gguf\n", "name.gguf ", False),
    "other options": ("name.gguf --compat-bf16\n", "name.gguf ", False),
    "several lines": ("strata abc\nsha 1 a\nsha 2 b\n", "strata abc\nsha 1 a\nsha 2 b", True),
    "a line short": ("strata abc\nsha 1 a\n", "strata abc\nsha 1 a\nsha 2 b", False),
    "missing": (None, "name.gguf ", False),
    "a folder": ("<dir>", "name.gguf ", False),
    "empty want, empty file": ("", "", True),
}


@pytest.mark.parametrize("case", list(STAMPS))
def test_a_stamp_says_what_the_oracles_cat_compares(case: str, tmp_path: Path) -> None:
    # `[ "$(cat "<pack>/.spark-llm-pack" 2>/dev/null)" = "$(<want>)" ]` (ps_pack_ok 375, st_pack_ok 695): both sides
    # without their trailing newlines; nothing there, or a folder, is "" (cat fails)
    text, want, says = STAMPS[case]
    m = machine()
    stamp, on_disk = HOME / "pack" / ".spark-llm-pack", tmp_path / "pack" / ".spark-llm-pack"
    on_disk.parent.mkdir()
    if text == "<dir>":
        m.files.add_dir(stamp)
        on_disk.mkdir()
    elif text is not None:
        m.files.add_file(stamp, text)
        on_disk.write_text(text)
    want_file = tmp_path / "want"
    want_file.write_text(want + "\n")
    [(_, oracle)] = oracle_calls(
        [f'[ "$(cat "{on_disk}" 2>/dev/null)" = "$(cat "{want_file}")" ] && echo yes || echo no']
    )

    assert stamp_says(m.ctx.files, stamp, want) == says == (oracle == "yes")


def test_a_stamp_is_written_as_echo_writes_it() -> None:
    # `ps_pack_want M G > "$pack/.spark-llm-pack"`, `st_pack_want M > ...`: the text and a newline
    m = machine()
    m.files.add_dir(HOME / "pack")

    write_stamp(m.ctx.files, HOME / "pack" / ".spark-llm-pack", "name.gguf ")

    assert m.files.read_text(HOME / "pack" / ".spark-llm-pack") == "name.gguf \n"
    assert stamp_says(m.ctx.files, HOME / "pack" / ".spark-llm-pack", "name.gguf ")


# ---------------------------------------------------------------- a JSON file as the oracle's python3 reads it

JSON_FILES = {
    "plain": (b'{"version": "0.3.1"}', {"version": "0.3.1"}),
    "a byte-order mark": (b"\xef\xbb\xbf" + b'{"version": "0.3.1"}', None),
    "UTF-16": ('{"version": "0.3.1"}'.encode("utf-16"), None),
    "not UTF-8": (b'{"version": "\xff"}', None),
    "not JSON": (b"version 0.3.1", None),
    "CR LF": (b'{\r\n "version": "0.3.1"\r\n}\r\n', {"version": "0.3.1"}),
}


@pytest.mark.parametrize("case", list(JSON_FILES))
def test_read_json_reads_as_the_oracles_python3_does(case: str, tmp_path: Path) -> None:
    # `json.load(open(f))` and `json.loads(Path(f).read_text())` (ps_engine_version 481-488, st_cfg_get 754-760):
    # text decoded as UTF-8 (the Spark's locale, and Python's UTF-8 mode under C), then parsed, so a byte-order mark,
    # UTF-16 or bytes that are not UTF-8 fail as there (json.loads of bytes would sniff and take them; review of
    # Task 19, F5)
    data, expected = JSON_FILES[case]
    m = machine()
    m.files.add_file(HOME / "x.json", data)
    (tmp_path / "x.json").write_bytes(data)
    [(status, said)] = oracle_calls([f"python3 -c 'import json; print(json.load(open(\"{tmp_path}/x.json\")))'"])

    if expected is None:
        with pytest.raises(ValueError):
            read_json(m.ctx.files, HOME / "x.json")
        assert status != 0
    else:
        assert read_json(m.ctx.files, HOME / "x.json") == expected
        assert (status, said) == (0, str(expected))


PRINTED = {"plain": "0.3.1", "newlines at the end": "a b\n\n", "a NUL": "a\x00b\x00", "a lone surrogate": "a\ud800",
           "newlines inside": "a\nb", "empty": ""}  # fmt: skip


@pytest.mark.parametrize("case", list(PRINTED))
def test_printed_is_what_the_oracles_print_gives_its_command_substitution(case: str, tmp_path: Path) -> None:
    # `$(python3 - ... <<'PY' ... print(value) ... PY 2>/dev/null || true)` (ps_engine_version 481-488, st_cfg_get
    # 754-760): bash drops NULs and the trailing newlines; a value UTF-8 cannot encode prints nothing (here under the C
    # locale, Python's UTF-8 mode: a lone U+D800 is not one surrogateescape writes)
    text = PRINTED[case]
    (tmp_path / "v.json").write_text(json.dumps(text))
    script = f"import json; print(json.load(open({str(tmp_path / 'v.json')!r})))"
    [(_, said)] = oracle_calls([f'v=$(python3 -c "{script}" 2>/dev/null || true); printf %s "$v"'])

    assert printed(text) == said
