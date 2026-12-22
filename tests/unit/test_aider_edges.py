"""Edges of the Aider benchmark that checkpoint 5 and the review of Task 23 found: how the run puts its model settings
in place (a link at the name), the setup's dry run on an empty state folder, a run without a readable key file, and
the order AIDER_SUBSET is looked for in."""

from pathlib import Path

import pytest

from spark_llm import cli
from spark_llm.benchmarks.aider import plugin
from spark_llm.benchmarks.aider.plugin import ERROR, SCRIPT, SUBSET
from spark_llm.errors import Reported
from tests.unit.machine import HOME, machine
from tests.unit.test_aider_benchmark import (
    AIDER_DIR,
    AIDER_REF,
    AIDER_REPO,
    ENV,
    EXERCISES,
    HOSTIP,
    IMAGE,
    POLYGLOT_REF,
    POLYGLOT_REPO,
    SERVED,
    TOOLS,
    aider,
    oracle_subset,
    run_args,
    run_folder,
    script_run,
    serving,
)
from tests.unit.test_speed_benchmark import ports_of

# ---------------------------------------------------------------- model-settings.yml (checkpoint 5, F10)


@pytest.mark.parametrize("target", ["a file", "nothing"], ids=["to a file", "dangling"])
def test_a_link_at_the_model_settings_is_replaced_never_written_through(target: str) -> None:
    # aider-polyglot.sh writes the settings into mktemp's file, then `mv`s it over the name (223, 233): mv renames over
    # the entry, so a link there is replaced by the file and what it led to is left as it was (a dangling one is not
    # made). The package writes them into a file of its own in the run folder, mode 600 from the start, then renames
    # it over the name.
    m = serving()
    out = run_folder()
    elsewhere = Path("/home/ada/elsewhere/mine.yml")
    if target == "a file":
        m.files.add_file(elsewhere, "shared settings\n", mode=0o644)
    else:
        m.files.add_dir(elsewhere.parent)
    m.files.add_dir(out)
    m.files.add_symlink(out / "model-settings.yml", elsewhere)
    script_run(m, out, run_args(SERVED, "--num-tests", "2"))

    assert aider(m).run(["2"]) == out

    settings = out / "model-settings.yml"
    assert not m.files.is_symlink(settings) and m.files.mode(settings) == 0o600
    assert m.files.read_text(settings).startswith(f"- name: openai/{SERVED}\n")
    if target == "a file":
        assert (m.files.read_text(elsewhere), m.files.mode(elsewhere)) == ("shared settings\n", 0o644)
    else:
        assert not m.files.exists(elsewhere)
    assert sorted(path.name for path in m.files.iterdir(out) if "model-settings" in path.name) == [
        "model-settings.yml"
    ]  # no temporary file left


def test_the_model_settings_are_written_before_they_are_renamed_into_place() -> None:
    # The file that takes the name is written whole first (with its mode), in the run folder: one rename, no window in
    # which the name holds part of the settings or a wider mode
    m = serving()
    out = run_folder()
    script_run(m, out, run_args(SERVED, "--num-tests", "2"))
    renames: list[tuple[Path, Path, int, str]] = []
    rename = m.files.rename

    def spy(source: Path, target: Path) -> None:
        renames.append((source, target, m.files.mode(source), m.files.read_text(source)))
        rename(source, target)

    m.files.rename = spy  # type: ignore[method-assign]

    aider(m).run(["2"])

    [(source, target, mode, text)] = [r for r in renames if r[1].name == "model-settings.yml"]
    assert (source.parent, target, mode) == (out, out / "model-settings.yml", 0o600)
    assert text == m.files.read_text(out / "model-settings.yml")


# ---------------------------------------------------------------- the setup's dry run (checkpoint 5, F6)


def test_a_dry_run_setup_on_an_empty_state_folder_asks_git_nothing_and_shows_the_builds_folder(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Nothing is cloned under --dry-run, so there is no checkout to ask its head (`git -C <folder> rev-parse HEAD` would
    # print `fatal: cannot change to '<folder>'`); the build's line keeps its folder (`env -C`), as every dry-run line
    # that needs one does (Commands.run)
    m = machine({"PATH": "/usr/bin"}, which=TOOLS, dry_run=True)
    m.files.delete_tree(HOME)
    m.commands.answer(["docker", "image", "inspect", IMAGE], "", returncode=1)

    assert cli.main(["--dry-run", "aider", "setup"], env=ENV, ports=ports_of(m)) == 0

    assert [q.argv for q in m.commands.queries] == [["docker", "image", "inspect", IMAGE]]  # no git query
    log = HOME / "logs" / "aider-image-build.log"
    pinned = [(AIDER_REPO, AIDER_DIR, AIDER_REF), (POLYGLOT_REPO, EXERCISES, POLYGLOT_REF)]
    expected = [
        line
        for repo, folder, ref in pinned
        for line in (
            f"+ git clone -q {repo} {folder}",
            f"+ git -C {folder} fetch -q origin {ref}",
            f"+ git -C {folder} -c advice.detachedHead=false checkout -q --force {ref}",
        )
    ]
    build = f"+ env -C {AIDER_DIR} docker build --file benchmark/Dockerfile -t {IMAGE} . > {log}"
    assert [line for line in m.console.texts("info") if line.startswith("+ ")] == [*expected, build]
    assert m.commands.runs == [] and not m.files.exists(HOME)
    assert capsys.readouterr().err == ""


def test_a_dry_run_setup_of_a_cloned_checkout_still_reads_its_head() -> None:
    # A checkout that is there is read as in a real run (it is only read): at its pin, nothing is fetched
    m = machine({"PATH": "/usr/bin"}, which=TOOLS, dry_run=True)
    for folder, ref in ((AIDER_DIR, AIDER_REF), (EXERCISES, POLYGLOT_REF)):
        m.files.add_dir(folder / ".git")
        m.commands.answer(["git", "-C", str(folder), "rev-parse", "HEAD"], f"{ref}\n")
    m.commands.answer(["docker", "image", "inspect", IMAGE], "[]\n")

    aider(m).setup()

    assert [line for line in m.console.texts("info") if line.startswith("+ ")] == []
    assert m.commands.unused() == []


# ---------------------------------------------------------------- the key file (review of Task 23, F1)


@pytest.mark.parametrize("problem", ["missing", "a folder"])
def test_a_run_without_a_readable_key_file_says_what_bash_says(
    problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # `key=$(tr -d '[:space:]' < "$KEYFILE")` (aider-polyglot.sh 209): bash's redirection error, then set -e ends the
    # run, status 1. The package prints the same message without bash's `<script>: line 209: ` prefix (differences.toml,
    # aider-edges); for a folder there the oracle's tr says `tr: read error: Is a directory`, the package the reason.
    m = serving()
    key_file = HOME / ".api_key"
    m.files.remove(key_file)
    if problem == "a folder":
        m.files.add_dir(key_file)

    assert cli.main(["aider", "run", "2"], env=ENV, ports=ports_of(m)) == 1

    reason = "No such file or directory" if problem == "missing" else "Is a directory"
    assert m.console.texts("warn") == [f"{key_file}: {reason}"]
    assert capsys.readouterr().err == ""  # nothing more: no `error:` line
    assert not m.files.exists(HOME / "results") and m.commands.runs == []


def test_a_key_file_that_is_not_utf8_is_read_as_bytes_as_bash_reads_it() -> None:
    # `tr -d '[:space:]' < "$KEYFILE"` passes any bytes, and the oracle's curl sends them: the package's run reads the
    # file's bytes the same way (surrogateescape) and asks the server with them, rather than refuse the file as a
    # start, the state check and Cybench do (differences.toml, key-file-not-utf8). This server does not answer it.
    m = serving()
    m.files.remove(HOME / ".api_key")
    m.files.add_file(HOME / ".api_key", b"sk-local-\xff \n", mode=0o600)
    m.http.answer("GET", f"http://{HOSTIP}:8000/v1/models", 0, key="sk-local-\udcff")

    with pytest.raises(Reported, match=r"^the model server does not answer at "):
        aider(m).run(["2"])

    sent = [request.key == "sk-local-\udcff" for request in m.http.requests]  # bools: no key is shown
    assert sent == [True]


def test_the_key_read_ends_the_run_with_its_message_shown() -> None:
    m = serving()
    m.files.remove(HOME / ".api_key")

    with pytest.raises(Reported):
        aider(m).run(["2"])


# ---------------------------------------------------------------- AIDER_SUBSET's order (review of Task 23, F3)


def test_aider_subset_is_looked_for_as_given_then_beside_the_wrapper_then_in_the_package() -> None:
    # load_subset: `[ -f "$f" ] || f="$SCRIPT_DIR/$1"`, the package's copy last for a bare name. Each place holds a
    # different list, and the run's folder is not the checkout's, so each place is told apart from the others: the
    # first that has the file wins, and the run records its path and list.
    lists = {"given": oracle_subset()[:2], "beside": oracle_subset()[2:4], "package": oracle_subset()[4:6]}
    work = Path("/home/ada/work")
    places = {"given": work / SUBSET.name, "beside": SCRIPT.parent / SUBSET.name, "package": SUBSET}
    assert len(set(places.values())) == 3 and work != SCRIPT.parent

    for first in ("given", "beside", "package"):
        m = serving()
        object.__setattr__(m.ctx, "settings", m.ctx.settings.model_copy(update={"cwd": work}))
        m.files.add_file(SCRIPT, "#!/bin/bash\n")
        for where, path in places.items():
            if list(places).index(where) >= list(places).index(first):
                m.files.add_file(path, "".join(f"{line}\n" for line in lists[where]))

        found = aider(m).load_subset(SUBSET.name)

        shown = SUBSET.name if first == "given" else str(places[first])
        assert (found.path, found.exercises) == (shown, lists[first]), first


def test_a_subset_path_is_looked_for_as_given_and_beside_the_wrapper_only() -> None:
    # A name with a slash is never looked for in the package (only a bare file name is)
    m = serving()
    m.files.add_file(SUBSET, "".join(f"{line}\n" for line in oracle_subset()))

    with pytest.raises(Reported):
        aider(m).load_subset(f"sub/{SUBSET.name}")

    assert m.console.texts("warn") == [
        f"{ERROR}AIDER_SUBSET: no file 'sub/{SUBSET.name}' (here or in {plugin.SUBSET.parent})"
    ]
