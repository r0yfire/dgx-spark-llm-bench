"""`spark-llm` with no command opens the interactive menu (menu.py), and cli.py runs each action the menu picks as a run
of the command line of its own, as the oracle's `self` runs the script again: with the global options passed on
(--yes, --dry-run, and the package's --no-wait), its error shown and its status handed back to the menu, which goes
on, whatever the action raised; only Ctrl-C ends the menu with it, as it ends the oracle's menu and its child."""

import pytest

from spark_llm import cli
from tests.unit.test_cli_commands import ENV, HOME, Fakes

HEADER = " DGX Spark model manager      [active: none]"


@pytest.fixture
def fakes() -> Fakes:
    return Fakes()


def test_no_command_opens_the_menu(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    fakes.console.script_ask("> ", None)

    assert cli.main([], env=ENV, ports=fakes.ports) == 0
    shown = fakes.console.texts("info")
    assert shown[:2] == ["", HEADER]
    assert shown[-1] == "   x) Clean up                 q) Quit"
    assert capsys.readouterr() == ("", "")
    assert fakes.console.unused() == []


def test_the_menus_actions_get_yes_and_dry_run(fakes: Fakes) -> None:
    # `self`: --yes and --dry-run go to every action; a dry run's stop keeps .active, which a real stop removes
    fakes.files.add_file(HOME / ".active", "cybertiel llamacpp 0.0.0.0\n")
    fakes.console.script_ask("> ", "s")
    fakes.console.script_ask("> ", None)

    assert cli.main(["--yes", "--dry-run"], env=ENV, ports=fakes.ports) == 0
    assert [(settings.yes, settings.dry_run) for settings in fakes.settings] == [(True, True), (True, True)]
    assert fakes.files.exists(HOME / ".active")
    assert fakes.console.texts("info").count(" DGX Spark model manager      [active: cybertiel llamacpp 0.0.0.0]") == 2


def test_the_menus_actions_get_no_wait(fakes: Fakes, capsys: pytest.CaptureFixture[str]) -> None:
    # --no-wait goes on too: the speed test finds the lock held and fails at once (a wait would fail this test: the
    # holder never lets go); its error is shown and the menu goes on
    fakes.files.add_dir(HOME)
    fakes.files.hold_lock(HOME / ".bench.lock", released_on_wait=False)
    fakes.console.script_ask("> ", "p")
    fakes.console.script_ask("> ", "q")

    assert cli.main(["--no-wait"], env=ENV, ports=fakes.ports) == 0
    assert "  (--speed failed with exit status 1; see the messages above)" in fakes.console.texts("info")
    assert fakes.console.texts("info").count(HEADER) == 2
    assert capsys.readouterr().err.startswith("error: the benchmark lock")
    assert fakes.files.lock_waits == []


def test_a_menu_action_that_raises_returns_to_the_menu(
    fakes: Fakes, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A bug in an action ends that run as an uncaught exception ends a Python process (its traceback, status 1),
    # not the menu, as a child of the oracle's menu that fails any way returns to it
    def stop(_args: object) -> int:
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "_stop", stop)
    fakes.console.script_ask("> ", "s")
    fakes.console.script_ask("> ", "q")

    assert cli.main([], env=ENV, ports=fakes.ports) == 0
    shown = fakes.console.texts("info")
    assert "  (--stop failed with exit status 1; see the messages above)" in shown
    assert shown.count(HEADER) == 2
    err = capsys.readouterr().err
    assert err.startswith("Traceback (most recent call last):\n") and err.endswith("RuntimeError: boom\n")


def test_ctrl_c_in_a_menu_action_ends_the_menu(
    fakes: Fakes, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Ctrl-C reaches the oracle's menu and its child alike, and bash ends the menu once its child died of SIGINT: the
    # package ends the whole run by SIGINT (recorded here, not sent: test_cli_commands), the menu not shown again
    def stop(_args: object) -> int:
        raise KeyboardInterrupt

    sent: list[bool] = []
    monkeypatch.setattr(cli, "_stop", stop)
    monkeypatch.setattr(cli, "_raise_sigint", lambda: sent.append(True))
    fakes.console.script_ask("> ", "s")
    fakes.console.script_ask("> ", "q")

    assert cli.main([], env=ENV, ports=fakes.ports) == 130
    assert sent == [True]
    assert fakes.console.texts("info").count(HEADER) == 1
    assert [line.text for line in fakes.console.unused()] == ["> "]
    assert capsys.readouterr() == ("", "")
