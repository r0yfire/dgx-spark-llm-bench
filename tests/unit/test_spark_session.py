"""The Spark tier's session (tests/spark/session.py): its settings, the builds it serves, the environment the package
runs in, what it keeps of a server it observed, and the order of the tier's tests. Made-up inputs only: nothing here
runs the package, a server or Docker."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.spark import observe, session
from tests.spark.observe import Listener, Secret
from tests.spark.session import SparkSettings

ROOT = Path(__file__).resolve().parents[2]
SECRET = Secret(b"sk-local-" + b"9a" * 16 + b"\n")


# ---------------------------------------------------------------- settings


def test_settings_default_to_a_scratch_state_and_free_ports(tmp_path: Path) -> None:
    """The real state folder and the tool's ports only by explicit choice (review of Task 29, F6, held for the
    owner): by default the tier works on a scratch copy of the state and three free high ports."""
    settings = SparkSettings.from_env({"HOME": str(tmp_path)})

    assert settings.real_home == tmp_path / "spark-llm"
    assert (settings.home_choice, settings.ports_choice) == ("scratch", "free")
    assert settings.bind == "0.0.0.0"
    assert settings.cli == (sys.executable, "-m", "spark_llm")
    assert settings.rx_limit == 256 << 20 and settings.scan_limit == 256 << 20
    assert settings.mem_tolerance == 4 * observe.GIB
    assert settings.builds is None


def test_settings_from_the_environment(tmp_path: Path) -> None:
    env = {
        "HOME": "/home/x",
        "SPARK_LLM_HOME": str(tmp_path),
        "PORT": "18000",
        "BIND": "127.0.0.1",
        "SPARK_LLM_SPARK_TESTS_HOME": "real",
        "SPARK_LLM_SPARK_TESTS_PORTS": "default",
        "SPARK_LLM_SPARK_CLI": "/opt/bin/spark-llm --no-wait",
        "SPARK_LLM_SPARK_LAN": "192.0.2.7",
        "SPARK_LLM_SPARK_RX_LIMIT_MB": "64",
        "SPARK_LLM_SPARK_SCAN_LIMIT_MB": "8",
        "SPARK_LLM_SPARK_MEM_TOLERANCE_GIB": "2",
        "SPARK_LLM_SPARK_BUILDS": "cybertiel:llamacpp, flashnext-abl:velogb10",
    }

    settings = SparkSettings.from_env(env)

    assert settings.real_home == tmp_path
    assert (settings.home_choice, settings.ports_choice, settings.bind) == ("real", "default", "127.0.0.1")
    assert settings.cli == ("/opt/bin/spark-llm", "--no-wait")
    assert settings.lan == "192.0.2.7"
    assert (settings.rx_limit, settings.scan_limit, settings.mem_tolerance) == (64 << 20, 8 << 20, 2 * observe.GIB)
    assert settings.builds == ("cybertiel:llamacpp", "flashnext-abl:velogb10")


def test_a_home_and_ports_given_outright(tmp_path: Path) -> None:
    settings = SparkSettings.from_env(
        {
            "HOME": "/home/x",
            "SPARK_LLM_SPARK_TESTS_HOME": str(tmp_path),
            "SPARK_LLM_SPARK_TESTS_PORTS": "18000,18001,18002",
        }
    )

    assert settings.home_choice == str(tmp_path)
    assert settings.ports_choice == (18000, 18001, 18002)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("SPARK_LLM_SPARK_TESTS_PORTS", "18000,18001"),
        ("SPARK_LLM_SPARK_TESTS_PORTS", "a,b,c"),
        ("SPARK_LLM_SPARK_TESTS_HOME", "relative/x"),
    ],
)
def test_a_home_or_ports_that_cannot_be_used_are_refused(name: str, value: str) -> None:
    with pytest.raises(session.SettingError, match=name):
        SparkSettings.from_env({"HOME": "/home/x", name: value})


def test_ports_resolve_as_chosen() -> None:
    env = {"PORT": "9000"}

    assert session.resolve_ports("default", env) == (9000, 8001, 8002)
    assert session.resolve_ports((18000, 18001, 18002), env) == (18000, 18001, 18002)
    free = session.resolve_ports("free", env)
    assert len(set(free)) == 3 and all(port > 1023 and port not in (8000, 8001, 8002) for port in free)


@pytest.mark.parametrize("name", ["PORT", "SPARK_LLM_SPARK_RX_LIMIT_MB", "SPARK_LLM_SPARK_MEM_TOLERANCE_GIB"])
def test_a_setting_that_is_not_a_number_is_refused(name: str) -> None:
    with pytest.raises(session.SettingError, match=name):
        SparkSettings.from_env({"HOME": "/home/x", name: "eight"})


def test_an_unknown_build_is_refused() -> None:
    with pytest.raises(session.SettingError, match="no-such:build"):
        session.targets(("no-such:build",))


# ---------------------------------------------------------------- the builds


def test_targets_are_every_build_in_registry_order() -> None:
    targets = session.targets()

    assert len(targets) == 19
    assert targets[0].id == "qwen27b-abl:tensorfold"
    assert {target.auth for target in targets} == {"native", "proxy", "middleware"}
    by_id = {target.id: target for target in targets}
    assert by_id["flashnext-abl:vllm-myllmbox"].container == "qwen38-flash-next"
    assert by_id["cybertiel:llamacpp"].container == "llm-cybertiel"
    assert by_id["flashnext-abl:velogb10"].container is None  # native
    assert by_id["inkling2mini-heretic:sglang"].kind == "docker"
    assert by_id["inkling2mini-heretic:sglang"].served != ""


def test_targets_can_be_narrowed_in_registry_order() -> None:
    chosen = session.targets(("flashnext-abl:velogb10", "cybertiel:llamacpp"))

    assert [target.id for target in chosen] == ["cybertiel:llamacpp", "flashnext-abl:velogb10"]


def test_a_target_knows_its_model_tree_and_drafter(tmp_path: Path) -> None:
    by_id = {target.id: target for target in session.targets()}

    trees = by_id["qwen27b:tensorfold"].trees(tmp_path)

    assert trees[0].parent == tmp_path / "models"
    assert len(trees) == 2  # the weights and the DFlash2 drafter
    assert len(by_id["cybertiel:llamacpp"].trees(tmp_path)) == 1


def test_loopback_targets_one_per_key_mechanism_that_takes_a_loopback_bind(tmp_path: Path) -> None:
    chosen = session.loopback_targets({"HOME": str(tmp_path), "SPARK_LLM_HOME": str(tmp_path)})

    assert sorted(chosen) == ["middleware", "native", "proxy"]
    assert chosen["middleware"].engine != "vllm-myllmbox"  # its kit publishes on every interface
    assert all(target.auth == mechanism for mechanism, target in chosen.items())


# ---------------------------------------------------------------- the package as a program


def test_cli_env_exports_the_canaries_the_home_the_ports_and_the_bind() -> None:
    canaries = {"HF_TOKEN": "c-hf", "OPENAI_API_KEY": "c-openai", "CC": "c-cc"}
    base = {"PATH": "/usr/bin", "HF_TOKEN": "the user's", "SPARK_LLM_SPARK_TESTS": "1", "PORT": "8000"}
    place = {"home": Path("/scratch/state"), "ports": (18000, 18001, 18002)}

    started = session.cli_env(base, canaries, **place, bind="127.0.0.1")
    installing = session.cli_env(base, canaries, **place, hf_canary=False)

    assert started == {
        "PATH": "/usr/bin",
        "HF_TOKEN": "c-hf",
        "OPENAI_API_KEY": "c-openai",
        "CC": "c-cc",
        "SPARK_LLM_HOME": "/scratch/state",
        "PORT": "18000",
        "VG_PORT": "18001",
        "SG_PORT": "18002",
        "BIND": "127.0.0.1",
    }
    assert installing["HF_TOKEN"] == "the user's" and installing["CC"] == "c-cc" and "BIND" not in installing


def test_redact_hides_the_key_in_output() -> None:
    text = f"error: refused {SECRET.text} twice {SECRET.text}\n"

    assert session.redact(text, SECRET) == "error: refused {KEY} twice {KEY}\n"
    assert session.redact(text, None) == text


def test_run_cli_captures_output_and_status(tmp_path: Path) -> None:
    script = (
        "import sys; print('out', sys.argv[1:]); print(open(sys.argv[1]).read().strip(), file=sys.stderr); sys.exit(3)"
    )
    key_file = tmp_path / ".api_key"
    key_file.write_bytes(SECRET.value + b"\n")

    run = session.run_cli((sys.executable, "-c", script), [str(key_file)], env={}, secret=SECRET, timeout=30)

    assert run.returncode == 3
    assert "out [" in run.output and "{KEY}" in run.output
    assert SECRET.text not in run.output and SECRET.text not in str(run)
    assert run.leaked == ("the API key",)


def test_run_cli_names_a_canary_in_the_output() -> None:
    """The key or a canary in a tool's output is a finding, not only redacted (review of Task 29, F8)."""
    script = "import os; print('env', os.environ['CC'])"
    canaries = {"HF_TOKEN": "c-hf-1", "OPENAI_API_KEY": "c-openai-1", "CC": "c-cc-1"}

    run = session.run_cli(
        (sys.executable, "-c", script), [], env={"CC": "c-cc-1"}, secret=SECRET, canaries=canaries, timeout=30
    )
    clean = session.run_cli(
        (sys.executable, "-c", "print('ok')"), [], env={}, secret=SECRET, canaries=canaries, timeout=30
    )

    assert run.leaked == ("the CC canary",)
    assert clean.leaked == ()


# ---------------------------------------------------------------- what is kept of a server


def test_container_seen_keeps_names_and_verdicts_never_values() -> None:
    canaries = {"HF_TOKEN": "c-hf", "OPENAI_API_KEY": "c-openai", "CC": "c-cc"}
    inspect = {
        "Path": "vllm",
        "Args": ["serve", "/model", "--port", "8000"],
        "Config": {
            "Env": [f"VLLM_API_KEY={SECRET.text}", "PATH=/usr/bin", "CC=c-cc"],
            "Cmd": ["serve", "/model"],
            "Entrypoint": ["vllm"],
        },
    }

    seen = session.container_seen("llm-qwen27b", inspect, SECRET, canaries)

    assert seen.env.names == ["CC", "PATH", "VLLM_API_KEY"]
    assert seen.env.canaries == ["CC"]
    assert seen.key_in_command is False
    assert SECRET.text not in repr(seen)
    inspect["Args"] = ["serve", "--api-key", SECRET.text]
    assert session.container_seen("llm-qwen27b", inspect, SECRET, canaries).key_in_command is True


def test_process_seen_reads_its_environment_names_and_canaries(tmp_path: Path) -> None:
    canaries = {"HF_TOKEN": "c-hf", "OPENAI_API_KEY": "c-openai", "CC": "c-cc"}
    process = observe.Process(42, 42, "server", ("/srv/server", "--port", "8000"))
    (tmp_path / "42").mkdir()
    (tmp_path / "42" / "environ").write_bytes(b"PATH=/usr/bin\0STRATA_API_KEY=" + SECRET.value + b"\0HF_TOKEN=c-hf\0")

    seen = session.process_seen(process, SECRET, canaries, proc=tmp_path)
    gone = session.process_seen(observe.Process(43, 43, "x", ("x",)), SECRET, canaries, proc=tmp_path)

    assert (seen.env.names, seen.env.canaries, seen.env.readable) == (
        ["HF_TOKEN", "PATH", "STRATA_API_KEY"],
        ["HF_TOKEN"],
        True,
    )
    assert seen.key_in_command is False and seen.where == "process 42 (server)"
    assert gone.env.readable is False
    assert SECRET.text not in repr(seen)


def test_sessions_count_each_pid_files_members() -> None:
    """Every PID file present must lead to a session with a member, so the engine's own environment and command line
    are read, not only its proxy's (review of Task 29, F19)."""
    processes = [
        observe.Process(4200, 4200, "gb10_inference", ("x",)),
        observe.Process(4201, 4200, "worker", ("y",)),
        observe.Process(4300, 4300, "python3", ("auth-proxy.py",)),
    ]

    found = session.sessions_of(
        {".velogb10.pid": 4200, ".velogb10-proxy.pid": 4300, ".sglang-proxy.pid": 9999}, processes
    )

    assert found == {".velogb10.pid": 2, ".velogb10-proxy.pid": 1, ".sglang-proxy.pid": 0}
    assert session.empty_sessions(found) == [".sglang-proxy.pid"]


def test_not_installed_reads_the_dry_run_start() -> None:
    """An install on the state must download nothing: a build the dry-run start finds missing is a failure the
    tier reports without installing (review of Task 29, F5)."""
    output = (
        "\x1b[1m(dry run: cybertiel on llamacpp is not installed yet; missing: weights (/s/models/x), image y)\x1b[0m\n"
    )

    assert session.not_installed(output) == ["weights (/s/models/x), image y"]
    assert session.not_installed("+ docker run -d --name llm-cybertiel\n") == []


def test_a_target_knows_its_engine_folders(tmp_path: Path) -> None:
    by_id = {target.id: target for target in session.targets()}

    assert by_id["flashnext-abl:velogb10"].engine_trees(tmp_path) == [tmp_path / "velogb10"]
    assert by_id["flashnext:polystrata"].engine_trees(tmp_path) == [
        tmp_path / "polystrata",
        tmp_path / "polystrata-data",
    ]
    assert by_id["cybertiel:llamacpp"].engine_trees(tmp_path) == []


def test_lan_problems_hold_bind_port_to_an_answer() -> None:
    outcomes = {
        (8000, "/v1/chat/completions", "without a key"): "refused",
        (8000, "/v1/chat/completions", "with a wrong key"): "HTTP 401",
        (8001, "/v1/chat/completions", "without a key"): "refused",
        (8001, "/v1/chat/completions", "with a wrong key"): "HTTP 200",
    }

    found = session.lan_problems("192.0.2.7", outcomes, bind="0.0.0.0", port=8000)

    assert found == [
        "192.0.2.7:8000/v1/chat/completions without a key: refused",
        "192.0.2.7:8001/v1/chat/completions with a wrong key: HTTP 200",
    ]


def test_probe_host_follows_the_bind() -> None:
    assert session.probe_host("0.0.0.0") == "127.0.0.1"
    assert session.probe_host("127.0.0.1") == "127.0.0.1"
    assert session.probe_host("192.0.2.7") == "192.0.2.7"


def test_lan_ports_are_bind_port_and_every_new_listener() -> None:
    listeners = [Listener("0.0.0.0", 8000), Listener("127.0.0.1", 8001), Listener("::1", 8001)]

    assert session.lan_ports(listeners, 8000) == [8000, 8001]
    assert session.lan_ports([], 8000) == [8000]


def test_key_routes_add_invocations_for_the_vllm_middleware() -> None:
    assert session.key_routes("middleware") == ["/v1/chat/completions", "/invocations"]
    assert session.key_routes("native") == ["/v1/chat/completions"]
    assert session.key_routes("proxy") == ["/v1/chat/completions"]


# ---------------------------------------------------------------- the order of the tier's tests


def test_order_runs_each_builds_steps_together_then_the_rest() -> None:
    names = [
        ("test_no_key_in_any_file_log_or_result", None),
        ("test_stop_leaves_nothing_running", 0),
        ("test_install_downloads_nothing", 1),
        ("test_loopback_bind_listens_on_the_loopback_only", 2),
        ("test_lan_probes_without_a_key_are_refused", 0),
        ("test_install_downloads_nothing", 0),
        ("test_start_serves_with_the_key_only", 0),
    ]

    ordered = sorted(names, key=lambda item: session.order_key(*item))

    assert ordered == [
        ("test_install_downloads_nothing", 0),
        ("test_start_serves_with_the_key_only", 0),
        ("test_lan_probes_without_a_key_are_refused", 0),
        ("test_stop_leaves_nothing_running", 0),
        ("test_install_downloads_nothing", 1),
        ("test_loopback_bind_listens_on_the_loopback_only", 2),
        ("test_no_key_in_any_file_log_or_result", None),
    ]


def test_order_refuses_a_test_it_does_not_know() -> None:
    with pytest.raises(session.SettingError, match="test_new_thing"):
        session.order_key("test_new_thing", 0)


# ---------------------------------------------------------------- the tier as the gate sees it


def collect(*args: str, spark_tests: bool) -> subprocess.CompletedProcess[str]:
    env = {name: value for name, value in os.environ.items() if not name.startswith(("PYTEST_", "SPARK_LLM_"))}
    env["SPARK_LLM_SPARK_TESTS"] = "1" if spark_tests else "0"
    command = [sys.executable, "-m", "pytest", "-c", "pyproject.toml", "-p", "no:cacheprovider", *args]
    return subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)


def test_the_gates_mac_run_never_selects_the_spark_tier() -> None:
    """tools/gate.sh's Mac half runs `pytest -c pyproject.toml tests --ignore=tests/integration --ignore=tests/parity`:
    pyproject's addopts (-m 'not spark') deselects every test of tests/spark, even with SPARK_LLM_SPARK_TESTS=1, and
    its Spark half names only tests/integration and tests/parity."""
    result = collect("tests/spark", "--collect-only", "-q", spark_tests=True)

    assert result.returncode == 5, result.stdout + result.stderr  # no test selected
    assert "no tests collected" in result.stdout and "deselected" in result.stdout
    gate = (ROOT / "tools" / "gate.sh").read_text().splitlines()
    assert [line for line in gate if "tests/spark" in line and not line.lstrip().startswith("#")] == []
    assert "  for tier in tests/integration tests/parity; do" in gate


def test_the_spark_tier_collects_every_step_for_every_build() -> None:
    """Every per-build test has a case for each of the 19 builds, and the loopback test one per key mechanism: no
    test of the tier is empty, so none passes by doing nothing."""
    result = collect("tests/spark", "-m", "spark", "--collect-only", "-q", spark_tests=False)
    lines = [line for line in result.stdout.splitlines() if "::" in line]

    for step in session.STEPS:
        assert sum(f"::{step}[" in line for line in lines) == 19, step
    assert sum("::test_loopback_bind_listens_on_the_loopback_only[" in line for line in lines) == 3
    for name in session.FINAL:
        assert sum(f"::{name}" in line for line in lines) == 1, name
    assert len(lines) == 19 * len(session.STEPS) + 3 + len(session.FINAL)


def test_the_spark_tier_skips_without_its_variable() -> None:
    result = collect("tests/spark", "-m", "spark", "-q", spark_tests=False)

    assert result.returncode == 0, result.stdout + result.stderr
    assert " passed" not in result.stdout and " skipped" in result.stdout
