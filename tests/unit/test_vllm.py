"""The pieces the three vLLM engines share (spark-llm.sh vllm_auth_module 984-1035, image_pythonpath 1036-1038,
vllm_config_fix 1045-1067, the middleware's mount and PYTHONPATH in vllm_start 1499-1503, vf_start 1143 and vm_recipe
1197, and write_active's vllm_version 1576/1595/1599).

What the oracle writes is compared with what it writes for real: its own functions run in bash on a state folder
under tmp_path (oracle_shell), against the package on the same input in MemoryFiles."""

import json
import secrets
from pathlib import Path

import pytest

from spark_llm.core import vllm
from spark_llm.errors import SparkLlmError
from tests.fakes.http import HiddenKey
from tests.unit.machine import HOME, Machine, machine, registry
from tests.unit.oracle_shell import ORACLE, oracle_calls
from tests.unit.test_allowlists import oracle_function

KEY_FILE = HOME / ".api_key"
STOCK = registry().resolve("qwen27b", "vllm")  # RedHatAI's NVFP4: the build that needs the correction
CONFIG = HOME / "models" / STOCK.folder / "config.json"
FIXED = HOME / "vllm-config" / "qwen27b-config.json"
ANSWERS = Path(__file__).resolve().parents[1] / "parity" / "scenarios" / "spark" / "answers.jsonl"


def oracle_state(tmp_path: Path) -> Path:
    base = tmp_path / "oracle" / "spark-llm"
    base.mkdir(parents=True)
    return base


# ---------------------------------------------------------------- the middleware


def test_auth_module_bytes_match_oracle_heredoc(tmp_path: Path) -> None:
    base = oracle_state(tmp_path)
    [(status, output)] = oracle_calls(["vllm_auth_module"], env={"SPARK_LLM_HOME": str(base)})
    m = machine()
    m.files.add_file(HOME / "vllm-auth" / "spark_llm_auth.py", "an older module, longer than the new one\n" * 100)

    vllm.write_auth_module(m.ctx)

    assert (status, output) == (0, "")
    written = m.files.read_bytes(HOME / "vllm-auth" / "spark_llm_auth.py")  # replaced whole, as cat > does
    assert written == (base / "vllm-auth" / "spark_llm_auth.py").read_bytes()
    assert written.startswith(b'"""Bearer-key gate in front of every vLLM route') and written.endswith(
        b'"body": body})\n'
    )


def test_auth_module_makes_its_folder() -> None:
    m = machine()

    vllm.write_auth_module(m.ctx)

    assert m.files.is_dir(HOME / "vllm-auth")
    assert vllm.auth_dir(m.ctx) == HOME / "vllm-auth"


def test_mount_pythonpath_and_middleware_are_the_oracles() -> None:
    m = machine()
    source = (ORACLE / "spark-llm.sh").read_text()

    # vllm_start: -e VLLM_API_KEY -e "PYTHONPATH=/opt/spark-llm-auth${pp:+:$pp}"
    #   -v "$BASE/vllm-auth:/opt/spark-llm-auth:ro"
    assert vllm.auth_volume(m.ctx) == f"{HOME}/vllm-auth:/opt/spark-llm-auth:ro"
    assert '-v "$BASE/vllm-auth:/opt/spark-llm-auth:ro"' in source
    assert vllm.pythonpath_env("") == "PYTHONPATH=/opt/spark-llm-auth"
    assert vllm.pythonpath_env("/usr/lib/py") == "PYTHONPATH=/opt/spark-llm-auth:/usr/lib/py"
    assert '"PYTHONPATH=/opt/spark-llm-auth${pp:+:$pp}"' in source
    assert vllm.KEY_VARIABLE == "VLLM_API_KEY"
    assert f"--middleware {vllm.MIDDLEWARE} " in source  # vllm_start, and vf_start's EXTRA
    assert f"middleware: {vllm.MIDDLEWARE}" in source  # vm_recipe


# ---------------------------------------------------------------- the image's PYTHONPATH

# `docker`, replaced for image_pythonpath: it prints ENVLINES and exits RC.
DOCKER_PRELUDE = 'docker(){ printf "%s" "$ENVLINES"; return "${RC:-0}"; }'
ENV_FORMAT = "{{range .Config.Env}}{{println .}}{{end}}"


@pytest.mark.parametrize(
    ("envlines", "rc"),
    [
        ("PATH=/usr/bin\nLD_LIBRARY_PATH=/usr/local/cuda/lib64\n\n", 0),  # the recorded images: none
        ("PATH=/usr/bin\nPYTHONPATH=/workspace/lib:/opt/x\nLANG=C.UTF-8\n\n", 0),
        ("PYTHONPATH=/first\nPYTHONPATH=/second\n\n", 0),  # the first one
        ("PYTHONPATH=\nPYTHONPATH=/second\n\n", 0),  # an empty one is still the first
        ("XPYTHONPATH=/no\n PYTHONPATH=/no\nPYTHONPATHX=/no\n\n", 0),  # only a line that starts with it
        ("PYTHONPATH=/no-newline", 0),
        ("[]\n", 1),  # no such image
    ],
)
def test_image_pythonpath_reads_as_the_oracle_does(envlines: str, rc: int) -> None:
    m = machine()
    m.commands.answer(["docker", "image", "inspect", "-f", ENV_FORMAT, "img:1"], envlines, returncode=rc)
    [(status, oracle)] = oracle_calls(
        [f'{DOCKER_PRELUDE}; image_pythonpath "img:1"'], env={"ENVLINES": envlines, "RC": str(rc)}
    )

    assert status == 0
    assert vllm.image_pythonpath(m.ctx, "img:1") == oracle


def test_image_pythonpath_queries_are_the_oracles_as_recorded_on_the_spark() -> None:
    # The three vLLM images on the Spark, as the oracle asked about them: none sets a PYTHONPATH of its own.
    m = machine()
    records = [json.loads(line) for line in ANSWERS.read_text().splitlines() if line.strip()]
    asked = [r for r in records if r["argv"][:5] == ["docker", "image", "inspect", "-f", ENV_FORMAT]]
    for record in asked:
        m.commands.answer(record["argv"], record["stdout"], stderr=record["stderr"], returncode=record["status"])

    assert [vllm.image_pythonpath(m.ctx, record["argv"][-1]) for record in asked] == ["", "", ""]
    assert m.commands.unused() == []


# ---------------------------------------------------------------- the server's version


def keyed(env: dict[str, str] | None = None) -> tuple[Machine, str]:
    """A machine whose key file holds a fresh key, and that key (held as given only to script the fake's answers;
    assertions compare it as a HiddenKey)."""
    m = machine(env)
    key = f"sk-local-{secrets.token_hex(16)}"
    m.files.add_file(KEY_FILE, f"{key}\n", mode=0o600)
    return m, key


@pytest.mark.parametrize(
    ("status", "body", "incomplete", "expected"),
    [
        (200, '{"version":"0.15.1"}\n', False, '{"version":"0.15.1"}'),  # $(...) drops the trailing newline
        (200, '{"version":"0.1', True, '{"version":"0.1'),  # curl -f prints what came before it fails
        (302, "moved\n", False, "moved"),  # not followed: its body, as curl without -L
        (401, '{"error":"Unauthorized"}', False, ""),  # curl -f prints nothing at 400 and above
        (404, "Not Found", False, ""),
        (0, "", False, ""),  # no answer at all
    ],
)
def test_server_version_is_what_kcurl_fs_prints(status: int, body: str, incomplete: bool, expected: str) -> None:
    # "vllm_version=$(kcurl -fs --max-time 5 "http://$(probe_host "$BIND"):$PORT/version" 2>/dev/null || true)"
    m, key = keyed()
    m.http.answer("GET", "http://127.0.0.1:8000/version", status, body, key=key, incomplete=incomplete)

    version = vllm.server_version(m.ctx)

    assert version == expected
    [request] = m.http.requests
    sent, want = request.key, HiddenKey(key)
    assert (request.timeout, sent) == (5, want)


def test_server_version_asks_where_the_server_listens() -> None:
    m, key = keyed({"BIND": "192.0.2.7", "PORT": "8100"})
    m.http.answer("GET", "http://192.0.2.7:8100/version", 200, '{"version":"0.33.0"}', key=key)

    assert vllm.server_version(m.ctx) == '{"version":"0.33.0"}'


# ---------------------------------------------------------------- the config.json correction


def quantized(weights: dict[str, object], activations: dict[str, object] | None = None, *, nested: bool = False) -> str:
    quant = {
        "quant_method": "compressed-tensors",
        "config_groups": {
            "group_0": {"targets": ["Linear"], "weights": weights, "input_activations": activations},
            "group_1": {"targets": ["re:.*mlp.*"], "weights": {"num_bits": 4, "strategy": "tensor_group"}},
        },
        "ignore": ["lm_head"],
    }
    outer: dict[str, object] = {"architectures": ["Qwen3ForCausalLM"], "torch_dtype": "bfloat16", "rope_theta": 1e-06}
    if nested:
        outer["text_config"] = {"hidden_size": 5120, "quantization_config": quant}
    else:
        outer["quantization_config"] = quant
        outer["name"] = "Qwen3.8 é"
    return json.dumps(outer, indent=4) + "\n"


CASES = {
    "static on channel": quantized({"num_bits": 8, "strategy": "channel", "actorder": "static"}),
    "weight on tensor activations": quantized(
        {"num_bits": 8, "strategy": "channel"}, {"num_bits": 8, "strategy": "tensor", "actorder": "weight"}
    ),
    "nested in text_config": quantized({"strategy": "channel", "actorder": "static"}, nested=True),
    "static on group": quantized({"num_bits": 4, "strategy": "group", "actorder": "static"}),
    "weight on tensor_group": quantized({"strategy": "tensor_group", "actorder": "weight"}),
    "dynamic on channel": quantized({"strategy": "channel", "actorder": "dynamic"}),
    "no actorder": quantized({"strategy": "channel"}),
    "no quantization": json.dumps({"architectures": ["Qwen3ForCausalLM"]}) + "\n",
}
CLEARED = {"static on channel", "weight on tensor activations", "nested in text_config"}


def oracle_fix(base: Path, config: str | None, *, dry: bool, before: str | None) -> tuple[str, str | None]:
    """The oracle's vllm_config_fix on `config` (None: not downloaded) with `before` already at the corrected copy's
    place: what it printed, and what is at that place afterwards."""
    folder = base / "models" / STOCK.folder
    folder.mkdir(parents=True, exist_ok=True)
    if config is not None:
        (folder / "config.json").write_text(config)
    fixed = base / "vllm-config" / "qwen27b-config.json"
    if before is not None:
        fixed.parent.mkdir(exist_ok=True)
        fixed.write_text(before)
    [(status, printed)] = oracle_calls([f"DRY={int(dry)}; vllm_config_fix qwen27b"], env={"SPARK_LLM_HOME": str(base)})
    assert status == 0, printed
    return printed, fixed.read_text() if fixed.exists() else None


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("dry", [False, True])
@pytest.mark.parametrize("before", [None, "an earlier correction\n"])
def test_config_fix_matches_the_oracle(case: str, dry: bool, before: str | None, tmp_path: Path) -> None:
    base = oracle_state(tmp_path)
    printed, oracle_after = oracle_fix(base, CASES[case], dry=dry, before=before)
    m = machine(dry_run=dry)
    m.files.add_file(CONFIG, CASES[case])
    if before is not None:
        m.files.add_file(FIXED, before)

    fixed = vllm.config_fix(m.ctx, STOCK)

    assert (str(fixed) if fixed is not None else "") == printed.replace(str(base), str(HOME))
    after = m.files.read_text(FIXED) if m.files.exists(FIXED) else None
    assert after == oracle_after
    assert m.files.read_text(CONFIG) == CASES[case]  # the downloaded file is never changed
    assert m.console.lines == []


def test_config_fix_only_for_static_actorder() -> None:
    m = machine()
    m.files.add_file(CONFIG, CASES["static on channel"])

    fixed = vllm.config_fix(m.ctx, STOCK)

    assert fixed == FIXED
    weights = json.loads(m.files.read_text(FIXED))["quantization_config"]["config_groups"]["group_0"]["weights"]
    assert weights == {"num_bits": 8, "strategy": "channel", "actorder": None}
    for case in sorted(set(CASES) - CLEARED):
        other = machine()
        other.files.add_file(CONFIG, CASES[case])
        other.files.add_file(FIXED, "stale\n")

        assert vllm.config_fix(other.ctx, STOCK) is None, case
        assert not other.files.exists(FIXED), case  # a correction no longer needed is removed


def test_config_fix_under_dry_run_writes_nothing_but_returns_the_path() -> None:
    # vllm_config_fix gets $DRY: the path still shows in the printed docker run's mount (engine map G1)
    m = machine(dry_run=True)
    m.files.add_file(CONFIG, CASES["static on channel"])

    assert vllm.config_fix(m.ctx, STOCK) == FIXED
    assert not m.files.exists(FIXED)
    assert not m.files.exists(FIXED.parent)


def test_config_fix_before_the_download_does_nothing() -> None:
    m = machine()
    m.files.add_file(FIXED, "an earlier correction\n")

    assert vllm.config_fix(m.ctx, STOCK) is None
    assert m.files.read_text(FIXED) == "an earlier correction\n"  # sys.exit(0) first: nothing removed


@pytest.mark.parametrize(
    "text", ["{not json\n", "[1, 2]\n", '{"text_config": null}\n', '{"quantization_config": {"config_groups": [1]}}\n']
)
def test_config_fix_of_a_file_it_cannot_read_fails_with_its_name(text: str) -> None:
    # The oracle's python3 stops there with a traceback (and the start with it); the package names the file.
    m = machine()
    m.files.add_file(CONFIG, text)

    with pytest.raises(SparkLlmError, match=f"cannot read {CONFIG}: "):
        vllm.config_fix(m.ctx, STOCK)
    assert m.console.lines == []


def test_config_fix_of_a_config_json_it_cannot_open_fails_with_its_name() -> None:
    # A folder where config.json should be passes missing_for's `[ -s ]` and the oracle's os.path.exists; its open()
    # then fails (a traceback, status 1). The package names the file and the reason, as for a file it cannot parse.
    m = machine()
    m.files.add_dir(CONFIG)

    with pytest.raises(SparkLlmError) as raised:
        vllm.config_fix(m.ctx, STOCK)
    assert str(raised.value) == f"cannot read {CONFIG}: Is a directory"
    assert m.console.lines == []


@pytest.mark.parametrize("pythonpath", ["", "/workspace/lib"], ids=["none", "the-images"])
def test_key_gate_flags_are_the_recipe_scripts_docker_flags(pythonpath: str) -> None:
    # engine map S9: vf_start's DOCKER_EXTRA (1145) and vm_recipe's docker_args (1197) end with the same key gate, in
    # one string: the middleware's read-only mount, the key by name, PYTHONPATH with the image's own behind ours.
    gate = '-v $BASE/vllm-auth:/opt/spark-llm-auth:ro -e VLLM_API_KEY -e PYTHONPATH=/opt/spark-llm-auth${pp:+:$pp}"'
    assert gate in oracle_function("vf_start") and gate in oracle_function("vm_recipe")
    m = machine()
    [(status, oracle)] = oracle_calls([f'BASE={HOME}; pp="$PP"; printf %s "{gate}'], {"PP": pythonpath})

    assert status == 0
    assert vllm.key_gate_flags(m.ctx, pythonpath) == oracle
