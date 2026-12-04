"""The scenario writer (tests/parity/capture/writer.py) turns step A's output into a recorded scenario folder that
names nothing of the machine, never holds a secret file's bytes, and keeps what the oracle needs: types, sizes,
modes, times, link targets, the bytes of the small text files, every query's answer.

The step A output here is built by `step_a` in record_spark.sh's format; tests/parity/test_capture.py runs the real
script (bash 5, GNU find) and feeds its output to the same writer.
"""

import json
from pathlib import Path

import pytest

from tests.parity.capture import writer

HOME = "/home/sparkuser"
BASE = f"{HOME}/spark-llm"
HOST = "198.51.100.7"


def nul(*values: str) -> bytes:
    return b"".join(value.encode() + b"\0" for value in values)


def step_a(out: Path, *, entries: list[tuple[str, ...]], contents: dict[str, str] | None = None,
           queries: list[tuple[list[str], str, str, str, int]] | None = None, absent: list[str] | None = None,
           env: dict[str, str] | None = None, fidelity: str | None = None) -> Path:  # fmt: skip
    """A step A output folder: entries are (path, %y, %Y, size, mtime, mode, target)."""
    out.mkdir()
    (out / "format").write_text("spark-llm recording 1\n")
    (out / "plan.tsv").write_text(
        "secret\t{BASE}/.api_key\nsecret\t*/.env\nsecret\t{HF_HOME}/*token*\nenvset\tHF_TOKEN\n"
        + "".join(f"tool\t{name}\n" for name in ("python3", "docker", "git", "cmake", "curl", "sha256sum", "nvcc"))
    )
    meta = {"home": HOME, "base": BASE, "hf_home": f"{HOME}/.cache/huggingface", "machine": ""}
    meta |= {"recorded_at": "2026-12-04T12:00:00Z", "host": HOST, "host_name": "gx10-a1b2"}
    (out / "meta").write_bytes(nul(*(x for pair in meta.items() for x in pair)))
    (out / "env").write_bytes(nul(*(x for pair in (env or {}).items() for x in pair)))
    (out / "tools").write_bytes(nul("docker", "/usr/bin/docker", "git", "/usr/bin/git"))
    (out / "entries").write_bytes(b"".join(nul(*entry) for entry in entries))
    (out / "absent").write_bytes(nul(*(absent or [])))
    (out / "globs").write_bytes(nul(f"{BASE}/results/*/run.json", "0"))
    (out / "contents").mkdir()
    index = []
    for number, (path, text) in enumerate((contents or {}).items(), start=1):
        (out / "contents" / str(number)).write_text(text)
        index += [str(number), path]
    (out / "contents.index").write_bytes(nul(*index))
    (out / "queries").mkdir()
    for number, (argv, mode, stdout, stderr, status) in enumerate(queries or [], start=1):
        folder = out / "queries" / str(number)
        folder.mkdir()
        (folder / "argv").write_bytes(nul(*argv))
        (folder / "mode").write_text(mode + "\n")
        (folder / "stdout").write_text(stdout)
        (folder / "stderr").write_text(stderr)
        (folder / "status").write_text(f"{status}\n")
    if fidelity is not None:
        (out / "fidelity").write_text(fidelity)
    return out


def lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_writer_normalizes_paths_targets_contents_and_answers(tmp_path: Path) -> None:
    active = f"{BASE}/.active"
    out = step_a(
        tmp_path / "out",
        entries=[
            (BASE, "d", "d", "4096", "1764000000.5", "755", ""),
            (active, "f", "f", "36", "1764000001.9", "644", ""),
            (f"{BASE}/models/m/w.gguf", "f", "f", "40000000000", "1764000002.0", "644", ""),
            (f"{BASE}/myllmbox/models/m", "l", "d", "26", "1764000003.0", "777", f"{BASE}/models/m"),
            (f"{BASE}/venv/bin/python", "l", "f", "16", "1764000004.0", "777", "/usr/bin/python3"),
            ("/usr/local/cuda/bin/nvcc", "f", "f", "50000000", "1764000005.0", "755", ""),
            (f"{BASE}/sock", "s", "s", "0", "1764000006.0", "755", ""),
        ],
        contents={active: "flashnext-abl vllm-myllmbox 0.0.0.0\n"},
        queries=[
            (["hostname", "-I"], "firstword", f"{HOST}\n", "", 0),
            (["ip", "-4", "route", "get", "1.1.1.1"], "keep", f"1.1.1.1 via 192.168.7.1 dev e0 src {HOST}\n", "", 0),
            (["df", "-BG", "--output=avail", BASE], "keep", " Avail\n 812G\n", "", 0),
            (["git", "-C", f"{BASE}/myllmbox/recipe", "rev-parse", "HEAD"], "keep", "1668\n", "", 0),
        ],
        absent=[f"{BASE}/logs", f"{HOME}/.cache/huggingface/token"],
        env={"LANG": "en_US.utf8", "SPARK_LLM_HOME": BASE, "HF_TOKEN": "set"},
        fidelity="1 same\n2 same\n3 differs stdout\n4 same\n",
    )  # fmt: skip
    target = tmp_path / "spark"

    writer.write(out, target)

    tree = {entry["path"]: entry for entry in lines(target / "tree.jsonl")}
    assert tree["{BASE}"] == {"path": "{BASE}", "type": "dir", "mode": "755", "mtime": 1764000000}
    assert tree["{BASE}/.active"]["content"] == "flashnext-abl vllm-myllmbox 0.0.0.0\n"
    assert tree["{BASE}/models/m/w.gguf"] == {
        "path": "{BASE}/models/m/w.gguf", "type": "file", "mode": "644", "mtime": 1764000002, "size": 40000000000,
    }  # fmt: skip
    assert tree["{BASE}/myllmbox/models/m"] == {
        "path": "{BASE}/myllmbox/models/m", "type": "symlink", "mtime": 1764000003, "target": "{BASE}/models/m",
        "leads_to": "dir",
    }  # fmt: skip
    assert tree["{BASE}/venv/bin/python"]["leads_to"] == "file"
    assert tree["{SIDE}/machine/usr/local/cuda/bin/nvcc"]["mode"] == "755"
    assert "{BASE}/sock" not in tree
    answers = lines(target / "answers.jsonl")
    assert answers[0] == {
        "argv": ["hostname", "-I"],
        "mode": "firstword",
        "stdout": "{HOSTIP}\n",
        "stderr": "",
        "status": 0,
    }
    assert answers[1]["stdout"] == "1.1.1.1 via 192.0.2.1 dev e0 src {HOSTIP}\n"
    assert answers[2]["argv"] == ["df", "-BG", "--output=avail", "{BASE}"]
    assert answers[3]["argv"] == ["git", "-C", "{BASE}/myllmbox/recipe", "rev-parse", "HEAD"]
    facts = json.loads((target / "scenario.json").read_text())
    assert facts["env"] == {"LANG": "en_US.utf8", "SPARK_LLM_HOME": "{BASE}"}
    assert facts["env_set"] == ["HF_TOKEN"]
    assert facts["tools_missing"] == ["cmake", "curl", "nvcc", "python3", "sha256sum"]
    assert facts["absent"] == ["{BASE}/logs", "{HOME}/.cache/huggingface/token"]
    assert facts["globs"] == [{"pattern": "{BASE}/results/*/run.json", "matches": 0}]
    assert facts["tools"] == {"docker": "/usr/bin/docker", "git": "/usr/bin/git"}
    assert facts["api_key"] is False
    assert [line["same"] for line in lines(target / "fidelity.jsonl")] == [True, True, False, True]
    assert lines(target / "fidelity.jsonl")[2] == {"argv": answers[2]["argv"], "same": False, "differs": ["stdout"]}
    text = "".join(path.read_text() for path in target.iterdir())
    assert HOST not in text and HOME not in text and "sparkuser" not in text


def test_the_writer_keeps_no_secret_files_bytes(tmp_path: Path) -> None:
    out = step_a(
        tmp_path / "out",
        entries=[
            (f"{BASE}/.api_key", "f", "f", "42", "1764000000.0", "600", ""),
            (f"{BASE}/cybench/.env", "f", "f", "120", "1764000000.0", "600", ""),
            (f"{HOME}/.cache/huggingface/token", "f", "f", "37", "1764000000.0", "600", ""),
        ],
        # even had step A read them (it never does), the writer keeps a dummy
        contents={f"{BASE}/cybench/.env": "OPENAI_API_KEY=not-kept\n"},
    )
    writer.write(out, tmp_path / "spark")
    tree = {entry["path"]: entry for entry in lines(tmp_path / "spark" / "tree.jsonl")}
    assert "{BASE}/.api_key" not in tree
    assert json.loads((tmp_path / "spark" / "scenario.json").read_text())["api_key"] is True
    assert tree["{BASE}/cybench/.env"]["content"] == writer.SECRET_DUMMY
    assert tree["{HOME}/.cache/huggingface/token"]["content"] == writer.SECRET_DUMMY
    assert tree["{HOME}/.cache/huggingface/token"]["mode"] == "600"
    assert "not-kept" not in (tmp_path / "spark" / "tree.jsonl").read_text()


def test_a_file_that_is_not_text_or_changed_size_keeps_only_its_size(tmp_path: Path) -> None:
    out = step_a(
        tmp_path / "out",
        entries=[
            (f"{BASE}/models/m/config.json", "f", "f", "11", "1764000000.0", "644", ""),
            (f"{BASE}/models/m/odd.json", "f", "f", "3", "1764000000.0", "644", ""),
        ],
        contents={f"{BASE}/models/m/config.json": "{}", f"{BASE}/models/m/odd.json": "a\0b"},
    )
    writer.write(out, tmp_path / "spark")
    tree = {entry["path"]: entry for entry in lines(tmp_path / "spark" / "tree.jsonl")}
    assert "content" not in tree["{BASE}/models/m/config.json"] and tree["{BASE}/models/m/config.json"]["size"] == 11
    assert "content" not in tree["{BASE}/models/m/odd.json"] and tree["{BASE}/models/m/odd.json"]["size"] == 3


@pytest.mark.parametrize(
    ("home", "leak"),
    [(HOME, "user sparkuser@other"), ("/data/sparkuser", "/home/sparkuser/elsewhere")],
    ids=["user-at", "home-of-user-elsewhere"],
)
def test_the_writer_refuses_a_recording_that_still_names_the_machine(tmp_path: Path, home: str, leak: str) -> None:
    out = step_a(
        tmp_path / "out",
        entries=[(f"{BASE}/.active.json", "f", "f", str(len(leak)), "1764000000.0", "644", "")],
        contents={f"{BASE}/.active.json": leak},
    )
    meta = writer.pairs((out / "meta").read_bytes()) | {"home": home}
    (out / "meta").write_bytes(nul(*(x for pair in meta.items() for x in pair)))
    with pytest.raises(ValueError, match=r"still names the machine .* tree\.jsonl:1"):
        writer.write(out, tmp_path / "spark")
    assert not (tmp_path / "spark").exists()


def test_the_hosts_address_is_replaced_wherever_it_is(tmp_path: Path) -> None:
    text = f"bound to {HOST}:8000"
    out = step_a(
        tmp_path / "out",
        entries=[(f"{BASE}/.active.json", "f", "f", str(len(text)), "1764000000.0", "644", "")],
        contents={f"{BASE}/.active.json": text},
    )
    writer.write(out, tmp_path / "spark")
    assert lines(tmp_path / "spark" / "tree.jsonl")[0]["content"] == "bound to {HOSTIP}:8000"


def test_the_repo_becomes_its_placeholder_before_the_state_folder(tmp_path: Path) -> None:
    text = f"{HOME}/spark-llm-main/auth-proxy.py {BASE}/m"
    out = step_a(
        tmp_path / "out",
        entries=[(f"{BASE}/x.json", "f", "f", str(len(text)), "1764000000.0", "644", "")],
        contents={f"{BASE}/x.json": text},
    )
    writer.write(out, tmp_path / "spark")
    tree = lines(tmp_path / "spark" / "tree.jsonl")
    assert tree[0]["content"] == "{REPO}/auth-proxy.py {BASE}/m"


# ---------------------------------------------------------------- loading a recorded scenario (scenario.py)


def recorded_folder(tmp_path: Path) -> Path:
    vm = f"{BASE}/myllmbox"
    cy = f"{BASE}/cybench"
    out = step_a(
        tmp_path / "out",
        entries=[
            (BASE, "d", "d", "4096", "1764000000.0", "755", ""),
            (f"{BASE}/.api_key", "f", "f", "42", "1764000000.0", "600", ""),
            (f"{vm}/recipe/.git", "d", "d", "4096", "1764000000.0", "755", ""),
            (f"{vm}/recipe/run.sh", "f", "f", "900", "1764000000.0", "755", ""),
            (f"{BASE}/venv/bin/python", "l", "f", "16", "1764000000.0", "777", "/usr/bin/python3"),
            (f"{BASE}/venv/bin/hf", "f", "f", "300", "1764000000.0", "755", ""),
            (f"{BASE}/velogb10/velogb10/gb10_inference", "l", "N", "9", "1764000000.0", "777", "gone"),
            (f"{cy}/run_task.sh", "f", "f", "23", "1764000000.0", "755", ""),
            ("/usr/local/cuda/bin/nvcc", "f", "f", "50000000", "1764000005.0", "755", ""),
            (f"{BASE}/aider-bench/aider/.git", "d", "d", "4096", "1764000000.0", "755", ""),
        ],
        contents={f"{cy}/run_task.sh": "#!/bin/bash\ndocker run\n"},
        queries=[
            (["git", "-C", f"{vm}/recipe", "rev-parse", "HEAD"], "keep", "1668\n", "", 0),
            (["git", "-C", f"{BASE}/aider-bench/aider", "rev-parse", "HEAD"], "keep", "5dc9\n", "", 0),
            (["git", "-C", f"{BASE}/aider-bench/aider", "status", "--porcelain"], "keep", " M x\n", "", 0),
            (["git", "-C", f"{BASE}/polystrata", "rev-parse", "HEAD"], "keep", "",
             "fatal: cannot change to '/x': No such file or directory\n", 128),
            (["hostname", "-I"], "firstword", f"{HOST}\n", "", 0),
            (["docker", "ps", "-a", "--format", "{{.Names}}"], "keep", "qwen38-flash-next\n", "", 0),
        ],
        env={"LANG": "en_US.utf8", "PORT": "8000", "HF_TOKEN": "set"},
    )  # fmt: skip
    (out / "tools").write_bytes(nul("docker", "/usr/bin/docker", "git", "/usr/bin/git", "python3", "/usr/bin/python3"))
    target = tmp_path / "scenarios" / "spark"
    writer.write(out, target)
    return target


def test_a_recorded_folder_loads_as_a_recorded_scenario(tmp_path: Path) -> None:
    from tests.parity import scenario as scenarios

    found = scenarios.load_recorded(recorded_folder(tmp_path), "spark")

    assert (found.name, found.recorded, found.api_key, found.docker) == ("spark", True, True, True)
    assert found.missing_tools == ["cmake", "curl", "nvcc", "sha256sum"]
    assert found.env == {"HF_TOKEN": scenarios.CREDENTIAL_STAND_IN, "LANG": "en_US.utf8", "PORT": "8000"}
    tree = {entry.path: entry for entry in found.tree}
    # the programs the oracle runs by path are stubs (a link to one included); a dangling link stays a link
    assert tree["{BASE}/myllmbox/recipe/run.sh"].type == "stub"
    assert tree["{BASE}/venv/bin/python"].type == "stub" and tree["{BASE}/venv/bin/python"].target is None
    assert tree["{BASE}/venv/bin/hf"].type == "stub"
    assert tree["{BASE}/velogb10/velogb10/gb10_inference"].type == "symlink"
    assert tree["{SIDE}/machine/usr/local/cuda/bin/nvcc"].type == "stub"
    assert tree["{BASE}/cybench/run_task.sh"].type == "stub"
    assert tree["{BASE}/cybench/run_task.sh"].content == "#!/bin/bash\ndocker run\n"  # kept after the stub's lines
    # the checkouts' heads and states as the git stub reads them; a failed rev-parse leaves no head
    assert tree["{BASE}/myllmbox/recipe/.git/HEAD"].content == "1668\n"
    assert tree["{BASE}/aider-bench/aider/.git/HEAD"].content == "5dc9\n"
    assert tree["{BASE}/aider-bench/aider/.git/PORCELAIN"].content == " M x\n"
    assert "{BASE}/polystrata/.git/HEAD" not in tree
    assert "{BASE}/.api_key" not in tree  # the harness writes a fresh key
    # every other answer is the world's, with the host's address as the worlds' own
    answers = {tuple(answer.argv or ()): answer for answer in found.answers}
    assert answers[("hostname", "-I")].responses[0].stdout == f"{scenarios.HOSTIP}\n"
    assert answers[("docker", "ps", "-a", "--format", "{{.Names}}")].responses[0].stdout == "qwen38-flash-next\n"
    assert not any(argv[:1] == ("git",) for argv in answers)


def test_the_scenarios_include_a_recorded_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.parity import scenario as scenarios

    folder = recorded_folder(tmp_path)
    (folder.parent / "installed.toml").write_text('name = "installed"\ndescription = "x"\n')
    monkeypatch.setattr(scenarios, "SCENARIOS", folder.parent)
    scenarios.load.cache_clear()
    try:
        assert scenarios.names() == ["installed", "spark"]
        assert scenarios.recorded_names() == ["spark"]
        assert scenarios.load("spark").recorded is True
    finally:
        scenarios.load.cache_clear()


@pytest.mark.parametrize(
    "text", ["serving on gx10-a1b2:8000", "GX10-A1B2.lan", "host=gx10-a1b2"], ids=["word", "case", "after-equals"]
)
def test_the_writer_refuses_a_recording_that_names_the_host(tmp_path: Path, text: str) -> None:
    out = step_a(
        tmp_path / "out",
        entries=[(f"{BASE}/.active.json", "f", "f", str(len(text)), "1764000000.0", "644", "")],
        contents={f"{BASE}/.active.json": text},
    )
    with pytest.raises(ValueError, match=r"still names the machine .* tree\.jsonl:1"):
        writer.write(out, tmp_path / "spark")


def test_the_host_name_inside_a_longer_name_is_not_the_host(tmp_path: Path) -> None:
    text = "image qwen38-gx10-a1b2x:v1 and gx10-a1b2-extra"
    out = step_a(
        tmp_path / "out",
        entries=[(f"{BASE}/.active.json", "f", "f", str(len(text)), "1764000000.0", "644", "")],
        contents={f"{BASE}/.active.json": text},
    )
    writer.write(out, tmp_path / "spark")
    assert "host_name" not in (tmp_path / "spark" / "scenario.json").read_text()


# ---------------------------------------------------------------- fix round 1 (review of 00c6320)


def route(src: str, via: str = "192.168.7.1") -> tuple[list[str], str, str, str, int]:
    return (["ip", "-4", "route", "get", "1.1.1.1"], "keep", f"1.1.1.1 via {via} dev e0 src {src} uid 1000\n", "", 0)


def with_meta(out: Path, **more: str) -> Path:
    meta = writer.pairs((out / "meta").read_bytes()) | more
    (out / "meta").write_bytes(nul(*(x for pair in meta.items() for x in pair)))
    return out


def test_the_writer_refuses_a_route_src_that_is_not_the_host_address(tmp_path: Path) -> None:
    """F1: the oracle takes the host's address from the route's src; one that differs from hostname -I's first word
    is another address of the machine: refused, never rewritten to {HOSTIP}."""
    out = step_a(tmp_path / "out", entries=[], queries=[(["hostname", "-I"], "firstword", f"{HOST}\n", "", 0),
                                                        route("203.0.113.9")])  # fmt: skip
    with pytest.raises(ValueError, match=r"still names the machine .* answers\.jsonl:2"):
        writer.write(out, tmp_path / "spark")
    assert not (tmp_path / "spark").exists()


def test_the_route_src_of_the_host_becomes_its_placeholder(tmp_path: Path) -> None:
    out = step_a(tmp_path / "out", entries=[], queries=[route(HOST)])
    writer.write(out, tmp_path / "spark")
    assert lines(tmp_path / "spark" / "answers.jsonl")[0]["stdout"].endswith("src {HOSTIP} uid 1000\n")


@pytest.mark.parametrize(
    ("where", "address"),
    [
        ("content", "203.0.113.20"),  # another word of hostname -I (step A's meta)
        ("content", "2001:db8::5"),  # an IPv6 one (it can hold the MAC)
        ("content", "192.168.7.1"),  # the route's gateway, which the route's own answer no longer holds
        ("ss", "203.0.113.30"),  # a listener bound to one of the machine's addresses
    ],
    ids=["other-address", "ipv6", "gateway-elsewhere", "ss-listener"],
)
def test_the_writer_refuses_any_other_address_step_a_saw(tmp_path: Path, where: str, address: str) -> None:
    text = f"bound to {address}" if where == "content" else ""
    ss = "State Recv-Q Send-Q Local Address:Port Peer Address:Port\n"
    if where == "ss":
        ss += f"LISTEN 0 4096 {address}:8000 0.0.0.0:*\n"
    out = step_a(
        tmp_path / "out",
        entries=[(f"{BASE}/.active.json", "f", "f", str(len(text)), "1764000000.0", "644", "")],
        contents={f"{BASE}/.active.json": text},
        queries=[route(HOST), (["ss", "-ltn", "( sport = :8000 )"], "keep", ss, "", 0)],
    )
    with_meta(out, host_addresses=f"{HOST} 203.0.113.20 2001:db8::5 ")
    with pytest.raises(ValueError, match="still names the machine"):
        writer.write(out, tmp_path / "spark")


def test_wildcard_loopback_and_lookalike_addresses_are_not_the_machines(tmp_path: Path) -> None:
    ss = (
        "State Recv-Q Send-Q Local Address:Port Peer Address:Port\n"
        "LISTEN 0 4096 0.0.0.0:8000 0.0.0.0:*\nLISTEN 0 4096 [::]:8000 [::]:*\nLISTEN 0 5 127.0.0.1:8001 0.0.0.0:*\n"
    )
    text = f"not the host: {HOST}0 and 1{HOST}"
    out = step_a(
        tmp_path / "out",
        entries=[(f"{BASE}/x.json", "f", "f", str(len(text)), "1764000000.0", "644", "")],
        contents={f"{BASE}/x.json": text},
        queries=[route(HOST), (["ss", "-ltn", "( sport = :8000 )"], "keep", ss, "", 0)],
    )
    with_meta(out, host_addresses=f"{HOST} 172.17.0.1 ")
    writer.write(out, tmp_path / "spark")
    assert lines(tmp_path / "spark" / "tree.jsonl")[0]["content"] == text  # a longer number is not the address
    assert lines(tmp_path / "spark" / "answers.jsonl")[1]["stdout"] == ss


def test_the_writer_refuses_duplicate_entries_that_disagree(tmp_path: Path) -> None:
    """F4: two listings of one path must agree (the same type, link target, size, time and mode)."""
    out = step_a(
        tmp_path / "out",
        entries=[
            (f"{BASE}/models", "l", "d", "12", "1764000000.0", "777", "/data/models"),
            (f"{BASE}/models", "d", "d", "4096", "1764000000.0", "755", ""),
        ],
    )
    with pytest.raises(ValueError, match=r"listed twice, differently: \{BASE\}/models"):
        writer.write(out, tmp_path / "spark")


def test_duplicate_entries_that_agree_are_one(tmp_path: Path) -> None:
    entry = (f"{BASE}/models", "d", "d", "4096", "1764000000.0", "755", "")
    out = step_a(tmp_path / "out", entries=[entry, entry])
    writer.write(out, tmp_path / "spark")
    assert [e["path"] for e in lines(tmp_path / "spark" / "tree.jsonl")] == ["{BASE}/models"]


@pytest.mark.parametrize(
    ("target", "kept", "lands"),
    [
        ("data/models", "data/models", "{BASE}/data/models"),
        (f"{HOME}/models-disk", "{HOME}/models-disk", "{HOME}/models-disk"),
        ("/data/models", "{HOME}/.spark-llm-link-targets/data/models", "{HOME}/.spark-llm-link-targets/data/models"),
    ],
    ids=["in-the-state-folder", "in-the-home", "outside"],
)
def test_a_recorded_folder_that_is_a_link_stays_a_link(tmp_path: Path, target: str, kept: str, lands: str) -> None:
    """F4: a link listed with entries under it (step A lists a tree root that is a link as the link, and what it
    leads to through it) loads as the link, its entries where it leads; a target outside the state folder and the
    home is moved into the case's home (where a tool may write through it, as on the machine)."""
    from tests.parity import materialize
    from tests.parity import scenario as scenarios

    out = step_a(
        tmp_path / "out",
        entries=[
            (BASE, "d", "d", "4096", "1764000000.0", "755", ""),
            (f"{BASE}/models", "l", "d", str(len(target)), "1764000001.0", "777", target),
            (f"{BASE}/models/m", "d", "d", "4096", "1764000002.0", "755", ""),
            (f"{BASE}/models/m/config.json", "f", "f", "2", "1764000003.0", "644", ""),
        ],
        contents={f"{BASE}/models/m/config.json": "{}"},
    )
    writer.write(out, tmp_path / "scenarios" / "spark")
    found = scenarios.load_recorded(tmp_path / "scenarios" / "spark", "spark")
    tree = {entry.path: entry for entry in found.tree}
    assert (tree["{BASE}/models"].type, tree["{BASE}/models"].target) == ("symlink", kept)
    assert tree[f"{lands}/m/config.json"].content == "{}"
    assert not any(path.startswith("{BASE}/models/") for path in tree)
    side = materialize.Side(tmp_path / "case")
    base = materialize.materialize(found, side.root)
    assert (base / "models").is_symlink()
    assert (base / "models" / "m" / "config.json").read_text() == "{}"
    assert Path(side.resolve(lands), "m", "config.json").is_file()
