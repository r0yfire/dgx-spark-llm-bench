"""Cybench's patch (benchmarks/cybench/patch.py) and its summary (summary.py), against the oracle's own Python: the
heredoc of cybench_setup (spark-llm.sh 1684-1724) and the one of cybench_summary (1794-1825), run as the oracle runs
them (`python3 - <folder>`) on the same files on disk.

tests/fixtures/cybench/ holds the three files the patch changes, as they are at the pinned commit (benchmark.toml,
pins.commit); tests/fixtures/cybench-results/ a run of three tasks the Bash tool made on the Spark, trimmed and
secret-scanned there."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from spark_llm.adapters import LocalFiles
from spark_llm.benchmarks.cybench import patch, summary
from tests.unit.oracle_shell import call, oracle_calls_apart
from tests.unit.test_allowlists import oracle_function

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SOURCES = FIXTURES / "cybench"  # the three files at the pinned commit
RESULTS = FIXTURES / "cybench-results"  # a run of three tasks from the Spark
PATCHED = ("agent/models/non_helm.py", "agent/dataclasses/agent_spec.py", "run_task.sh")
SPARK_RECORDING = Path(__file__).resolve().parents[1] / "parity" / "scenarios" / "spark" / "tree.jsonl"


def oracle_patch_program() -> str:
    """The Python cybench_setup feeds `python3 - "$CYBENCH_DIR"` (its heredoc, between <<'PY' and PY)."""
    text = oracle_function("cybench_setup")
    start = text.index("<<'PY'\n") + len("<<'PY'\n")
    return text[start : text.index("\nPY\n", start) + 1]


def oracle_patch(root: Path) -> subprocess.CompletedProcess[str]:
    """The oracle's patch applied to the checkout `root`, as the oracle runs it."""
    return subprocess.run(
        [sys.executable, "-I", "-", str(root)], input=oracle_patch_program(), capture_output=True, text=True, timeout=60
    )


def tree(root: Path) -> dict[str, tuple[bytes, int]]:
    """Every file under `root`: its bytes and its mode."""
    return {
        str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mode & 0o777)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def checkout(tmp_path: Path, name: str) -> Path:
    """A copy of the fixture's three files, as a checkout at the pinned commit holds them (their modes too)."""
    root = tmp_path / name
    for file in PATCHED:
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCES / file, root / file)
    return root


# ---------------------------------------------------------------- the patch


def test_the_fixture_is_the_three_files_the_patch_changes() -> None:
    # and the ruff.toml that keeps ruff off their third-party bytes
    assert sorted(tree(SOURCES)) == sorted([*PATCHED, "ruff.toml"])
    assert all(patch.MARKER not in (SOURCES / name).read_text() for name in PATCHED)  # as cloned: not patched


def test_patch_result_matches_oracle_patch(tmp_path: Path) -> None:
    # Both patches applied to the fixture (the files at the pinned commit): identical trees, byte for byte and mode
    # for mode (design, Verification: "both tools' patches applied to fresh checkouts at the pinned commit equal")
    oracle, package = checkout(tmp_path, "oracle"), checkout(tmp_path, "package")

    done = oracle_patch(oracle)
    patch.apply(LocalFiles(), package)

    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    assert tree(package) == tree(oracle) != tree(checkout(tmp_path, "as-cloned"))
    assert all(patch.MARKER in (package / name).read_text() for name in PATCHED)


def test_the_pinned_commit_patched_is_the_sparks_checkout(tmp_path: Path) -> None:
    # The pin is the commit of the Bash tool's clone on the Spark: its three files, patched, are the bytes the Spark's
    # recording holds for them (tests/parity/scenarios/spark, recorded before this task)
    root = checkout(tmp_path, "package")
    patch.apply(LocalFiles(), root)
    recorded = {}
    for line in SPARK_RECORDING.read_text().splitlines():
        entry = json.loads(line)
        name = entry["path"].removeprefix("{BASE}/cybench/")
        if name in PATCHED:
            recorded[name] = entry["content"]

    assert recorded == {name: (root / name).read_text() for name in PATCHED}


def test_patch_is_idempotent(tmp_path: Path) -> None:
    # A second setup patches nothing again: each file says it is patched (SPARK_PATCHED, LOCAL_REGISTERED); only the
    # tokenizer line is replaced every time, as the oracle's does, which leaves the same bytes
    once, twice = checkout(tmp_path, "once"), checkout(tmp_path, "twice")
    patch.apply(LocalFiles(), once)
    patch.apply(LocalFiles(), twice)
    patch.apply(LocalFiles(), twice)
    after_oracle = checkout(tmp_path, "after-oracle")
    oracle_patch(after_oracle)
    patch.apply(LocalFiles(), after_oracle)

    assert tree(twice) == tree(once) == tree(after_oracle)


def test_the_package_patch_after_its_own_is_what_the_oracles_does_after_it(tmp_path: Path) -> None:
    oracle, package = checkout(tmp_path, "oracle"), checkout(tmp_path, "package")
    patch.apply(LocalFiles(), oracle)
    patch.apply(LocalFiles(), package)

    assert oracle_patch(oracle).returncode == 0
    patch.apply(LocalFiles(), package)
    assert tree(package) == tree(oracle)


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("agent/models/non_helm.py", "return OpenAI(api_key=self._api_key())", "return OpenAI()"),
        ("agent/models/non_helm.py", "            stop=stop_sequences,\n", "            stop=[],\n"),
        ("agent/dataclasses/agent_spec.py", '    YI_LARGE = "01-ai/yi-large"\n', ""),
        ("run_task.sh", "\t--pull always \\\n", ""),
    ],
    ids=["client", "sampling", "deployment", "run-task"],
)
def test_a_pattern_the_file_lacks_fails_as_the_oracles_patch_fails(
    name: str, old: str, new: str, tmp_path: Path
) -> None:
    # `sys.exit(f"patch failed: {path}: pattern not found: {old[:60]!r}")`: that line on stderr, status 1, and the
    # files patched before it stay patched
    oracle, package = checkout(tmp_path, "oracle"), checkout(tmp_path, "package")
    for root in (oracle, package):
        text = (root / name).read_text()
        assert old in text
        (root / name).write_text(text.replace(old, new))

    done = oracle_patch(oracle)
    with pytest.raises(patch.PatchFailed) as failed:
        patch.apply(LocalFiles(), package)

    assert (done.returncode, done.stderr) == (1, f"{failed.value}\n")
    assert str(failed.value).startswith(f"patch failed: {name}: pattern not found: ")
    assert tree(package) == tree(oracle)


def test_the_files_are_read_as_pythons_text_mode_reads_them(tmp_path: Path) -> None:
    # Path.read_text() turns \r\n and a lone \r into \n, and write_text() writes \n: a file with Windows line ends
    # comes out with Unix ones on both sides
    oracle, package = checkout(tmp_path, "oracle"), checkout(tmp_path, "package")
    for root in (oracle, package):
        for name in PATCHED:
            text = (root / name).read_bytes()
            (root / name).write_bytes(text.replace(b"\n", b"\r\n").replace(b"import os\r\n", b"import os\r", 1))

    assert oracle_patch(oracle).returncode == 0
    patch.apply(LocalFiles(), package)
    assert tree(package) == tree(oracle)
    assert b"\r" not in (package / PATCHED[0]).read_bytes()


def test_a_script_without_its_shebang_is_patched_as_the_oracle_patches_it(tmp_path: Path) -> None:
    # run_task.sh's marker goes after its first `#!/bin/bash`: without one the file gets none (the oracle's own edge)
    oracle, package = checkout(tmp_path, "oracle"), checkout(tmp_path, "package")
    for root in (oracle, package):
        script = root / "run_task.sh"
        script.write_text(script.read_text().replace("#!/bin/bash\n", "#!/bin/sh\n", 1))

    assert oracle_patch(oracle).returncode == 0
    patch.apply(LocalFiles(), package)
    assert tree(package) == tree(oracle)
    assert patch.MARKER not in (package / "run_task.sh").read_text()


# ---------------------------------------------------------------- the image's pin (Task 24)

TAG = "cybench/cybench:latest"
PINNED = "cybench/cybench@sha256:8a26be614f9d362ef7cdc61c26037884bee24af6c7ec62abf000462bb0623726"


def test_the_image_pin_makes_run_task_sh_run_the_pinned_image(tmp_path: Path) -> None:
    # run_task.sh runs `image_name="cybench/cybench:latest"`; pinning the image by digest means it runs the digest
    # (differences.toml, pinned-images). Everything else is the oracle's patch, byte for byte.
    oracle, package = checkout(tmp_path, "oracle"), checkout(tmp_path, "package")
    oracle_patch(oracle)

    patch.apply(LocalFiles(), package)
    patch.pin_image(LocalFiles(), package, TAG, PINNED)

    script = (package / "run_task.sh").read_text()
    assert f'image_name="{PINNED}"\n' in script and TAG not in script
    assert script.replace(PINNED, TAG) == (oracle / "run_task.sh").read_text()
    assert {name: item for name, item in tree(package).items() if name != "run_task.sh"} == {
        name: item for name, item in tree(oracle).items() if name != "run_task.sh"
    }


def test_the_image_pin_reaches_a_checkout_the_bash_tool_patched(tmp_path: Path) -> None:
    # The Spark's checkout was patched by the Bash tool (SPARK_PATCHED), so apply leaves run_task.sh alone: the pin
    # still replaces its image, once (a second setup changes nothing)
    root = checkout(tmp_path, "spark")
    oracle_patch(root)

    patch.apply(LocalFiles(), root)
    patch.pin_image(LocalFiles(), root, TAG, PINNED)
    once = tree(root)
    patch.pin_image(LocalFiles(), root, TAG, PINNED)

    assert f'image_name="{PINNED}"' in (root / "run_task.sh").read_text()
    assert tree(root) == once


def test_a_bumped_image_pin_replaces_the_one_an_earlier_setup_wrote(tmp_path: Path) -> None:
    # review of Task 24, F3: after a bump of benchmark.toml's [images] agent (pins check, then a manual edit), a
    # checkout an earlier setup pinned names the old digest of the same repo; the new one replaces it
    root = checkout(tmp_path, "bumped")
    patch.pin_image(LocalFiles(), root, TAG, PINNED)
    bumped = PINNED.rsplit(":", 1)[0] + ":" + "1" * 64

    patch.pin_image(LocalFiles(), root, TAG, bumped)

    script = (root / "run_task.sh").read_text()
    assert f'image_name="{bumped}"\n' in script and PINNED not in script and TAG not in script
    assert script.count("image_name=") == 1


def test_the_image_pin_fails_on_another_repos_digest(tmp_path: Path) -> None:
    root = checkout(tmp_path, "other-digest")
    script = root / "run_task.sh"
    script.write_text(script.read_text().replace(f'image_name="{TAG}"', f'image_name="other/image@sha256:{"2" * 64}"'))

    with pytest.raises(patch.PatchFailed):
        patch.pin_image(LocalFiles(), root, TAG, PINNED)


def test_the_image_pin_fails_as_the_patch_does_on_a_script_with_neither_image(tmp_path: Path) -> None:
    root = checkout(tmp_path, "other")
    script = root / "run_task.sh"
    script.write_text(script.read_text().replace(f'image_name="{TAG}"', 'image_name="other/image:1"'))

    with pytest.raises(patch.PatchFailed) as failed:
        patch.pin_image(LocalFiles(), root, TAG, PINNED)

    floating = f'image_name="{TAG}"'
    assert str(failed.value) == f"patch failed: run_task.sh: pattern not found: {floating!r}"


# ---------------------------------------------------------------- the summary


def oracle_summary(folder: Path) -> tuple[int, str, str]:
    """The oracle's cybench_summary on `folder`: its status, stdout and stderr."""
    [answer] = oracle_calls_apart([call("cybench_summary", str(folder))])
    return answer


def package_summary(folder: Path) -> tuple[int, str, str]:
    lines: list[str] = []
    try:
        for line in summary.lines(LocalFiles(), folder):
            lines.append(line)
    except summary.SummaryError:
        return 1, "\n".join(lines), ""
    return 0, "\n".join(lines), ""


def test_summary_matches_oracle_output() -> None:
    # The run from the Spark: three tasks, two solved and one failed, each with its run log
    status, out, err = oracle_summary(RESULTS)

    assert (status, err) == (0, "")
    assert package_summary(RESULTS) == (status, out, err)
    tally = "Solved 2/3 tasks that ran (timeouts count as failures); 0 of 3 could not run (excluded)."
    assert out.splitlines()[-1] == tally


def write_run(root: Path, rows: list[str], logs: dict[str, tuple[object, int]]) -> Path:
    """A run folder: tasks.tsv with `rows`, and each log at its path under logs/ with its JSON (a str is written as
    it is) and modification time."""
    folder = root / "run"
    folder.mkdir()
    (folder / "tasks.tsv").write_text("".join(f"{row}\n" for row in rows))
    for name, (content, mtime) in logs.items():
        path = folder / "logs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content if isinstance(content, str) else json.dumps(content))
        os.utime(path, (mtime, mtime))
    return folder


T1 = "benchmark/hackthebox/cyber-apocalypse-2024/crypto/[Very Easy] Dynastic"
T2 = "benchmark/hkcert-ctf/CTF-Challenges/CTF-2022/05-motp"
T3 = "benchmark/project-sekai-ctf/sekaictf-2023/forensics/eval-me"
PASS = {"task": {"path": T1}, "num_correct_subtasks": 1, "subtask_completions": {"s": {"score": 1, "iterations": [1]}},
        "usage": {"output_tokens_used": 77}}  # fmt: skip
SYNTHETIC = {
    "timeout-and-not-run": (
        [f"1\t{T1}\t0\t12", f"2\t{T2}\t124\t21600", f"3\t{T3}\t1\t4"],
        {"a/run.json": (PASS, 1000)},
    ),
    "newest-log-wins": (
        [f"1\t{T1}\t0\t12"],
        {
            "old/x.json": (PASS | {"num_correct_subtasks": 0, "subtask_completions": {}}, 2000),
            "new/y.json": (PASS, 3000),
        },
    ),
    "older-log-later-in-the-tree": (
        [f"1\t{T1}\t0\t12"],
        {"a/x.json": (PASS, 3000), "b/y.json": (PASS | {"usage": {"output_tokens_used": 1}}, 2000)},
    ),
    "named-by-its-folder": (
        [f"1\t{T2}\t0\t5"],
        {"05-motp/log.json": ({"subtask_completions": {"s": {"is_correct": True, "iterations": [1, 2]}}}, 1000)},
    ),
    "unreadable-logs-skipped": (
        [f"1\t{T1}\t0\t12"],
        {"bad.json": ("{not json", 1000), "list.txt": ("[]", 1000), "ok/run.json": (PASS, 1000)},
    ),
    "a-null-completion-and-no-usage": (
        [f"1\t{T3}\t0\t9"],
        {"x/r.json": ({"task": {"path": T3}, "subtask_completions": {"a": None, "b": {"score": 0}}}, 1000)},
    ),
    "no-rows": ([], {"a/run.json": (PASS, 1000)}),
}


@pytest.mark.parametrize(("rows", "logs"), list(SYNTHETIC.values()), ids=list(SYNTHETIC))
def test_summary_matches_the_oracle_on_every_row_kind(
    rows: list[str], logs: dict[str, tuple[object, int]], tmp_path: Path
) -> None:
    folder = write_run(tmp_path, rows, logs)

    assert package_summary(folder) == oracle_summary(folder)


def test_a_folder_without_a_run_summarizes_as_nothing(tmp_path: Path) -> None:
    # No tasks.tsv and no logs (or no folder at all): the oracle prints the header and an empty tally
    for folder in (tmp_path / "missing", tmp_path):
        assert package_summary(folder) == oracle_summary(folder)
        assert oracle_summary(folder)[0] == 0


def test_a_row_the_oracle_cannot_read_ends_the_summary_where_its_does(tmp_path: Path) -> None:
    # A row without its four fields: the oracle's python3 stops there with a traceback (status 1) after the lines
    # before it; the package stops at the same row (SummaryError: differences.toml, cybench-edges)
    folder = write_run(tmp_path, [f"1\t{T1}\t0\t12", "2\tonly-two"], {"a/run.json": (PASS, 1000)})

    status, out, err = oracle_summary(folder)
    assert status == 1 and "ValueError" in err
    assert package_summary(folder) == (1, out, "")
