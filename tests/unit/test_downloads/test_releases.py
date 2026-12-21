"""Pinned release tarballs (spark-llm.sh tf_install 851-870, vg_install 922-938)."""

from pathlib import Path

import pytest

from spark_llm.core.downloads import Downloads
from spark_llm.errors import SparkLlmError
from tests.unit.machine import HOME, Machine, machine
from tests.unit.oracle_shell import oracle_variables
from tests.unit.test_downloads.helpers import (
    SHA,
    oracle_machine,
    oracle_run,
    oracle_shown,
    shown,
)

# ---------------------------------------------------------------- pinned release tarballs

# the URLs of the oracle at the package's pins (tests/unit/oracle_shell.py): veloGB10's repository is now VeloEngine
RELEASES = {
    "tensorfold": ("tf_install", "TF_DIR", "TF_VERSION", "TF_SHA256", "tensorfold-{v}-linux-aarch64.tar.gz",
                   "https://github.com/ashhart/TensorFold/releases/download/v{v}", "TensorFold"),
    "velogb10": ("vg_install", "VG_DIR", "VG_VERSION", "VG_SHA256", "{VG_TARBALL}",
                 "https://github.com/sf-stav/VeloEngine/releases/download/{v}", "veloGB10"),
}  # fmt: skip


@pytest.mark.parametrize("engine", RELEASES)
def test_release_under_dry_run_prints_the_oracles_lines(engine: str) -> None:
    # spark-llm.sh 857-861 and 927-931: `run mkdir`, `run curl`, then the two described steps (859, 929), verbatim.
    function, folder_var, version_var, sha_var, tarball, url, label = RELEASES[engine]
    values = oracle_variables([folder_var, version_var, sha_var, "VG_TARBALL"])
    version = values[version_var]
    tarball_name = tarball.format(v=version, VG_TARBALL=values["VG_TARBALL"])
    folder = Path(values[folder_var])
    m = oracle_machine()
    status, output = oracle_run(f"DRY=1; {function}")

    Downloads(m.ctx).release(
        f"{url.format(v=version)}/{tarball_name}", values[sha_var], folder,
        expect=folder / "bin" / "x", name=label, version=version,
    )  # fmt: skip

    assert status == 0
    assert oracle_shown(output)[0][1].startswith(f"Installing {label} {version} (")  # the engine's own line
    assert shown(m) == oracle_shown(output)[1:]
    assert shown(m)[2:] == [
        ("info", f"+ check sha256 of {folder}/{tarball_name} is {values[sha_var]}"),
        ("info", f"+ tar -xzf {folder}/{tarball_name} -C {folder}"),
    ]


TF = HOME / "tensorfold"
TARBALL = TF / "tensorfold-1.3.6-linux-aarch64.tar.gz"
TF_URL = "https://github.com/ashhart/TensorFold/releases/download/v1.3.6/tensorfold-1.3.6-linux-aarch64.tar.gz"
TF_BIN = TF / "tensorfold-1.3.6-linux-aarch64" / "bin" / "tensorfold-native"
GET = ["curl", "-fsSL", "-o", str(TARBALL), TF_URL]
CHECK = ["sha256sum", "-c", "--quiet", "-"]
UNPACK = ["tar", "-xzf", str(TARBALL), "-C", str(TF)]


def release_machine(*, get: int = 0, check: int = 0, unpack: int = 0, binary: bool = True) -> Machine:
    """A real run's machine whose curl writes the tarball, whose `sha256sum -c` answers `check` and whose tar
    unpacks the engine (or a tarball without it)."""
    m = machine()
    m.commands.run_returns(GET, get, effect=lambda: m.files.add_file(TARBALL, b"tarball") if get == 0 else None)
    m.commands.run_returns(CHECK, check, cwd=TF, input=f"{SHA}  {TARBALL.name}\n")
    m.commands.run_returns(
        UNPACK, unpack, effect=lambda: m.files.add_file(TF_BIN, mode=0o755) if binary and unpack == 0 else None
    )
    return m


def release(m: Machine) -> None:
    Downloads(m.ctx).release(TF_URL, SHA, TF, expect=TF_BIN, name="TensorFold", version="1.3.6")


def test_release_fetches_checks_and_unpacks() -> None:
    m = release_machine()

    release(m)

    assert [(run.argv, run.cwd, run.input, run.check) for run in m.commands.runs] == [
        (GET, None, None, False),
        (CHECK, TF, f"{SHA}  {TARBALL.name}\n", False),  # ( cd "$TF_DIR" && printf ... | sha256sum -c --quiet - )
        (UNPACK, None, None, False),
    ]
    assert m.files.is_executable(TF_BIN) and m.files.exists(TARBALL)  # the tarball stays, as the oracle leaves it
    assert m.console.lines == []


def test_sha_mismatch_deletes_and_names_file() -> None:
    # spark-llm.sh 866-867: the expected hash is the pin, never the release's own; a tarball off its pin is deleted.
    m = release_machine(check=1)

    with pytest.raises(SparkLlmError) as raised:
        release(m)

    assert str(raised.value) == f"TensorFold 1.3.6 tarball does not match the pinned SHA-256 ({SHA}); deleted it"
    assert not m.files.exists(TARBALL)
    assert [run.argv for run in m.commands.runs] == [GET, CHECK]  # nothing unpacked


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ({"get": 22}, f"TensorFold download failed ({TF_URL})"),
        ({"unpack": 2}, f"could not unpack {TARBALL}"),
        ({"binary": False}, f"the TensorFold 1.3.6 tarball has no {TF_BIN}"),
    ],
    ids=["download", "unpack", "binary"],
)
def test_release_failures_name_the_engine_as_the_oracle_does(failure: dict[str, int], message: str) -> None:
    m = release_machine(**failure)

    with pytest.raises(SparkLlmError) as raised:
        release(m)

    assert str(raised.value) == message


def test_pin_matches_is_the_oracles_check() -> None:
    m = machine()
    m.files.add_dir(TF)
    m.commands.run_returns(CHECK, 1, cwd=TF, input=f"{SHA}  pkg.tar.gz\n")

    assert not Downloads(m.ctx).pin_matches(TF, "pkg.tar.gz", SHA)
    assert Downloads(m.ctx).pin_matches(TF, "pkg.tar.gz", SHA)
