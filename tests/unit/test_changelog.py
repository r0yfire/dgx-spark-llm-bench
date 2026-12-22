"""CHANGELOG.md lists the package's intentional differences from the Bash tool: each entry of
tests/parity/INTENTIONAL_DIFFERENCES.md (generated from differences.toml) is linked from it, and each of its links
there names an entry (tools/check_links.py checks that the anchor exists; this checks that none is left out)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHANGELOG = ROOT / "CHANGELOG.md"
DIFFERENCES = ROOT / "tests" / "parity" / "INTENTIONAL_DIFFERENCES.md"
LINK = re.compile(r"tests/parity/INTENTIONAL_DIFFERENCES\.md#([a-z0-9-]+)")
DEFINITION = re.compile(r"^\[([^\]]+)\]:\s*(\S+)", re.MULTILINE)


def entries(differences: str) -> set[str]:
    return set(re.findall(r"^## (\S+)$", differences, re.MULTILINE))


def problems(changelog: str, differences: str) -> list[str]:
    """What keeps CHANGELOG.md from listing exactly the entries: one left out, a link to no entry, or a reference
    definition that the text never uses."""
    found = []
    named = set(LINK.findall(changelog))
    known = entries(differences)
    found += [f"{entry}: not in CHANGELOG.md" for entry in sorted(known - named)]
    found += [f"{entry}: CHANGELOG.md links to it, but it is no entry" for entry in sorted(named - known)]
    body = DEFINITION.sub("", changelog)
    for label, target in DEFINITION.findall(changelog):
        if LINK.search(target) and f"][{label}]" not in body:
            found.append(f"[{label}]: defined, never used")
    return found


def test_the_changelog_names_every_intentional_difference_and_only_those() -> None:
    assert problems(CHANGELOG.read_text(), DIFFERENCES.read_text()) == []
    assert len(entries(DIFFERENCES.read_text())) >= 46


def test_a_difference_left_out_or_misnamed_is_found() -> None:
    differences = "# Intentional differences\n\n## bench-lock\n\nText.\n\n## menu-interrupt\n\nText.\n"
    changelog = (
        "- A lock ([bench-lock][bench-lock]), and an old name ([wrapper][wrapper]).\n\n"
        "[bench-lock]: tests/parity/INTENTIONAL_DIFFERENCES.md#bench-lock\n"
        "[wrapper]: tests/parity/INTENTIONAL_DIFFERENCES.md#wrapper-help\n"
        "[unused]: tests/parity/INTENTIONAL_DIFFERENCES.md#bench-lock\n"
    )

    assert problems(changelog, differences) == [
        "menu-interrupt: not in CHANGELOG.md",
        "wrapper-help: CHANGELOG.md links to it, but it is no entry",
        "[unused]: defined, never used",
    ]
