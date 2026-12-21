"""What the package does with a pin the Bash oracle lacks (Task 24), mapped back to the oracle's unpinned form, for the
unit tests that compare the two: the parity comparator's `pins` tolerance (tests/parity/compare.py), with each revision
and tool version its differences.toml entries name, read from the declarations, so the rest of the comparison stays
exact. The images pinned by digest are compared another way: the oracle is given the pinned image (VLLM_IMAGE,
LLAMA_IMAGE), its own way to pin one, and the image tests check what Cybench's pin changes directly. So are the pins
the package moved (Task 31, `bump`): the oracle these tests run holds the package's (tests/unit/oracle_shell.py)."""

from tests.parity import compare

PINS = tuple(
    pin
    for item in compare.differences()
    for spec in (item.get("tolerates") or {}).get("pins", [])
    if not isinstance(pin := compare.resolve_pin(spec), compare.ImagePin | compare.BumpPin)
)


def line(text: str) -> str:
    """One line of the package's output, its pins mapped back."""
    for pin in PINS:
        text = pin.line(text)
    return text


def text(output: str) -> str:
    """The package's output, line by line."""
    return "\n".join(line(one) for one in output.split("\n"))


def argv(words: list[str]) -> list[str]:
    """A program's argv the package ran, its pins mapped back."""
    for pin in PINS:
        words = pin.argv(words)
    return words


def outcome(result: tuple[int, str]) -> tuple[int, str]:
    """A test's (status, output) of the package, its output's pins mapped back."""
    return result[0], text(result[1])
