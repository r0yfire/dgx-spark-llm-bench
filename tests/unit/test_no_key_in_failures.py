"""No test prints a key in its failure output, a key it generated included (review of Task 9, F1).

pytest's assertion rewriting explains a call it meets in an assertion by its arguments: `assert HiddenKey(k) == ...`
prints `HiddenKey('sk-local-...')`, and `assert http.get(url, key=k).status == 200` prints the call with `key=...`.
A name is shown by its repr only, and a tuple or list display by the repr of its items. So the tests hold keys as
HiddenKey values in names (`got, want = HiddenKey(a), HiddenKey(b)` then `assert got == want`, which shows two
fingerprints), keep a keyed call's result in a name before asserting on it, or reduce a key to a bool first. The probe
runs show each form with pytest's own reporting; the lint below finds the two forms that print a key in every
assertion under tests/.

`-l` (show the locals of a failing test) is the one way around this: it prints every local, a key held in one too.
"""

import ast
import secrets
from collections.abc import Iterator
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[1]
PROBE = """
import os
import types

from tests.fakes.http import HiddenKey


def fetch(url: str, *, key: str | None = None) -> types.SimpleNamespace:
    return types.SimpleNamespace(status=401)


def test_keys_differ() -> None:
    key, other = os.environ["PROBE_KEY"], os.environ["PROBE_OTHER"]
{assertion}
"""
SAFE = {
    "keys held as HiddenKey in names": "    got, want = HiddenKey(key), HiddenKey(other)\n    assert got == want",
    "a keyed call's result in a name": "    response = fetch('/v1/models', key=key)\n    assert response.status == 200",
    "a bool computed first": "    same = key == other\n    assert same",
    "HiddenKey in a tuple display": "    assert ('GET', HiddenKey(key)) == ('GET', HiddenKey(other))",
}
LEAKING = {
    "HiddenKey called in the comparison": "    assert HiddenKey(key) == HiddenKey(other)",
    "a keyed call in the comparison": "    assert fetch('/v1/models', key=key).status == 200",
    "a key compared as itself": "    assert key == other",
    "a key in a display": "    assert {'VLLM_API_KEY': key} == {'VLLM_API_KEY': other}",
    "a key in an f-string argument": "    assert len(f'Bearer {key}') == 0",
}


def probe(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, assertion: str, verbosity: str) -> bool:
    """Run a test that fails `assertion` with two generated keys (given through the environment, so they are not in
    its source); whether pytest's output shows either key."""
    key, other = "sk-local-" + secrets.token_hex(16), "sk-local-" + secrets.token_hex(16)
    monkeypatch.setenv("PROBE_KEY", key)
    monkeypatch.setenv("PROBE_OTHER", other)
    pytester.makepyfile(test_probe=PROBE.format(assertion=assertion))
    result = pytester.runpytest(verbosity, "-p", "no:cacheprovider")
    result.assert_outcomes(failed=1)
    output = "\n".join(result.outlines + result.errlines)
    return key in output or other in output


@pytest.mark.parametrize("verbosity", ["-q", "-vv"])
@pytest.mark.parametrize("form", SAFE)
def test_the_forms_the_tests_use_show_no_key(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, form: str, verbosity: str
) -> None:
    shown = probe(pytester, monkeypatch, SAFE[form], verbosity)

    assert not shown


@pytest.mark.parametrize("form", LEAKING)
def test_a_call_in_an_assertion_shows_its_key(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    # The control: the probe sees a key when one is printed, so the forms above pass for the right reason.
    shown = probe(pytester, monkeypatch, LEAKING[form], "-q")

    assert shown


# ---------------------------------------------------------------- the lint over every assertion under tests/

# Not keys: spark-llm.sh's probe value (spark-llm-probe-wrong-key) and a recorded scenario's api_key (a bool).
NOT_SECRET = frozenset({"WRONG", "WRONG_KEY", "api_key"})
KEY_FUNCTIONS = frozenset({"sorted", "min", "max", "sort"})  # their key= is a function, not a secret


def _names_a_key(node: ast.expr) -> bool:
    """A name or attribute `key` or `*_key`: what the tests call a key (WRONG_KEY, the oracle's probe value, aside).
    Limits: a key held under another name, or reached by a subscript (`env["VLLM_API_KEY"]`), is not seen."""
    name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
    return name is not None and name not in NOT_SECRET and (name.lower() == "key" or name.lower().endswith("_key"))


def _function(call: ast.Call) -> str | None:
    return call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", None)


def _raw_key_in(node: ast.expr) -> bool:
    """Whether pytest's repr of `node` holds a key as itself: a key's name, an f-string holding one, or a display
    (tuple, list, set, dict) holding one of those. A HiddenKey(...) item shows a fingerprint, and a call's result is
    shown, never its arguments."""
    if _names_a_key(node):
        return True
    if isinstance(node, ast.JoinedStr):
        return any(isinstance(part, ast.FormattedValue) and _names_a_key(part.value) for part in node.values)
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        return any(_raw_key_in(item) for item in node.elts)
    if isinstance(node, ast.Dict):
        return any(_raw_key_in(item) for item in (*node.keys, *node.values) if item is not None)
    return False


def _shown(node: ast.expr) -> Iterator[ast.expr]:
    """What pytest's assertion rewriting shows of an assertion: it goes through comparisons, boolean, unary and binary
    operators, attributes and calls (showing a call's arguments), and shows a name, subscript or display by its repr.
    A sort key function (sorted(..., key=f)) is not shown as a value."""
    yield node
    parts: list[ast.expr] = []
    if isinstance(node, ast.Compare):
        parts = [node.left, *node.comparators]
    elif isinstance(node, ast.BoolOp):
        parts = node.values
    elif isinstance(node, ast.UnaryOp):
        parts = [node.operand]
    elif isinstance(node, ast.BinOp):
        parts = [node.left, node.right]
    elif isinstance(node, ast.Attribute | ast.Starred):
        parts = [node.value]
    elif isinstance(node, ast.Call):
        sort = _function(node) in KEY_FUNCTIONS
        parts = [node.func, *node.args, *(kw.value for kw in node.keywords if not (sort and kw.arg == "key"))]
    for part in parts:
        yield from _shown(part)


def _shows_a_key(node: ast.expr) -> bool:
    if isinstance(node, ast.Call):
        if _function(node) == "HiddenKey":  # pytest shows the call's argument: the key
            return True
        if _function(node) in KEY_FUNCTIONS:
            return False
        return any(
            keyword.arg == "key"
            and not isinstance(keyword.value, ast.Constant)
            and not (isinstance(keyword.value, ast.Name) and keyword.value.id in NOT_SECRET)
            for keyword in node.keywords
        )
    return _raw_key_in(node)


def key_printing_assertions(source: str) -> list[int]:
    """The lines of the assertions in `source` whose failure output would show a key."""
    return sorted(
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Assert)
        # `assert x.key` alone fails only on an empty value: nothing to show
        and not isinstance(node.test, ast.Name | ast.Attribute)
        and any(_shows_a_key(part) for part in _shown(node.test))
    )


def test_no_assertion_under_tests_prints_a_key() -> None:
    found = []
    for path in sorted(TESTS.rglob("*.py")):
        if "oracle" in path.relative_to(TESTS).parts:
            continue
        name, lines = path.relative_to(TESTS.parent).as_posix(), path.read_text().splitlines()
        found += [f"{name}:{line}: {lines[line - 1].strip()}" for line in key_printing_assertions(path.read_text())]

    assert found == []


@pytest.mark.parametrize("form", LEAKING)
def test_the_lint_finds_the_leaking_forms(form: str) -> None:
    assert key_printing_assertions(PROBE.format(assertion=LEAKING[form])) != []


@pytest.mark.parametrize("form", SAFE)
def test_the_lint_leaves_the_safe_forms_alone(form: str) -> None:
    assert key_printing_assertions(PROBE.format(assertion=SAFE[form])) == []
