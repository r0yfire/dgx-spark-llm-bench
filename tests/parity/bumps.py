"""The package's machine where it moved a pin the oracle keeps (Task 31: differences.toml's `bump` pins).

The oracle (v1.0.0) keeps the pins it had; the package moved some (an engine's version, its tarball's SHA-256, a
commit, a repository). The comparator reads each moved value the package writes as the oracle's (compare.BumpPin).
The machine must hold the same at both: what the oracle's machine has at the oracle's value (an engine unpacked into
a folder named by its version, a checkout at a commit, a build stamped with it, an image tagged with it), the
package's has at the package's. So the package's side gets the case's scenario and world with each bumped value the
oracle has read as the package's, exactly (the values differences.toml writes, never a pattern), in every path,
content, link target, image and container name, server, answer and HTTP answer. A folder the package keeps elsewhere
than the oracle (a move: PolyStrata's and blazux's checkouts, R31-11) is read the same way, as a
whole path, before the bumps. The machine's environment is left as it is: a setting the user set is used as given by
both.
"""

from collections.abc import Sequence

from tests.parity import compare, world
from tests.parity import scenario as scenarios

type Pairs = Sequence[compare.BumpPin | compare.Moved]


def _every() -> tuple[compare.BumpPin | compare.Moved, ...]:
    return (*compare.moves(), *compare.bumps())


def _new(value: object, pairs: Pairs) -> object:
    """`value` (a text, or a list, tuple or mapping of them, as deep as it goes) with each moved folder the oracle has
    read as the package's, then each bumped value, the longest first (a full commit before its first characters)."""
    if isinstance(value, str):
        for pin in sorted(pairs, key=lambda pin: (not isinstance(pin, compare.Moved), -len(pin.old))):
            value = pin.forward(value) if isinstance(pin, compare.Moved) else value.replace(pin.old, pin.new)
        return value
    if isinstance(value, list | tuple):
        return type(value)(_new(item, pairs) for item in value)
    if isinstance(value, dict):
        return {_new(key, pairs): _new(item, pairs) for key, item in value.items()}
    return value


def at_package_pins(text: str, pairs: Pairs | None = None) -> str:
    """`text` with each bumped value the oracle has read as the package's: the oracle the unit tests run
    (tests/unit/oracle_shell.py)."""
    return str(_new(text, compare.bumps() if pairs is None else pairs))


def machine(scenario: scenarios.Scenario, pairs: Pairs | None = None) -> scenarios.Scenario:
    """The package's side of `scenario`: its whole tree (the kits' entries taken in) and images, with each moved
    folder and bumped value read as the package's; the kits it names are already in."""
    pairs = _every() if pairs is None else pairs
    if not pairs:
        return scenario
    data = scenario.model_dump(exclude={"env"})
    data["tree"] = [entry.model_dump() for entry in scenarios.tree(scenario)]
    data["images"] = {name: image.model_dump() for name, image in scenarios.images(scenario).items()}
    data |= {"kits": [], "without": [], "remove": []}
    moved = _new(data, pairs)
    assert isinstance(moved, dict)
    return scenarios.Scenario.model_validate({**moved, "env": scenario.env})


def answers(found: world.World, pairs: Pairs | None = None) -> world.World:
    """The package's side of a case's world: every rule's argv, folder, input and responses (what they print and
    what they make or remove), and every HTTP answer, with each moved folder and bumped value read as the package's."""
    pairs = _every() if pairs is None else pairs
    if not pairs:
        return found
    moved = world.World()
    for rule in found.rules.values():
        responses = [
            world.Response(
                stdout=str(_new(response.stdout, pairs)),
                stderr=str(_new(response.stderr, pairs)),
                status=response.status,
                create=list(_new(response.create, pairs)),  # type: ignore[call-overload]
                remove=list(_new(response.remove, pairs)),  # type: ignore[call-overload]
            )
            for response in rule.responses
        ]
        argv = tuple(str(word) for word in _new(rule.argv, pairs))  # type: ignore[attr-defined]
        cwd = None if rule.cwd is None else str(_new(rule.cwd, pairs))
        stdin = None if rule.stdin is None else str(_new(rule.stdin, pairs))
        each = world.Rule(rule.table, argv, rule.exact, cwd, stdin, responses)
        moved.rules[(each.table, each.key())] = each
    moved.http = {str(_new(key, pairs)): [(status, str(_new(body, pairs))) for status, body in responses]
                  for key, responses in found.http.items()}  # fmt: skip
    return moved
