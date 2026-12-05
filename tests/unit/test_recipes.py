"""core.recipes: a recipe's checkout at a pinned commit and the white-space refusal of the recipe scripts (engine map
S10, S11; spark-llm.sh vf_ref_ok 1090, vf_install 1107-1112, vm_ref_ok 1177, vm_install 1182-1187, missing_for 1339
and 1346, vf_start 1146, vm_start 1225, write_active 1593 and 1597), checked against the oracle's own lines."""

from pathlib import Path

import pytest

from spark_llm.core.recipes import RecipeCheckout, refuse_whitespace
from spark_llm.errors import SparkLlmError
from tests.unit.machine import HOME, Machine, machine
from tests.unit.oracle_shell import oracle_calls
from tests.unit.test_allowlists import oracle_function

REPO = "https://github.com/example/recipe.git"
REF = "0123456789abcdef0123456789abcdef01234567"
FOLDER = HOME / "recipe"
REV_PARSE = ["git", "-C", str(FOLDER), "rev-parse", "HEAD"]


def checkout(*, dry_run: bool = False, git: bool = True) -> tuple[RecipeCheckout, Machine]:
    m = machine(dry_run=dry_run, which={"git": "/usr/bin/git"} if git else {})
    found = RecipeCheckout(m.ctx, owner="blazux", name="qwen3.8-Flash-DGX recipe", repo=REPO, ref=REF, folder=FOLDER)
    return found, m


def test_the_oracles_two_checkouts_are_the_same_steps() -> None:
    # S11: vf_install and vm_install fetch their recipe with the same four steps, only the names differ; and the two
    # ref checks are the same query. What RecipeCheckout does is read off these lines.
    for function, folder in (("vf_install", '"$VF_DIR'), ("vm_install", '"$VM_DIR/recipe')):
        text = oracle_function(function)
        assert f'[ -d {folder}/.git" ] || run git clone -q ' in text
        assert f'run git -C {folder}" fetch -q origin' in text
        assert f'run git -C {folder}" -c advice.detachedHead=false checkout -q --force ' in text
        assert "need git" in text
    assert oracle_function("vf_ref_ok").endswith('[ "$(git -C "$VF_DIR" rev-parse HEAD 2>/dev/null)" = "$VF_REF" ]; }')


@pytest.mark.parametrize(
    ("stdout", "returncode", "head"),
    [(f"{REF}\n", 0, REF), ("", 128, ""), ("abc\n\n", 0, "abc")],
    ids=["at-ref", "no-checkout", "other"],
)
def test_head_is_what_rev_parse_prints(stdout: str, returncode: int, head: str) -> None:
    # $(git -C <folder> rev-parse HEAD 2>/dev/null): its stdout without the trailing newlines, whatever its status
    recipe, m = checkout()
    m.commands.answer(REV_PARSE, stdout, stderr="fatal: not a git repository\n", returncode=returncode)
    m.commands.answer(REV_PARSE, stdout, returncode=returncode)

    assert recipe.head() == head
    assert recipe.at_ref() == (head == REF)
    assert m.console.lines == []


def test_missing_names_the_recipe_its_ref_and_folder() -> None:
    recipe, m = checkout()
    m.commands.answer(REV_PARSE, f"{REF}\n")
    m.commands.answer(REV_PARSE, "")

    assert recipe.missing() == []
    assert recipe.missing() == [f"blazux's recipe at {REF} ({FOLDER})"]


@pytest.mark.parametrize("dry_run", [False, True], ids=["real", "dry"])
@pytest.mark.parametrize("cloned", [True, False], ids=["cloned", "fresh"])
def test_ensure_fetches_and_checks_out_unless_at_ref(cloned: bool, dry_run: bool) -> None:
    recipe, m = checkout(dry_run=dry_run)
    if cloned:
        m.files.add_dir(FOLDER / ".git")
    m.commands.answer(REV_PARSE, "fedcba\n")

    recipe.ensure()

    clone = [] if cloned else [f"+ git clone -q {REPO} {FOLDER}"]
    steps = [*clone, f"+ git -C {FOLDER} fetch -q origin",
             f"+ git -C {FOLDER} -c advice.detachedHead=false checkout -q --force {REF}"]  # fmt: skip
    assert m.console.texts("say") == [f"Fetching blazux's qwen3.8-Flash-DGX recipe at {REF}"]
    if dry_run:
        assert m.console.texts("info") == steps
    else:
        assert [" ".join(call.argv) for call in m.commands.runs] == [step.removeprefix("+ ") for step in steps]


def test_ensure_at_ref_says_so_and_runs_nothing() -> None:
    recipe, m = checkout()
    m.commands.answer(REV_PARSE, f"{REF}\n")

    recipe.ensure()

    assert m.console.texts("say") == [f"blazux's recipe already at {REF}"]
    assert m.commands.runs == []


def test_ensure_needs_git_first() -> None:
    recipe, m = checkout(git=False)

    with pytest.raises(SparkLlmError, match=r"^missing: git$"):
        recipe.ensure()
    assert m.commands.queries == []


def test_run_config_is_write_actives_recipe_keys() -> None:
    recipe, m = checkout()
    m.commands.answer(REV_PARSE, "fedcba\n")

    assert recipe.run_config() == {"recipe": REPO, "recipe_ref": REF, "recipe_head": "fedcba"}


@pytest.mark.parametrize(
    "text", ["/srv/spark-llm/models/x", "/srv/spark llm", "/srv/a\tb", "/srv/a\nb", "/srv/a\x0bb", "/srv/a\x0cb",
             "/srv/a\rb", "/srv/a_b", "/srv/a\xa0b"],
    ids=["plain", "space", "tab", "newline", "vt", "ff", "cr", "underscore", "nbsp"],
)  # fmt: skip
def test_refuse_whitespace_is_the_oracles_space_test(text: str) -> None:
    # vf_start 1146: [[ "$BASE$(mdir ...)" != *[[:space:]]* ]] || die "..."; vm_start 1225 the same on $BASE
    [(status, _)] = oracle_calls(['[[ "$T" != *[[:space:]]* ]]'], {"T": text})
    message = "vllm-flash: SPARK_LLM_HOME must not contain whitespace (serve.sh splits its Docker flags on it)"

    if status == 0:
        refuse_whitespace(text, message)
    else:
        with pytest.raises(SparkLlmError) as raised:
            refuse_whitespace(text, message)
        assert str(raised.value) == message
    assert oracle_function("vf_start").count("*[[:space:]]*") == 1
    assert oracle_function("vm_start").count("*[[:space:]]*") == 1


def test_the_kits_checkout_has_its_own_names() -> None:
    # vm_install and missing_for 1346: the same steps, with myllmbox's names and folder
    m = machine(which={"git": "/usr/bin/git"})
    recipe = RecipeCheckout(m.ctx, owner="myllmbox", name="qwen38-flash-next-recipe", repo=REPO, ref=REF,
                            folder=HOME / "myllmbox" / "recipe")  # fmt: skip
    m.commands.answer(["git", "-C", str(HOME / "myllmbox" / "recipe"), "rev-parse", "HEAD"], "")

    assert recipe.missing() == [f"myllmbox's recipe at {REF} ({HOME}/myllmbox/recipe)"]
    assert Path(recipe.folder) == HOME / "myllmbox" / "recipe"
