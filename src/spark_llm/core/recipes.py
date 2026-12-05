"""The recipes the vLLM engines run as published (engine map S10, S11): a recipe's git checkout at a pinned commit
(blazux's for vllm-flash, myllmbox's kit for vllm-myllmbox: spark-llm.sh vf_ref_ok 1090 and vm_ref_ok 1177, the fetch in
vf_install 1107-1112 and vm_install 1182-1187, missing_for 1339 and 1346, write_active 1593 and 1597), and the refusal
of a state folder whose path holds white space, on which the recipe's start script would split its Docker flags
(vf_start 1146, vm_start 1225). The environment such a script gets is allowlists.recipe_env.

Core holds no recipe's value: the owner, the names, the repository, the commit and the folder are parameters, which
each engine passes for its own recipe, some from its declaration and some as constants of its own."""

import re
from pathlib import Path

from spark_llm.core.context import Ctx
from spark_llm.core.downloads import Downloads
from spark_llm.errors import SparkLlmError

# Bash's [[:space:]] as the oracle's tests read it: space, tab, newline, vertical tab, form feed, carriage return.
_WHITE_SPACE = re.compile(r"[ \t\n\v\f\r]")


def refuse_whitespace(text: str, message: str) -> None:
    """`[[ "<text>" != *[[:space:]]* ]] || die "<message>"`: fail with `message` when `text` (the state folder, and the
    model folder for vllm-flash) holds white space."""
    if _WHITE_SPACE.search(text):
        raise SparkLlmError(message)


class RecipeCheckout:
    """`owner`'s recipe `name` (as the Fetching line names it: `qwen3.8-Flash-DGX recipe`), cloned from `repo` into
    `folder` and checked out at commit `ref`."""

    def __init__(self, ctx: Ctx, *, owner: str, name: str, repo: str, ref: str, folder: Path) -> None:
        self._ctx = ctx
        self.owner = owner
        self.name = name
        self.repo = repo
        self.ref = ref
        self.folder = folder

    def head(self) -> str:
        """The commit the checkout is at: `$(git -C <folder> rev-parse HEAD 2>/dev/null)`, what it printed whatever its
        status (nothing when the folder is no checkout), trailing newlines dropped."""
        argv = ["git", "-C", str(self.folder), "rev-parse", "HEAD"]
        return self._ctx.cmd.query(argv).stdout.rstrip("\n")

    def at_ref(self) -> bool:
        """vf_ref_ok, vm_ref_ok: the checkout is at the pinned commit."""
        return self.head() == self.ref

    def ensure(self) -> None:
        """The install's checkout: git must be there (`need git`); then `<owner>'s recipe already at <ref>`, or say
        `Fetching <owner>'s <name> at <ref>`, `run git clone -q` when there is no `<folder>/.git` folder yet, `run git
        -C <folder> fetch -q origin` and `run git -C <folder> -c advice.detachedHead=false checkout -q --force <ref>`
        (under --dry-run only their `+ ` lines)."""
        ctx, folder = self._ctx, str(self.folder)
        Downloads(ctx).need("git")
        if self.at_ref():
            ctx.console.say(f"{self.owner}'s recipe already at {self.ref}")
            return
        ctx.console.say(f"Fetching {self.owner}'s {self.name} at {self.ref}")
        if not ctx.files.is_dir(self.folder / ".git"):
            ctx.cmd.run(["git", "clone", "-q", self.repo, folder])
        ctx.cmd.run(["git", "-C", folder, "fetch", "-q", "origin"])
        ctx.cmd.run(["git", "-C", folder, "-c", "advice.detachedHead=false", "checkout", "-q", "--force", self.ref])

    def missing(self) -> list[str]:
        """missing_for's item: `<owner>'s recipe at <ref> (<folder>)` unless the checkout is at the commit."""
        return [] if self.at_ref() else [f"{self.owner}'s recipe at {self.ref} ({self.folder})"]

    def run_config(self) -> dict[str, str]:
        """write_active's recipe keys: the repository, the pinned commit and the commit the checkout is at
        (`$(git -C <folder> rev-parse HEAD 2>/dev/null || true)`)."""
        return {"recipe": self.repo, "recipe_ref": self.ref, "recipe_head": self.head()}
