"""A git checkout's head as the Bash script reads it, `$(git -C <folder> rev-parse HEAD ...)`: the one place the package
spells it (engine map S18; review of Task 20, N2; checkpoint 4, F4)."""

from pathlib import Path

from spark_llm.core.context import Ctx


def checkout_head(ctx: Ctx, folder: Path, *, show_stderr: bool = False) -> str:
    """The commit the checkout at `folder` is at: what `git -C <folder> rev-parse HEAD` printed whatever its status
    (nothing when the folder is no checkout), its trailing newlines dropped as `$(...)` drops them. Its stderr is
    dropped (`2>/dev/null`), or with `show_stderr` left on the terminal (st_install's check, spark-llm.sh 655).
    Callers: RecipeCheckout.head (vllm-flash's and vllm-myllmbox's recipe: vf_ref_ok 1090, vm_ref_ok 1177,
    write_active 1593, 1597), PolyStrata's run config (ps_head, 1580) and Strata's install check (655) and run config
    (strata_head, 1585), Cybench's setup, whose pin moves the checkout unless it is at the pinned commit (new: the
    oracle does not pin it; differences.toml, cybench-pinned-clone), and Aider's setup, whose checkout reads the head
    of Aider's clone and of the exercises' before and after it moves them to their pins, stderr shown
    (aider-polyglot.sh checkout, 67 and 71)."""
    argv = ["git", "-C", str(folder), "rev-parse", "HEAD"]
    return ctx.cmd.query(argv, show_stderr=show_stderr).stdout.rstrip("\n")
