"""The spark-llm command line."""

import argparse
import contextlib
import locale
import sys
from collections.abc import Callable, Sequence

from spark_llm import __version__
from spark_llm.errors import SparkLlmError, UsageError
from spark_llm.registry import Registry

PROG = "spark-llm"

Handler = Callable[[argparse.Namespace], int]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG, description="Install, serve, benchmark and clean up open-weight models on an NVIDIA DGX Spark."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    listing = commands.add_parser("list", help="models and the engines each one runs on")
    listing.set_defaults(handler=_list)
    return parser


def _list(_args: argparse.Namespace) -> int:
    # Reads only the packaged declarations: no Docker, no state folder, no settings.
    for line in Registry.load().list_lines():
        print(line)
    return 0


def _dispatch(args: argparse.Namespace) -> int:
    handler: Handler | None = getattr(args, "handler", None)
    if handler is None:
        raise UsageError(f"no command given (see {PROG} --help)")
    return handler(args)


def main(argv: Sequence[str] | None = None) -> int:
    """Run spark-llm and return its exit status."""
    # Sort names as bash sorts a glob's expansions: by the collation the environment names (ports.glob_sort_key).
    # Bash falls back to the C locale when that one is not installed, and so does this.
    with contextlib.suppress(locale.Error):
        locale.setlocale(locale.LC_COLLATE, "")
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # --help, --version and argparse's own usage errors (status 2)
        return exc.code if isinstance(exc.code, int) else 0
    try:
        return _dispatch(args)
    except SparkLlmError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
