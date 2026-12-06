#!/usr/bin/env bash
# aider-polyglot.sh - Aider's Polyglot coding benchmark (225 Exercism exercises in C++, Go, Java, JavaScript, Python and
# Rust) against the model spark-llm.sh is serving. The model edits the exercise's files from its instructions, the tests
# run, and on a failure it sees the test output and gets a second try: an agentic edit-test loop, scored as
# pass_rate_1 / pass_rate_2 on the same scale as Aider's public leaderboard.
#
#   aider-polyglot.sh --setup                 clone Aider and the exercises at their pinned commits, build the benchmark image
#   aider-polyglot.sh --run [N]               run on the active model: all 225 exercises, or N of them (Aider picks them at random)
#   aider-polyglot.sh --toolchains            run every language's tests once without a model (the image works on this CPU)
#   aider-polyglot.sh --stats [DIR]           Aider's report of a run (default: the latest one)
#
# A run continues where it stopped: --run picks up the latest unfinished run of the active model and engine, and Aider
# skips every exercise that already has a result. AIDER_NEW=1 starts a fresh one instead.
#
# This is a wrapper: it reads those flags exactly as the Bash script did, then runs `spark-llm aider setup | run [N] |
# toolchains | stats [DIR]` from this checkout with its locked dependencies (uv run --frozen), so a `git pull` takes
# effect without a reinstall. It needs uv: https://docs.astral.sh/uv/getting-started/installation/
# The settings are the environment variables the Bash script read (AIDER_SUBSET, AIDER_EFFORT and the others the
# README lists); AIDER_SUBSET=aider-subset-60.txt finds the fixed 60-exercise set in the package. The Bash script
# itself is tests/oracle/aider-polyglot.sh.
set -euo pipefail

SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# The old flags, read as the Bash script's `case "${1:-}"` read them: the first word is the action, the second its
# value, any other word unread; anything else prints lines 2-13 above and exits 1. A value that starts with `-` comes
# after `--` in the package's command line, where argparse would read it as an option.
words=(aider)
value(){ if [ -z "$1" ]; then return; elif [[ "$1" == -* ]]; then words+=(-- "$1"); else words+=("$1"); fi; }
case "${1:-}" in
  --setup) words+=(setup) ;;
  --run) words+=(run); value "${2:-}" ;;
  --toolchains) words+=(toolchains) ;;
  --stats) words+=(stats); value "${2:-}" ;;
  *) sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac

command -v uv >/dev/null 2>&1 || { echo "spark-llm needs uv: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
# Not exec'd: uv never cedes its process to spark-llm, and when spark-llm dies of SIGINT (Ctrl-C), uv ends with status
# 130 instead. The wrapper then ends by SIGINT itself, as the Bash tool did, so a calling shell sees the same (a loop
# stops); any other status is passed on as it is. The terminal's SIGINT reaches this bash too, but bash only acts on it
# once uv has ended, and only if uv died of it, so uv and spark-llm finish their cleanup first.
status=0
uv run --frozen --project "$SCRIPT_DIR" spark-llm "${words[@]}" || status=$?
if [ "$status" = 130 ]; then trap - INT; kill -INT $$; fi
exit "$status"
