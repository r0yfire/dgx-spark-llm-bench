#!/bin/bash
# bash_runner.sh <case folder> <function> [args...]: run one function of the Bash oracle (tests/oracle/spark-llm.sh)
# with dry run OFF (unless the case asks for it), on a scenario harness.py has materialized in <case folder>; or, for
# tests/oracle/aider-polyglot.sh (runner.conf's PARITY_MODE=script), the whole script with its own arguments.
#
# It sources the oracle up to its argument parser (the constants and every function, none run), overrides what must
# not reach the machine, and calls the function. The environment, PATH (the stubs, then the allowed tools), the working
# folder and the standard streams are set by harness.py; nothing here is exported, so the oracle's programs see exactly
# the case's environment. (Bash pattern tests on the 120 KB script took 1.5 s a run: the cutting is done in Python.)
#
# Overrides (each the smallest that keeps the machine out of the run):
#   native_launch              recorded (helpers.py launch: the environment the server would get, printed by the
#                              real `env -0` after the oracle's own scrub_env), and a dummy process stands in for
#                              the server: its command line holds the launched argv, so native_pid's /proc check
#                              finds the oracle's marker. A failure of the recorder is a harness error
#   command_not_found_handle   an unlisted command is a harness error, never a fall-through to the machine
#   one line of ps_install     `nvcc=/usr/local/cuda/bin/nvcc` reads the machine outside the state folder: harness.py
#                              writes the definitions with <case folder>/machine/usr/local/cuda/bin/nvcc there instead
#                              (a scenario fact, kit machine-cuda), which the harness normalizes back to /usr/local
#   SCRIPT_DIR, $0             the oracle's own folder and path (the sourced copy would name the case folder), so
#                              auth-proxy.py and speedtest.py are found beside the oracle
#   SELF                       the harness's wrapper (<case folder>/oracle-self.sh): the menu runs each action as a new
#                              run of the script, `"$BASH" "$SELF" [--yes] [--dry-run] ARGS...` (spark-llm.sh 1859-1862),
#                              and the wrapper runs it here, as parity_cli, with every override of the case's own run
#   SECONDS and sleep          the oracle's clock: SECONDS is unset (so it no longer counts real time) and starts at
#                              0, and `sleep` becomes a function that calls the sleep stub (recorded, returns at once)
#                              and adds its seconds to SECONDS. Waits and elapsed times are then as deterministic as
#                              the package's clock (package_runner.WorldClock), which a sleep also advances
# With PARITY_XTRACE set (a case's `xtrace`), the oracle runs under `set -x` into that file, from its first line on
# (tests/parity/test_capture.py reads the paths it names); nothing else changes.
set -u
umask 022
PARITY_SIDE=$1
shift
. "$PARITY_SIDE/runner.conf"   # PARITY_MODE, PARITY_ORACLE, PARITY_ORACLE_DIR, PARITY_DEFS, PARITY_ARGS, PARITY_SELF,
                               # PARITY_DRY, PARITY_YES, PARITY_PY, PARITY_HELPERS, PARITY_ENV_BIN
PARITY_MACHINE=$PARITY_SIDE/machine

unset SECONDS
SECONDS=0
sleep(){ command sleep "$@"; SECONDS=$((SECONDS + ${1%%.*})); }
command_not_found_handle(){
  printf 'harness: command not found: %s\n' "$1" >> "$PARITY_SIDE/errors"
  printf 'bash: %s: command not found\n' "$1" >&2
  return 127
}
BASH_ARGV0=$PARITY_ORACLE
parity_xtrace(){ if [ -n "${PARITY_XTRACE:-}" ]; then exec {PARITY_XFD}>>"$PARITY_XTRACE"; BASH_XTRACEFD=$PARITY_XFD; set -x; fi; }

if [ "$PARITY_MODE" = script ]; then   # aider-polyglot.sh: the whole script, with its own argument parser
  parity_xtrace
  . "$PARITY_ORACLE" "$@"
  exit
fi

# spark-llm.sh: its definitions up to its argument parser, with the one rewritten line (harness.oracle_definitions),
# sourced so they run exactly as the script runs them; then the function.
. "$PARITY_DEFS"
SCRIPT_DIR=$PARITY_ORACLE_DIR
SELF=$PARITY_SELF
DRY=$PARITY_DRY
YES=$PARITY_YES

# A new run of the script with its own arguments (what the oracle's `self` starts, through SELF): its argument parser
# (harness.oracle_arguments) after the same definitions and overrides. YES and DRY start as the definitions leave them
# (0), so the run's own arguments set them, never the case's mode.
parity_cli(){ YES=0; DRY=0; . "$PARITY_ARGS" "$@"; }

native_launch(){   # parity: $1 pid file, $2 log, $3.. command (see the header)
  local pidf=$1 log=$2; shift 2
  rm -f "$pidf"
  # After the oracle's own scrub_env, the real `env -0` prints what this shell hands a program it runs: the server's
  # environment. The recorder reads it from there, never from its own (CPython adds LC_CTYPE under the C locale).
  ( scrub_env
    "$PARITY_ENV_BIN" -0 | "$PARITY_PY" -I "$PARITY_HELPERS" launch "$PARITY_SIDE" "$pidf" "$log" -- "$@" ) ||
    { printf 'harness: the launch recorder failed for %s\n' "$1" >> "$PARITY_SIDE/errors"; return 1; }
}

parity_xtrace
if [ "$1" = eval ]; then shift; eval "$1"; else "$@"; fi
