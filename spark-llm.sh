#!/usr/bin/env bash
# spark-llm.sh - install, run, benchmark and clean up open-weight models on an NVIDIA DGX Spark, by the command line of
# the Bash tool this was until the spark-llm package replaced it: it reads the flags below exactly as that script did,
# then runs the package's command for them from this checkout with its locked dependencies (uv run --frozen), so a
# `git pull` takes effect without a reinstall. It needs uv: https://docs.astral.sh/uv/getting-started/installation/
#
# Models (see `--list`) run on the engines `--list` names for each, one model at a time, behind an OpenAI-compatible
# API on :8000 (bearer key required on every inference route; checked at each start). The README describes each engine.
#
# Interactive menu by default. Flags for scripting:
#   --list                                    models and the engines each one runs on
#   --install MODEL [--engine E]              download weights + the engine (image, image build, PolyStrata build, or a Strata,
#                                             TensorFold or veloGB10 release)
#   --start   MODEL [--engine E]              (re)start that model; E defaults to the model's first engine
#   --stop | --status
#   --speed [cases]                           tokens/s of the running model (prefill + decode), see `spark-llm speed --help`
#   --parity                                  greedy answers to fixed prompts, to compare two engines on one model
#   --cybench-setup                           clone + patch Cybench, pull its image
#   --cybench-run [N]                         Cybench (unguided, 15 iterations) on the running model
#   --cybench-summary <results-dir>           per-task table for a finished run
#   --cleanup [stop|containers|weights|all]
#   --yes (no confirmations) | --dry-run (print, change nothing) | -h
# Hugging Face auth (needed for gated repos): export HF_TOKEN=... or run `hf auth login` once.
#
# Each flag runs the spark-llm command of the same name, --yes and --dry-run before it: --list is `spark-llm list`,
# --install and --start `spark-llm install|start MODEL [--engine E]`, --stop, --status, --parity and --speed [cases]
# the same words, --cybench-setup, --cybench-run [N] and --cybench-summary DIR `spark-llm cybench setup | run N |
# summary DIR` (N is 10 unless given), --cleanup [LEVEL] `spark-llm cleanup [LEVEL]`, and no flag the menu.
# `spark-llm --help` describes them; the Bash tool itself is tests/oracle/spark-llm.sh.
set -euo pipefail

SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

die(){ printf 'error: %s\n' "$*" >&2; exit 1; }

# The old flags, read as the Bash tool's argument parser read them (tests/oracle/spark-llm.sh, its last lines): in any
# order; the last action wins, with the last value one took; an action's value is the next word unless that starts
# with --; --engine takes any next word, and goes with --install or --start only; -h prints the header above.
YES=0; DRY=0; ACTION=""; ARG1=""; ENGINE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --yes|-y) YES=1;; --dry-run) DRY=1;;
    --engine) [ $# -gt 1 ] || die "--engine needs a value"; ENGINE="$2"; shift;;
    --install|--start|--cybench-run|--cleanup|--cybench-summary|--speed) ACTION="$1"; if [ $# -gt 1 ] && [[ "$2" != --* ]]; then ARG1="$2"; shift; fi;;
    --stop|--status|--cybench-setup|--list|--parity) ACTION="$1";;
    -h|--help) sed -n '2,/^set -euo pipefail/p' "${BASH_SOURCE[0]}" | sed '$d'; exit 0;;
    *) die "unknown option $1";;
  esac; shift
done
case "$ACTION" in --install|--start) ;; *) [ -z "$ENGINE" ] || die "--engine goes with --install or --start only" ;; esac

# The package's command line: the global options first, then the command and its words as the Bash tool's dispatch
# passed them on. A value that starts with `-` (the old parser takes one) comes after `--`, and an engine that does as
# `--engine=E`, where argparse would read either as an option.
words=()
if [ "$YES" = 1 ]; then words+=(--yes); fi
if [ "$DRY" = 1 ]; then words+=(--dry-run); fi
value(){ if [[ "$1" == -* ]]; then words+=(-- "$1"); else words+=("$1"); fi; }
case "$ACTION" in
  "") ;;
  --list|--stop|--status|--parity) words+=("${ACTION#--}");;
  --install|--start)
    words+=("${ACTION#--}")
    engine=(); if [[ "$ENGINE" == -* ]]; then engine=("--engine=$ENGINE"); elif [ -n "$ENGINE" ]; then engine=(--engine "$ENGINE"); fi
    if [[ "$ARG1" == -* ]]; then words+=(${engine[@]+"${engine[@]}"} -- "$ARG1"); else words+=("$ARG1" ${engine[@]+"${engine[@]}"}); fi;;
  --speed) words+=(speed); if [ -n "$ARG1" ]; then value "$ARG1"; fi;;
  --cybench-setup) words+=(cybench setup);;
  --cybench-run) words+=(cybench run); value "${ARG1:-10}";;
  --cybench-summary) words+=(cybench summary); value "$ARG1";;
  --cleanup) words+=(cleanup); if [ -n "$ARG1" ]; then value "$ARG1"; fi;;
esac

command -v uv >/dev/null 2>&1 || { echo "spark-llm needs uv: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
# Not exec'd: uv never cedes its process to spark-llm, and when spark-llm dies of SIGINT (Ctrl-C), uv ends with status
# 130 instead. The wrapper then ends by SIGINT itself, as the Bash tool did, so a calling shell sees the same (a loop
# stops); any other status is passed on as it is. The terminal's SIGINT reaches this bash too, but bash only acts on it
# once uv has ended, and only if uv died of it, so uv and spark-llm finish their cleanup first.
status=0
uv run --frozen --project "$SCRIPT_DIR" spark-llm ${words[@]+"${words[@]}"} || status=$?
if [ "$status" = 130 ]; then trap - INT; kill -INT $$; fi
exit "$status"
