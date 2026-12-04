#!/bin/bash
# record_spark.sh PLAN OUT: step A of recording the Spark as a parity scenario (tests/parity/README.md, "The recorded
# scenario"). It only reads the machine: no oracle code, nothing started, stopped, written or removed outside OUT.
#
#   PLAN  plan.tsv (tests/parity/capture/plan.py writes it): the paths to read, the files whose bytes to read, the
#         tools to look up, the environment variables to record and the read-only queries to ask, with their argv
#   OUT   an empty folder of the caller's (mktemp -d), where everything recorded is written
#
# What it does, and nothing else:
#   - lists the plan's paths with `find ... -printf` (lstat: type, the type a link leads to, size, mtime, mode, link
#     target); a path that does not exist is recorded as absent; a folder of a `tree` entry is listed whole; a `tree`
#     or `tree1` root that is a link is recorded as the link, and what is under it is listed through it (find -H);
#     links inside are listed, never followed
#   - reads, with `head -c`, the bytes of the listed regular files the plan's `content` patterns name, at most
#     CONTENT_LIMIT bytes each, never one a `secret` pattern names (the key file, any .env, Hugging Face tokens)
#   - `command -v` (a builtin) for the tools `need` checks; the values of the plan's environment variables (for an
#     `envset` name only whether it is set)
#   - runs the plan's queries (ask.sh: under `timeout 60`, stdin from /dev/null, git ones with GIT_OPTIONAL_LOCKS=0
#     and core.fsmonitor off, so `git status` writes no index) and records their answers as the plan's mode says
#
# OUT, as writer.py reads it (fields NUL-terminated):
#   format          "spark-llm recording 1"
#   plan.tsv        the plan it ran with
#   meta            NAME VALUE pairs: home, base, hf_home, machine, recorded_at, host (first word of hostname -I), and
#                   the plan's `meta` answers (host_name: `hostname`, which the writer refuses to find, never writes)
#   env             NAME VALUE pairs (envset: VALUE is "set")
#   tools           NAME PATH pairs, for the tools found
#   entries         per listed path: path, %y, %Y, size, mtime, mode, link target (find -printf)
#   absent          the plan's stat paths and tree roots that do not exist
#   globs           per glob: the pattern, the number of matches
#   contents.index  N PATH pairs; contents/N holds that file's bytes
#   queries/N/      argv (NUL-terminated words), mode, stdout, stderr, status
#
# Environment: RECORD_MACHINE (default empty) is put before machine paths ({MACHINE}); a test points it at a folder.
set -u
umask 077
HERE=${BASH_SOURCE[0]%/*}; [ "$HERE" != "${BASH_SOURCE[0]}" ] || HERE=.
# shellcheck source=tests/parity/capture/ask.sh
. "$HERE/ask.sh"

[ $# -eq 2 ] || { echo "usage: record_spark.sh PLAN OUT" >&2; exit 2; }
PLAN=$1 OUT=$2
[ -f "$PLAN" ] || { echo "record_spark.sh: no plan $PLAN" >&2; exit 2; }
[ -d "$OUT" ] && [ -z "$(find "$OUT" -mindepth 1 -print -quit)" ] || {
  echo "record_spark.sh: $OUT must be an empty folder" >&2; exit 2; }
CONTENT_LIMIT=65536

BASE=${SPARK_LLM_HOME:-$HOME/spark-llm}
HFH=${HF_HOME:-$HOME/.cache/huggingface}
MACHINE=${RECORD_MACHINE:-}

resolve(){   # $1 text -> R: the placeholders replaced
  R=$1
  R=${R//\{BASE\}/$BASE}; R=${R//\{HF_HOME\}/$HFH}; R=${R//\{HOME\}/$HOME}; R=${R//\{MACHINE\}/$MACHINE}
}
pair(){ printf '%s\0%s\0' "$1" "$2"; }
FIELDS='%p\0%y\0%Y\0%s\0%T@\0%m\0%l\0'

# ---------------------------------------------------------------- the plan
declare -a P_KIND=() P_PATH=() CONTENT=() SECRET=() TOOLS=() ENVS=() ENVSET=() Q_LINES=() M_LINES=()
while IFS= read -r line || [ -n "$line" ]; do
  case $line in ''|'#'*) continue ;; esac
  IFS=$'\t' read -r -a f <<<"$line"
  case ${f[0]} in
    path) resolve "${f[2]}"; P_KIND+=("${f[1]}"); P_PATH+=("$R") ;;
    content) resolve "${f[1]}"; CONTENT+=("$R") ;;
    secret) resolve "${f[1]}"; SECRET+=("$R") ;;
    tool) TOOLS+=("${f[1]}") ;;
    env) ENVS+=("${f[1]}") ;;
    envset) ENVSET+=("${f[1]}") ;;
    query|eachname) Q_LINES+=("$line") ;;
    meta) M_LINES+=("$line") ;;
    *) echo "record_spark.sh: not a plan line: $line" >&2; exit 2 ;;
  esac
done < "$PLAN"

printf 'spark-llm recording 1\n' > "$OUT/format"
printf '%s\n' "$(<"$PLAN")" > "$OUT/plan.tsv"   # the plan it ran with (the writer reads its secret patterns)

# ---------------------------------------------------------------- the environment and the tools
{ for n in "${ENVS[@]}"; do if [ -n "${!n+x}" ]; then pair "$n" "${!n}"; fi; done
  for n in "${ENVSET[@]}"; do if [ -n "${!n+x}" ]; then pair "$n" set; fi; done; } > "$OUT/env"
{ for n in "${TOOLS[@]}"; do if p=$(command -v "$n" 2>/dev/null); then pair "$n" "$p"; fi; done; } > "$OUT/tools"

# ---------------------------------------------------------------- the paths
: > "$OUT/entries"; : > "$OUT/absent"; : > "$OUT/globs"
for i in "${!P_PATH[@]}"; do
  p=${P_PATH[i]}
  case ${P_KIND[i]} in
    stat|tree|tree1)
      if [ ! -e "$p" ] && [ ! -L "$p" ]; then printf '%s\0' "$p" >> "$OUT/absent"; continue; fi
      find "$p" -maxdepth 0 -printf "$FIELDS" >> "$OUT/entries"   # the path itself, as it is (a link: the link)
      if [ "${P_KIND[i]}" != stat ] && [ -d "$p" ]; then   # what is under a folder, through it when it is a link (-H)
        case ${P_KIND[i]} in
          tree) find -H "$p" -mindepth 1 -printf "$FIELDS" ;;
          tree1) find -H "$p" -mindepth 1 -maxdepth 1 -printf "$FIELDS" ;;
        esac >> "$OUT/entries"
      fi ;;
    glob)
      shopt -s nullglob dotglob
      IFS=   # the pattern is expanded as a glob, never split
      # shellcheck disable=SC2206   # the pattern is meant to be expanded
      hits=($p)
      unset IFS
      shopt -u nullglob dotglob
      pair "$p" "${#hits[@]}" >> "$OUT/globs"
      if [ ${#hits[@]} -gt 0 ]; then find "${hits[@]}" -maxdepth 0 -printf "$FIELDS" >> "$OUT/entries"; fi ;;
  esac
done

# ---------------------------------------------------------------- the bytes of the small text files the plan names
mkdir "$OUT/contents"
: > "$OUT/contents.index"
n=0
declare -A seen=()
while IFS= read -r -d '' path && IFS= read -r -d '' y && IFS= read -r -d '' _ && IFS= read -r -d '' size &&
      IFS= read -r -d '' _ && IFS= read -r -d '' _ && IFS= read -r -d '' _; do
  [ "$y" = f ] && [ "$size" -le "$CONTENT_LIMIT" ] && [ -z "${seen[$path]+x}" ] || continue
  want=0
  for c in "${CONTENT[@]}"; do if [[ $path == $c ]]; then want=1; break; fi; done
  for s in "${SECRET[@]}"; do if [[ $path == $s ]]; then want=0; break; fi; done
  [ "$want" = 1 ] || continue
  seen[$path]=1
  n=$((n + 1))
  head -c "$CONTENT_LIMIT" -- "$path" > "$OUT/contents/$n" 2>/dev/null || { rm -f "$OUT/contents/$n"; continue; }
  pair "$n" "$path" >> "$OUT/contents.index"
done < "$OUT/entries"

# ---------------------------------------------------------------- the queries
mkdir "$OUT/queries"
q=0
ask(){   # $1 mode, then the argv: run it, record its answer in queries/<q>
  local d
  q=$((q + 1)); d=$OUT/queries/$q; mkdir "$d"
  printf '%s\0' "${@:2}" > "$d/argv"
  printf '%s\n' "$1" > "$d/mode"
  ask_into "$d" "$@"
}
names_answer="" host=""
for line in "${Q_LINES[@]}"; do
  IFS=$'\t' read -r -a f <<<"$line"
  kind=${f[0]} mode=${f[1]}
  argv=()
  for a in "${f[@]:2}"; do resolve "$a"; argv+=("$R"); done
  if [ "$kind" = eachname ]; then
    while IFS= read -r name; do
      [ -n "$name" ] || continue
      words=()
      for a in "${argv[@]}"; do words+=("${a//\{NAME\}/$name}"); done
      ask "$mode" "${words[@]}"
    done <<<"$names_answer"
    continue
  fi
  ask "$mode" "${argv[@]}"
  case "${argv[*]}" in
    "docker ps -a --format {{.Names}}") names_answer=$(<"$OUT/queries/$q/stdout") ;;
    "hostname -I") host=$(<"$OUT/queries/$q/stdout") ;;
  esac
done

# ---------------------------------------------------------------- what the writer needs to normalize
{ pair home "$HOME"; pair base "$BASE"; pair hf_home "$HFH"; pair machine "$MACHINE"
  pair recorded_at "$(date -u +%Y-%m-%dT%H:%M:%SZ)"; pair host "${host%$'\n'}"; } > "$OUT/meta"
for line in "${M_LINES[@]}"; do   # for the writer's check only (the host name): the first line of the answer
  IFS=$'\t' read -r -a f <<<"$line"
  value=$(timeout 60 "${f[@]:2}" < /dev/null 2> /dev/null) || value=""
  pair "${f[1]}" "${value%%$'\n'*}" >> "$OUT/meta"
done
echo "record_spark.sh: recorded the plan's paths and $q queries into $OUT"
