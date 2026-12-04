# shellcheck shell=bash
# ask_into DIR MODE ARGV...: run ARGV as step A runs a query and write its answer into DIR (stdout, stderr, status),
# as MODE says (tests/parity/capture/plan.py). Sourced by record_spark.sh and stub_fidelity.sh, so both ask alike:
# stdin from /dev/null, at most 60 seconds (timeout), and git with GIT_OPTIONAL_LOCKS=0 and core.fsmonitor off, so
# `git status` neither writes the index nor starts a monitor.
ask_into(){
  local d=$1 mode=$2 status all w l
  shift 2
  local -a run=(timeout 60)
  if [ "$1" = git ]; then
    run=(env GIT_OPTIONAL_LOCKS=0 GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.fsmonitor GIT_CONFIG_VALUE_0=false timeout 60)
  fi
  case $mode in
    status)
      "${run[@]}" "$@" < /dev/null > /dev/null 2>&1; status=$?
      : > "$d/stdout"; : > "$d/stderr" ;;
    keep)
      "${run[@]}" "$@" < /dev/null > "$d/stdout" 2> "$d/stderr"; status=$? ;;
    envlines)
      "${run[@]}" "$@" < /dev/null 2> /dev/null |
        while IFS= read -r l; do case $l in PATH=*|PYTHONPATH=*|LD_LIBRARY_PATH=*) printf '%s\n' "$l" ;; esac; done \
        > "$d/stdout"
      status=${PIPESTATUS[0]}; : > "$d/stderr" ;;
    firstword)
      all=$("${run[@]}" "$@" < /dev/null 2> /dev/null); status=$?
      read -r w _ <<<"$all"
      if [ -n "$w" ]; then printf '%s\n' "$w" > "$d/stdout"; else : > "$d/stdout"; fi
      : > "$d/stderr" ;;
    *) printf 'ask_into: unknown mode %s\n' "$mode" >&2; return 2 ;;
  esac
  printf '%s\n' "$status" > "$d/status"
}
