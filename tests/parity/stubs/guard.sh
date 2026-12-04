# shellcheck shell=bash
# The guard in front of a real tool that writes (rm, mv, cp, ln, mkdir, touch, chmod, tee, mktemp): sourced by a thin
# script that sets P_SIDE (the case folder) and P_TOOL (the real program). Every path the tool would write must be
# inside the case folder, written without `..`; otherwise nothing runs, the problem goes to $P_SIDE/errors (a harness
# error that fails the case) and the status is 126. For ln and cp only the last path is written (the others are read).

p_tool=${P_TOOL##*/}
p_paths=()
p_first=1
for p_a in "$@"; do
  case $p_a in -*) continue ;; esac
  if [ "$p_tool" = chmod ] && [ "$p_first" = 1 ]; then p_first=0; continue; fi   # the mode
  p_paths+=("$p_a")
done
if [ "$p_tool" = ln ] || [ "$p_tool" = cp ]; then
  if [ ${#p_paths[@]} -gt 0 ]; then p_paths=("${p_paths[-1]}"); fi
fi
if [ "$p_tool" = mktemp ]; then p_paths=("${TMPDIR:-/tmp}/x"); fi
for p_a in "${p_paths[@]}"; do
  if [[ $p_a != /* ]]; then p_a=$PWD/$p_a; fi
  case $p_a in
    */../*|*/..) ;;
    "$P_SIDE"/*|/dev/null) continue ;;
  esac
  printf 'harness: guard: %s would write %s, outside the case folder\n' "$p_tool" "$p_a" >> "$P_SIDE/errors"
  printf 'guard: %s refused: %s is outside the case folder\n' "$p_tool" "$p_a" >&2
  exit 126
done
exec "$P_TOOL" "$@"
