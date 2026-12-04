# shellcheck shell=bash
# The guard in front of a real tool that can write or run a program, sourced by a thin script that sets P_SIDE (the
# case folder) and P_TOOL (the real program). Both tools' programs reach these tools through PATH (bin/tools/), so the
# guard holds for the oracle and the package alike. It fails closed: what it does not know as safe is refused, the
# refusal goes to $P_SIDE/errors as a `harness:` line (which fails the case) and the status is 126; nothing runs.
#
#   rm mv cp ln mkdir touch chmod tee mktemp   every path the tool would write must be inside the case folder, written
#                                              without `..` (for ln and cp only the last path is written)
#   find   only reading forms: -delete, -exec, -execdir, -ok, -okdir, -fprint, -fprint0, -fprintf, -fls (and any
#          other option it does not know) are refused
#   sort   only reading options: -o/--output, -T, --compress-program (and any other it does not know) are refused
#   sed    only -n -e -E -r -z -s -u (long forms too); -i/--in-place, -f and the rest are refused; it runs with
#          --sandbox, so a w, W, r or e command in its script is refused by sed itself, which is made a harness error
#   awk    only -F and -v; -f and the rest are refused; it runs as gawk --sandbox (no system(), no pipes, no
#          redirections), and a sandbox refusal is made a harness error

p_tool=${P_TOOL##*/}

p_refuse(){
  printf 'harness: guard: %s\n' "$1" >> "$P_SIDE/errors"
  printf 'guard: %s refused: %s\n' "$p_tool" "$1" >&2
  exit 126
}

p_options(){   # $1 options taking a value, $2 options without one (space-padded lists); then the tool's arguments:
  local with=$1 without=$2 a skip=0   # any other argument starting with `-` (but `-` itself) is refused
  shift 2
  for a in "$@"; do
    if [ "$skip" = 1 ]; then skip=0; continue; fi
    if [[ $with == *" $a "* ]]; then skip=1; continue; fi
    if [[ $without == *" $a "* ]]; then continue; fi
    if [[ ${#a} -gt 2 && $a != --* && $with == *" ${a:0:2} "* ]]; then continue; fi   # -k1,1, -es/x/y/
    case $a in
      -) ;;
      --*=*) [[ $with == *" ${a%%=*} "* ]] || p_refuse "$p_tool $a can write or run a program, or is not known to be safe" ;;
      -*) p_refuse "$p_tool $a can write or run a program, or is not known to be safe" ;;
    esac
  done
}

p_sandboxed(){   # run the tool in its sandbox mode; a sandbox refusal is a harness error. stderr comes after stdout.
  local err status
  { err=$("$P_TOOL" --sandbox "$@" 2>&1 >&3 3>&-); status=$?; } 3>&1
  if [[ $err == *"sandbox mode"* ]]; then
    printf 'harness: guard: %s tried what its sandbox refuses: %s\n' "$p_tool" "${err%%$'\n'*}" >> "$P_SIDE/errors"
  fi
  if [ -n "$err" ]; then printf '%s\n' "$err" >&2; fi
  exit "$status"
}

case $p_tool in
  find)
    p_options " -name -iname -path -ipath -wholename -iwholename -regex -iregex -regextype -type -xtype -maxdepth \
-mindepth -newer -size -mtime -mmin -atime -amin -ctime -cmin -perm -user -group -uid -gid -links -inum -samefile \
-lname -ilname -printf " " -H -L -P -print -print0 -ls -quit -prune -o -or -a -and -not -empty -follow -xdev -mount \
-true -false -readable -writable -executable -depth -nouser -nogroup " "$@"
    exec "$P_TOOL" "$@" ;;
  sort)
    p_options " -k -t --key --field-separator " " -u -r -n -z -V -h -f -b -s -g -M -d -c -C --unique --reverse \
--numeric-sort --general-numeric-sort --version-sort --human-numeric-sort --month-sort --ignore-case \
--ignore-leading-blanks --dictionary-order --stable --zero-terminated --check -- " "$@"
    exec "$P_TOOL" "$@" ;;
  sed)
    p_options " -e --expression " " -n -E -r -z -s -u --quiet --silent --regexp-extended --null-data --separate \
--unbuffered --posix -- " "$@"
    p_sandboxed "$@" ;;
  awk|gawk)
    p_skip=0
    for p_a in "$@"; do   # the options come first; from the program on, its operands may start with anything
      if [ "$p_skip" = 1 ]; then p_skip=0; continue; fi
      case $p_a in
        -F|-v|--field-separator|--assign) p_skip=1 ;;
        -F?*|-v?*|--field-separator=*|--assign=*) ;;
        --) break ;;
        -*) p_refuse "awk $p_a can write or run a program, or is not known to be safe" ;;
        *) break ;;
      esac
    done
    p_sandboxed "$@" ;;
esac

# the writing tools: every path they would write must be inside the case folder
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
  p_refuse "$p_tool would write $p_a, outside the case folder"
done
exec "$P_TOOL" "$@"
