# shellcheck shell=bash
# The guard in front of a real tool that can write or run a program, sourced by a thin script that sets P_SIDE (the
# case folder), P_TOOL (the real program) and P_READLINK (the real readlink). Both tools' programs reach these tools
# through PATH (bin/tools/), so the guard holds for the oracle and the package alike. It fails closed: every option a
# tool takes must be on its allow-list (any other dash word is refused), and every path a writer writes must be inside
# the case folder twice over: as written (no `..`) and physically, once every link on the way is followed (readlink
# -m), so a link made inside the case folder that points out cannot carry a write out. A refusal goes to
# $P_SIDE/errors as a `harness:` line (which fails the case) and the status is 126; nothing runs.
#
#   writers (only the forms the two oracles use; the paths each writes, checked as above):
#     mkdir   -p                    each operand (through a link at it too)
#     rm      -f -r -R (and -rf..)  each operand, the entry itself (a link is removed, not followed; `x/` is)
#     mv      -f                    each source (the entry), and the destination (through a link at it)
#     cp      -r -R -a -p -f        the destination (through a link at it); the sources are only read
#     ln      -s -f -n (and -sfn)   the link being made (through a link at it); its target may point anywhere
#     touch   (none)                each operand (through a link at it)
#     tee     -a                    each operand (through a link at it)
#     chmod   -R; a mode not starting with `-`   each path after the mode (through a link at it)
#     mktemp  -d, no template       the run's TMPDIR
#   so -t/--target-directory, --reference, -p/--tmpdir, a template, `-w` as chmod's "mode" and any other option are
#   refused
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

P_SIDE_REAL=""
p_write(){   # $1 a path the writer writes, $2 1 when the tool writes through a link at the path itself
  local p=$1 r
  [[ $p == /* ]] || p=$PWD/$p
  case /$p/ in */../*) p_refuse "$p_tool would write $p (a path with .. is refused)" ;; esac
  [ "$p" = /dev/null ] && return 0
  case $p in "$P_SIDE"/*) ;; *) p_refuse "$p_tool would write $p, outside the case folder" ;; esac
  [ -n "$P_SIDE_REAL" ] || P_SIDE_REAL=$("$P_READLINK" -f -- "$P_SIDE")
  if [ "$2" = 1 ] || [[ $p == */ ]]; then r=$("$P_READLINK" -m -- "$p")
  else r=$("$P_READLINK" -m -- "${p%/*}")/${p##*/}; fi
  case $r in "$P_SIDE_REAL"/*) ;; *) p_refuse "$p_tool would write $p, which is $r: outside the case folder" ;; esac
}

p_writer(){   # the writers: their allowed options (any other dash word is refused), then every path they write
  local a dd=0
  local -a ops=()
  for a in "$@"; do
    if [ "$dd" = 1 ] || [[ $a != -* ]] || [ "$a" = - ]; then ops+=("$a"); continue; fi
    if [ "$a" = -- ]; then dd=1; continue; fi
    case $p_tool:$a in
      mkdir:-p|mkdir:--parents|mv:-f|mv:--force|tee:-a|tee:--append|chmod:-R|chmod:--recursive) ;;
      mktemp:-d|mktemp:--directory|rm:--force|rm:--recursive) ;;
      cp:--recursive|cp:--archive|cp:--force|cp:--preserve|ln:--symbolic|ln:--force|ln:--no-dereference) ;;
      rm:-*) [[ ${a#-} =~ ^[fRr]+$ ]] || p_refuse "rm $a is not an option the guard knows" ;;
      cp:-*) [[ ${a#-} =~ ^[rRapf]+$ ]] || p_refuse "cp $a is not an option the guard knows" ;;
      ln:-*) [[ ${a#-} =~ ^[sfn]+$ ]] || p_refuse "ln $a is not an option the guard knows" ;;
      *) p_refuse "$p_tool $a is not an option the guard knows" ;;
    esac
  done
  case $p_tool in
    mkdir|touch|tee) for a in "${ops[@]}"; do p_write "$a" 1; done ;;
    rm) for a in "${ops[@]}"; do p_write "$a" 0; done ;;
    chmod)
      [ ${#ops[@]} -ge 2 ] || p_refuse "chmod needs a mode and a path"
      for a in "${ops[@]:1}"; do p_write "$a" 1; done ;;
    mv|cp)
      [ ${#ops[@]} -ge 2 ] || p_refuse "$p_tool needs a source and a destination"
      if [ "$p_tool" = mv ]; then for a in "${ops[@]:0:${#ops[@]}-1}"; do p_write "$a" 0; done; fi
      p_write "${ops[-1]}" 1 ;;
    ln)
      [ ${#ops[@]} -ge 1 ] || p_refuse "ln needs a target"
      if [ ${#ops[@]} -eq 1 ]; then p_write "$PWD/${ops[0]##*/}" 1; else p_write "${ops[-1]}" 1; fi ;;
    mktemp)
      [ ${#ops[@]} -eq 0 ] || p_refuse "mktemp ${ops[0]}: a template is refused (the run's TMPDIR only)"
      p_write "${TMPDIR:-/tmp}/" 1 ;;
    *) p_refuse "$p_tool is not a tool the guard knows" ;;
  esac
  exec "$P_TOOL" "$@"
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

p_writer "$@"
