# shellcheck shell=bash
# The guard in front of a real tool that can write or run a program, sourced by a thin script that sets P_SIDE (the
# case folder), P_TOOL (the real program), P_READLINK (the real readlink), P_TOPS (the folders a tool may write in: the
# state folder, HOME, the working folder and TMPDIR), and P_SIDE_REAL and P_TOPS_REAL, their physical paths, resolved
# once when the harness wrote the script (harness.write_tools; never from the live tree, where a tool may have replaced
# a writable folder by a link). Both tools' programs reach these tools through PATH (bin/tools/), so the guard holds for
# the oracle and the package alike. It fails closed: every option a tool takes must be on its allow-list (any other
# dash word is refused), and every path a writer writes must be in one of P_TOPS as written (no `..`), and, once every
# link on the way is followed (readlink -m), inside P_SIDE_REAL and in one of P_TOPS_REAL. So a link made inside the
# case folder that points out (a writable folder itself removed and linked elsewhere included) cannot carry a write out,
# and the harness's own files (stub.conf, world/, bin/, errors, the trace, the record of what it made...) are read-only
# whatever links a tool makes. A refusal goes to $P_SIDE/errors as a `harness:` line (which fails the case) and the
# status is 126; nothing runs.
#
#   writers (only the forms the two oracles use; the paths each writes, checked as above):
#     mkdir   -p                    each operand (through a link at it too)
#     rm      -f -r -R (and -rf..)  each operand, the entry itself (a link is removed, not followed; `x/` is)
#     mv      -f                    each source (the entry), and the destination (through a link at it)
#     cp      -r -R -a -p -f        every path it writes: the destination, or in a folder <folder>/<name of each
#                                   source>, and with -r/-R/-a every path of the tree under each source there; each
#                                   through a link at it (cp writes a file through one), but an entry whose source is a
#                                   link it copies as a link (-r/-R/-a, the operand without a trailing slash), which
#                                   replaces it; `lk/` names the folder the link leads to, whose tree cp copies, so it
#                                   is listed like any folder. The sources are only read
#     ln      -s (required) -f -n   the link being made (through a link at it; with -n, the entry itself, which ln
#                                   replaces); its target may point anywhere. No hard link: neither oracle makes one, and
#                                   a hard link to an outside file carries every later write out past any path check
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
P_WHERE="the state folder, HOME, the working folder and TMPDIR"

p_refuse(){
  printf 'harness: guard: %s\n' "$1" >> "$P_SIDE/errors"
  printf 'guard: %s refused: %s\n' "$p_tool" "$1" >&2
  exit 126
}

p_in_tops(){   # $1 a path, then the folders: is it one of them or under one?
  local p=$1/ t
  shift
  for t in "$@"; do case $p in "$t"/*) return 0 ;; esac; done
  return 1
}

p_writes(){   # $1 1 when the tool writes through a link at each path (0: it changes the entry itself); then the paths
  local follow=$1 p r i
  shift
  local -a full=() ask=() real=()
  # the physical folders, fixed when the harness wrote the wrapper: without them nothing is written (fails closed)
  if [ -z "${P_SIDE_REAL:-}" ] || [ "${#P_TOPS_REAL[@]}" -ne "${#P_TOPS[@]}" ]; then
    p_refuse "$p_tool: the wrapper does not name the case folder's physical writable folders"
  fi
  for p in "$@"; do
    [[ $p == /* ]] || p=$PWD/$p
    case /$p/ in */../*) p_refuse "$p_tool would write $p (a path with .. is refused)" ;; esac
    [ "$p" = /dev/null ] && continue
    p_in_tops "$p" "${P_TOPS[@]}" || p_refuse "$p_tool would write $p, outside the case folder's writable folders \
($P_WHERE)"
    full+=("$p")
    if [ "$follow" = 1 ] || [[ $p == */ ]]; then ask+=("$p"); else ask+=("${p%/*}"); fi
  done
  [ ${#full[@]} -gt 0 ] || return 0
  mapfile -d '' -t real < <("$P_READLINK" -zm -- "${ask[@]}")
  if [ ${#real[@]} -ne ${#full[@]} ]; then p_refuse "$p_tool: readlink could not resolve the paths it would write"; fi
  for i in "${!full[@]}"; do
    r=${real[i]}
    if [ "$follow" != 1 ] && [[ ${full[i]} != */ ]]; then r=$r/${full[i]##*/}; fi
    p_in_tops "$r" "$P_SIDE_REAL" || p_refuse "$p_tool would write ${full[i]}, which is $r: outside the case folder"
    p_in_tops "$r" "${P_TOPS_REAL[@]}" || p_refuse "$p_tool would write ${full[i]}, which is $r: outside the case \
folder's writable folders ($P_WHERE)"
  done
}

p_cp(){   # $1 1 with -r/-R/-a; then cp's sources and its destination: every path cp would write (see the header)
  local rec=$1 d s e f given
  shift
  local -a srcs=("${@:1:$#-1}") through=() entries=()
  d=${!#}
  while [[ $d == */ && $d != / ]]; do d=${d%/}; done
  shopt -s globstar dotglob nullglob   # `**` lists the tree, dot files too, without descending a linked folder
  for given in "${srcs[@]}"; do
    s=$given
    while [[ $s == */ && $s != / ]]; do s=${s%/}; done
    if [ -d "$d" ]; then e=$d/${s##*/}; else e=$d; fi   # into a folder (through a link to one): <folder>/<name>
    # copied as a link, which replaces the entry: a link named as it is; `lk/` (a trailing slash) is the folder it leads
    # to, as the kernel resolves it, and cp copies that folder's tree, so it is listed below like any folder
    if [ "$rec" = 1 ] && [[ $given != */ ]] && [ -L "$s" ]; then entries+=("$e"); continue; fi
    through+=("$e")
    if [ "$rec" = 1 ] && [ -d "$s" ]; then
      for f in "$s"/**; do
        [ "$f" = "$s/" ] && continue
        if [ -L "$f" ]; then entries+=("$e/${f#"$s"/}"); else through+=("$e/${f#"$s"/}"); fi
      done
    fi
  done
  p_writes 1 "${through[@]}"
  p_writes 0 "${entries[@]}"
}

p_writer(){   # the writers: their allowed options (any other dash word is refused), then every path they write
  local a dd=0 sym=0 nd=0 rec=0
  local -a ops=()
  for a in "$@"; do
    if [ "$dd" = 1 ] || [[ $a != -* ]] || [ "$a" = - ]; then ops+=("$a"); continue; fi
    if [ "$a" = -- ]; then dd=1; continue; fi
    case $p_tool:$a in
      mkdir:-p|mkdir:--parents|mv:-f|mv:--force|tee:-a|tee:--append|chmod:-R|chmod:--recursive) ;;
      mktemp:-d|mktemp:--directory|rm:--force|rm:--recursive|cp:--force|cp:--preserve|ln:--force) ;;
      cp:--recursive|cp:--archive) rec=1 ;;
      ln:--symbolic) sym=1 ;;
      ln:--no-dereference) nd=1 ;;
      rm:-*) [[ ${a#-} =~ ^[fRr]+$ ]] || p_refuse "rm $a is not an option the guard knows" ;;
      cp:-*)
        [[ ${a#-} =~ ^[rRapf]+$ ]] || p_refuse "cp $a is not an option the guard knows"
        if [[ $a == *[rRa]* ]]; then rec=1; fi ;;
      ln:-*)
        [[ ${a#-} =~ ^[sfn]+$ ]] || p_refuse "ln $a is not an option the guard knows"
        if [[ $a == *s* ]]; then sym=1; fi
        if [[ $a == *n* ]]; then nd=1; fi ;;
      *) p_refuse "$p_tool $a is not an option the guard knows" ;;
    esac
  done
  case $p_tool in
    mkdir|touch|tee) p_writes 1 "${ops[@]}" ;;
    rm) p_writes 0 "${ops[@]}" ;;
    chmod)
      [ ${#ops[@]} -ge 2 ] || p_refuse "chmod needs a mode and a path"
      p_writes 1 "${ops[@]:1}" ;;
    mv)
      [ ${#ops[@]} -ge 2 ] || p_refuse "mv needs a source and a destination"
      p_writes 0 "${ops[@]:0:${#ops[@]}-1}"
      p_writes 1 "${ops[-1]}" ;;
    cp)
      [ ${#ops[@]} -ge 2 ] || p_refuse "cp needs a source and a destination"
      p_cp "$rec" "${ops[@]}" ;;
    ln)
      [ "$sym" = 1 ] || p_refuse "ln without -s makes a hard link, which carries every later write through it out of \
the case folder (neither oracle makes one)"
      [ ${#ops[@]} -ge 1 ] || p_refuse "ln needs a target"
      if [ ${#ops[@]} -eq 1 ]; then p_writes 1 "$PWD/${ops[0]##*/}"
      elif [ "$nd" = 1 ]; then p_writes 0 "${ops[-1]}"   # -n: a link at the name is replaced, never followed
      else p_writes 1 "${ops[-1]}"; fi ;;
    mktemp)
      [ ${#ops[@]} -eq 0 ] || p_refuse "mktemp ${ops[0]}: a template is refused (the run's TMPDIR only)"
      p_writes 1 "${TMPDIR:-/tmp}/" ;;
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
