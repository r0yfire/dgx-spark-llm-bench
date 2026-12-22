# shellcheck shell=bash
# The core of every stub, sourced by a thin script that sets P_SIDE (the case folder of one side) and P_KIND: `path`
# for a command found on PATH (docker, git, curl...), `tree` for an executable the tools call by its path inside the
# state tree (an engine's interpreter, a recipe's script).
#
# It records the call into $P_SIDE/trace (format: helpers.py) and answers it from the compiled world (world.py):
#   - real tools the world lists as `real` run as themselves, unrecorded (python3 heredocs, sha256sum of a small file);
#   - `env` and `timeout` are recorded, then run as themselves, but only when the program they run, found with the
#     folder and PATH they give it (-i or unsetting PATH leaves none), is one the harness made (helpers.runnable: its
#     stubs, its own tool links and guards, the tree's stub nodes, by path and identity) and runs in a folder inside
#     the case folder, and only with the options the harness knows (-S and any other is refused): anything else is a
#     harness error and nothing runs;
#   - curl to the model server becomes an `http` record answered from the world's HTTP table; it writes no file but
#     /dev/null (`-o` anything else is a harness error: neither tool asks it to);
#   - git rev-parse HEAD and git status --porcelain read the checkout's .git folder in the tree;
#   - sleep only records;
#   - anything else is looked up by its argv (normalized: this side's folders, key and dummy PIDs as placeholders), its
#     working folder and its stdin; a call the world cannot answer is a harness error ($P_SIDE/errors), exit 127.
# Variables are P_* and p_* and never exported, so nothing of the stub reaches the programs it runs.

. "$P_SIDE/stub.conf"
. "$P_SIDE/world/world.sh"

p_argv=("$0" "$@")
if [ "$P_KIND" = path ]; then p_argv[0]=${0##*/}; fi
p_name=${p_argv[0]##*/}

# ---------------------------------------------------------------- normalization (the same as trace.Tokens)
p_tok_names=("${P_TOK_NAMES[@]}")
p_tok_values=("${P_TOK_VALUES[@]}")
if [ -s "$P_BASE/.api_key" ]; then
  p_k=$(<"$P_BASE/.api_key"); p_k=${p_k%%[[:space:]]*}
  if [ -n "$p_k" ]; then p_tok_names+=('{KEY}'); p_tok_values+=("$p_k"); fi
fi
declare -A p_pid=()
if [ -f "$P_SIDE/pids" ]; then
  while read -r p_a p_b p_c; do p_pid[$p_a]=$p_c; done < "$P_SIDE/pids"
fi
p_norm(){ local s=$1 i; for i in "${!p_tok_values[@]}"; do s=${s//"${p_tok_values[i]}"/"${p_tok_names[i]}"}; done; P_N=$s; }
p_nargv=()
p_prev=""
for p_e in "${p_argv[@]}"; do   # a dummy's PID only where a PID is written: after -s (pgrep -s, pkill -s)
  if [ "$p_prev" = -s ] && [[ $p_e =~ ^[0-9]+$ ]] && [ -n "${p_pid[$p_e]+x}" ]; then p_nargv+=("{PID:${p_pid[$p_e]}}")
  else p_norm "$p_e"; p_nargv+=("$P_N"); fi
  p_prev=$p_e
done
p_norm "$PWD"; p_cwd=$P_N

# ---------------------------------------------------------------- where its standard streams go
p_cat(){ local x=""; IFS= read -r -d '' x < "$1" || true; printf '%s' "$x"; }
p_disp(){   # $1 fd -> P_D: closed, null, pipe, stdout, stderr, terminal (the run's stdin), tty, file:PATH, file+:PATH
  local f=/proc/$$/fd/$1 fl=0 k v target
  if [ ! -e "$f" ]; then P_D=closed
  elif [ "$f" -ef /dev/null ]; then P_D=null
  elif [ -p "$f" ]; then P_D=pipe
  elif [ "$f" -ef "$P_OUT" ]; then P_D=stdout
  elif [ "$f" -ef "$P_ERRF" ]; then P_D=stderr
  elif [ "$f" -ef "$P_IN" ]; then P_D=terminal
  elif [ -t "$1" ]; then P_D=tty
  elif [ -f "$f" ]; then
    while read -r k v; do if [ "$k" = flags: ]; then fl=$v; fi; done < "/proc/$$/fdinfo/$1"
    target=$("${P_REAL_BIN[readlink]}" "$f")
    case $target in
      *" (deleted)") P_D=heredoc ;;   # bash's here-document in a temporary file: read like a pipe
      *) p_norm "$target"; if (( 8#$fl & 8#2000 )); then P_D="file+:$P_N"; else P_D="file:$P_N"; fi ;;
    esac
  else P_D=other; fi
}
p_disp 0; p_in=$P_D; if [ "$p_in" = null ]; then p_in=none; fi
p_disp 1; p_out=$P_D
p_disp 2; p_err=$P_D

# ---------------------------------------------------------------- the world's tables
p_lookup(){   # $1 table name, $2 stdin qualifier ("" when it cannot be used) -> P_ID; status 1 when nothing matches
  local -n p_tbl=$1
  local p_sq=$2 p_n p_k p_q
  local -a p_quals=()
  if [ -n "$p_sq" ]; then p_quals+=("$p_cwd"$'\x1d'"$p_sq"); fi
  p_quals+=("$p_cwd"$'\x1d*')
  if [ -n "$p_sq" ]; then p_quals+=($'*\x1d'"$p_sq"); fi
  p_quals+=($'*\x1d*')
  local IFS=$'\x1f'
  p_k="${p_nargv[*]}"$'\x1e='
  for p_q in "${p_quals[@]}"; do
    if [ -n "${p_tbl["$p_k"$'\x1d'"$p_q"]+x}" ]; then P_ID=${p_tbl["$p_k"$'\x1d'"$p_q"]}; return 0; fi
  done
  for ((p_n = ${#p_nargv[@]}; p_n >= 1; p_n--)); do
    p_k="${p_nargv[*]:0:p_n}"$'\x1e*'
    for p_q in "${p_quals[@]}"; do
      if [ -n "${p_tbl["$p_k"$'\x1d'"$p_q"]+x}" ]; then P_ID=${p_tbl["$p_k"$'\x1d'"$p_q"]}; return 0; fi
    done
  done
  P_ID=""
  return 1
}
p_error(){ printf '%s\n' "$*" >> "$P_ERRORS"; }

p_python_inline(){   # python3's own options: does it take its program from stdin (`-`, or nothing) or from -c?
  local i=1 a c k
  while [ "$i" -lt "${#p_argv[@]}" ]; do
    a=${p_argv[i]}
    case $a in
      -) return 0 ;;
      --) a=${p_argv[i+1]-}; [ -z "$a" ] || [ "$a" = - ]; return ;;
      --*) ;;
      -*)
        for ((k = 1; k < ${#a}; k++)); do
          c=${a:k:1}
          case $c in
            c) return 0 ;;
            m) return 1 ;;   # a module
            X|W) if [ "$k" -eq $((${#a} - 1)) ]; then i=$((i + 1)); fi; break ;;   # its value: the rest or the next
          esac
        done ;;
      *) return 1 ;;   # a script
    esac
    i=$((i + 1))
  done
  return 0
}
# The oracle's heredocs (`python3 -`) and `python3 -c` programs run as the real python3, unsandboxed, because they are
# frozen and were checked; the package does that work in Python, so on its side such a run is refused.
if [ "$P_SIDE_NAME" = package ] && [ "$p_name" = python3 ] && p_python_inline; then
  p_error "harness: the package ran python3 with its program on stdin or in -c (${p_argv[*]:0:4}): the oracle's \
heredoc passthrough runs unsandboxed, so the package does that work in Python"
  printf 'parity stub: python3 - and python3 -c are refused on the package side\n' >&2
  exit 126
fi

case $p_in in pipe|heredoc) p_sq=pipe ;; *) p_sq=$p_in ;; esac   # a real program's answer: any pipe
if p_lookup P_R "$p_sq"; then exec "${P_REAL_BIN[$p_name]}" "${p_argv[@]:1}"; fi

# what came in on a pipe (or a here-document): read it all, it is part of the call
p_data=""
p_has_data=0
if [ "$p_in" = pipe ] || [ "$p_in" = heredoc ]; then
  IFS= read -r -d '' p_data || true
  p_has_data=1
  p_norm "$p_data"; p_sq="data:$P_N"
fi

# ---------------------------------------------------------------- the record
p_names=(); p_vals=()
mapfile -d '' p_envs < "/proc/$$/environ"
for p_e in "${p_envs[@]}"; do
  p_v=${p_e%%=*}
  case " $P_SHELL_ADDED " in *" $p_v "*) continue ;; esac
  p_names+=("$p_v")
  if [[ " $P_KEEP_NAMES " == *" $p_v "* ]]; then p_vals+=("$p_v" "${p_e#*=}"); continue; fi
  for p_x in "${P_KEEP_PREFIXES[@]}"; do
    if [[ $p_v == "$p_x"* ]]; then p_vals+=("$p_v" "${p_e#*=}"); break; fi
  done
done
p_t=${EPOCHREALTIME/,/.}
p_rec="$P_TRACE/$p_t-$$-0"
p_write(){   # $1.. extra fields (name count values...)
  {
    printf '%s\0' argv "${#p_argv[@]}" "${p_argv[@]}" cwd 1 "$PWD"
    printf '%s\0' env "${#p_names[@]}"; if [ ${#p_names[@]} -gt 0 ]; then printf '%s\0' "${p_names[@]}"; fi
    printf '%s\0' envv "${#p_vals[@]}"; if [ ${#p_vals[@]} -gt 0 ]; then printf '%s\0' "${p_vals[@]}"; fi
    printf '%s\0' stdin 1 "$p_in" stdout 1 "$p_out" stderr 1 "$p_err"
    printf '%s\0' "$@"
  } > "$p_rec"
  if [ "$p_has_data" = 1 ]; then printf '%s' "$p_data" > "$p_rec.stdin"; fi
}

# ---------------------------------------------------------------- curl to the model server: an http record
p_curl(){
  local i=1 a url="" method="" out="" wfmt="" fail=0 body="" have_body=0 maxt="" ctype="" auth=none cfg=""
  local proxy="" host h id d n=0 count code
  local -a hdrs=()
  while [ "$i" -lt "${#p_argv[@]}" ]; do
    a=${p_argv[i]}
    case $a in
      -K|--config) cfg=${p_argv[i+1]}; i=$((i + 2)) ;;
      -o|--output) out=${p_argv[i+1]}; i=$((i + 2)) ;;
      -w|--write-out) wfmt=${p_argv[i+1]}; i=$((i + 2)) ;;
      -X|--request) method=${p_argv[i+1]}; i=$((i + 2)) ;;
      -H|--header) hdrs+=("${p_argv[i+1]}"); i=$((i + 2)) ;;
      -d|--data|--data-raw) body=${p_argv[i+1]}; have_body=1; i=$((i + 2)) ;;
      -m|--max-time) maxt=${p_argv[i+1]}; i=$((i + 2)) ;;
      -C|--connect-timeout|--speed-limit|--speed-time|-Y|-y) i=$((i + 2)) ;;
      --*) i=$((i + 1)) ;;
      -*) if [[ $a == *f* ]]; then fail=1; fi; i=$((i + 1)) ;;
      *) url=$a; i=$((i + 1)) ;;
    esac
  done
  h=${url#*://}; h=${h%%/*}; host=${h%:*}
  case " $P_LOCAL_HOSTS " in *" $host "*) ;; *) return 0 ;; esac   # a download: an ordinary exec
  if [ -n "$out" ] && [ "$out" != /dev/null ]; then   # the stub would write the world's answer there, unchecked
    p_error "harness: curl -o $out: the curl stub writes no file for the model server but /dev/null"
    printf 'parity stub: curl -o %s refused\n' "$out" >&2
    exit 126
  fi
  if [ "$cfg" = - ]; then
    local line
    while IFS= read -r line; do
      if [[ $line =~ ^header\ =\ \"(.*)\"$ ]]; then hdrs+=("${BASH_REMATCH[1]}"); fi
    done <<< "$p_data"
  fi
  for a in "${hdrs[@]}"; do
    case ${a,,} in
      "authorization: bearer "*) p_norm "${a:22}"; auth=$P_N ;;
      "content-type: "*) ctype=${a:14} ;;
    esac
  done
  if [ -z "$method" ]; then if [ "$have_body" = 1 ]; then method=POST; else method=GET; fi; fi
  if [[ $url == http://* ]]; then proxy=${http_proxy:-${all_proxy:-${ALL_PROXY:-}}}; else proxy=${https_proxy:-${HTTPS_PROXY:-${all_proxy:-${ALL_PROXY:-}}}}; fi
  local np=${no_proxy:-${NO_PROXY:-}}
  if [ -n "$proxy" ] && { [ "$np" = "*" ] || [[ ",$np," == *",$host,"* ]]; }; then proxy=""; fi
  p_norm "$url"; local nurl=$P_N
  p_norm "$body"; local nbody=$P_N
  p_has_data=0   # curl's config (the key) is not kept: the record holds {KEY} as its auth
  {
    printf '%s\0' kind 1 http method 1 "$method" url 1 "$nurl" auth 1 "$auth" content_type 1 "$ctype"
    printf '%s\0' body 1 "$nbody" timeout 1 "$maxt" proxy 1 "$proxy"
  } > "$p_rec"
  id=${P_H["$method $nurl $auth"]-}
  if [ -z "$id" ]; then
    p_error "no world answer for http $method $nurl (auth $auth)"
    code=0
  else
    d="$P_WORLD/h/$id"; count=$(<"$d/n")
    if [ -f "$P_STATE/h$id" ]; then n=$(<"$P_STATE/h$id"); fi
    printf '%s' $((n + 1)) > "$P_STATE/h$id"
    if (( n >= count )); then n=$((count - 1)); fi
    code=$(<"$d/$n.status")
  fi
  if [ "$code" = 0 ]; then
    if [ -n "$wfmt" ]; then printf '%s' "${wfmt//'%{http_code}'/000}"; fi
    exit 7
  fi
  if [ "$fail" = 1 ] && [ "$code" -ge 400 ]; then
    if [ -n "$wfmt" ]; then printf '%s' "${wfmt//'%{http_code}'/$code}"; fi
    exit 22
  fi
  if [ -z "$out" ]; then p_cat "$d/$n.body"; fi
  if [ -n "$wfmt" ]; then printf '%s' "${wfmt//'%{http_code}'/$code}"; fi
  exit 0
}
if [ "$p_name" = curl ]; then p_curl; fi

p_write kind 1 exec

# ---------------------------------------------------------------- answers from the tree or the world
if [ "$p_name" = sleep ]; then exit 0; fi
p_phys(){ "${P_REAL_BIN[readlink]}" -m -- "$1"; }   # a path once every link on the way is followed
p_inside(){   # $1 program, $2 its folder, $3 its PATH: may it run? Fails closed: no PATH (the exec's default
  local p=$1 d side real   # /bin:/usr/bin), an empty or relative PATH entry, a folder outside the case folder
  if [[ $p != */* ]]; then # (physically), and a program the harness did not make (helpers.runnable, the package
    [ -n "$3" ] || return 1   # side's own test: by path and identity)
    local IFS=:
    for d in $3; do
      [[ $d == /* ]] || return 1
      if [ -x "$d/$p" ] && [ ! -d "$d/$p" ]; then p=$d/$p; break; fi
    done
    [[ $p == */* ]] || return 1
  fi
  [[ $p == /* ]] || p=$2/$p
  side=$(p_phys "$P_SIDE")
  real=$(p_phys "$2"); case $real/ in "$side"/*) ;; *) return 1 ;; esac
  "$P_PY" -I "$P_HELPERS" runnable "$P_SIDE" "$p"
}
p_unset(){ if [ "$1" = PATH ]; then P_RUN_PATH=""; fi; }
p_chdir(){ P_RUN_DIR=$1; [[ $P_RUN_DIR == /* ]] || P_RUN_DIR=$PWD/$P_RUN_DIR; }
p_runs(){   # the program `env` or `timeout` runs, its folder and its PATH -> P_RUN, P_RUN_DIR, P_RUN_PATH; status 1
  local i=1 a  # (and P_RUN_WHY) for an option this does not know: it fails closed rather than guess what it does
  P_RUN=""; P_RUN_DIR=$PWD; P_RUN_PATH=$PATH; P_RUN_WHY=""
  if [ "$p_name" = timeout ]; then
    while [ "$i" -lt "${#p_argv[@]}" ]; do
      a=${p_argv[i]}
      case $a in
        -k|-s|--kill-after|--signal) i=$((i + 2)) ;;
        -k?*|-s?*|--kill-after=*|--signal=*|--foreground|--preserve-status|-v|--verbose) i=$((i + 1)) ;;
        --) i=$((i + 1)); break ;;
        -*) P_RUN_WHY="option $a"; return 1 ;;
        *) break ;;
      esac
    done
    i=$((i + 1))   # the duration
  else
    while [ "$i" -lt "${#p_argv[@]}" ]; do
      a=${p_argv[i]}
      case $a in
        -i|--ignore-environment|-) P_RUN_PATH=""; i=$((i + 1)) ;;   # no PATH left: a name is searched outside
        -0|--null|-v|--debug) i=$((i + 1)) ;;
        -u|--unset) p_unset "${p_argv[i+1]-}"; i=$((i + 2)) ;;
        --unset=*) p_unset "${a#--unset=}"; i=$((i + 1)) ;;
        -u?*) p_unset "${a#-u}"; i=$((i + 1)) ;;
        -C|--chdir) p_chdir "${p_argv[i+1]-}"; i=$((i + 2)) ;;
        --chdir=*) p_chdir "${a#--chdir=}"; i=$((i + 1)) ;;
        -C?*) p_chdir "${a#-C}"; i=$((i + 1)) ;;
        --) i=$((i + 1)); break ;;
        -*) P_RUN_WHY="option $a"; return 1 ;;   # -S/--split-string and everything else
        *) break ;;
      esac
    done
    while [ "$i" -lt "${#p_argv[@]}" ] && [[ ${p_argv[i]} == *=* ]]; do   # NAME=VALUE: PATH= sets the search path
      a=${p_argv[i]}
      if [[ $a == PATH=* ]]; then P_RUN_PATH=${a#PATH=}; fi
      i=$((i + 1))
    done
  fi
  P_RUN=${p_argv[i]-}
}
if p_lookup P_RR "$p_sq"; then   # env and timeout: recorded, then run, only for a program inside the case
  if ! p_runs; then
    p_error "harness: $p_name with $P_RUN_WHY, which the harness does not know (it refuses rather than guess)"
    printf 'parity stub: %s refused: %s\n' "$p_name" "$P_RUN_WHY" >&2
    exit 126
  fi
  if [ -n "$P_RUN" ] && ! p_inside "$P_RUN" "$P_RUN_DIR" "$P_RUN_PATH"; then
    p_error "harness: $p_name would run $P_RUN, outside the case folder or not made by the harness (its stubs, \
tool links, guards and the tree's stub nodes)"
    printf 'parity stub: %s refused to run %s (outside the case folder, or not made by the harness)\n' "$p_name" \
      "$P_RUN" >&2
    exit 126
  fi
  exec "${P_REAL_BIN[$p_name]}" "${p_argv[@]:1}"
fi
if [ "$p_name" = git ]; then
  p_i=1; p_dir=$PWD
  while [ "$p_i" -lt "${#p_argv[@]}" ]; do
    case ${p_argv[p_i]} in
      -C) p_dir=${p_argv[p_i+1]}; if [[ $p_dir != /* ]]; then p_dir=$PWD/$p_dir; fi; p_i=$((p_i + 2)) ;;
      -c) p_i=$((p_i + 2)) ;;
      *) break ;;
    esac
  done
  p_sub="${p_argv[*]:p_i}"
  if [ "$p_sub" = "rev-parse HEAD" ] || [ "$p_sub" = "status --porcelain" ]; then
    if [ ! -f "$p_dir/.git/HEAD" ]; then
      printf 'fatal: not a git repository (or any of the parent directories): .git\n' >&2; exit 128
    fi
    if [ "$p_sub" = "rev-parse HEAD" ]; then p_cat "$p_dir/.git/HEAD"
    elif [ -f "$p_dir/.git/PORCELAIN" ]; then p_cat "$p_dir/.git/PORCELAIN"; fi
    exit 0
  fi
fi
if ! p_lookup P_W "$p_sq"; then
  p_error "no world answer for ${p_nargv[*]} (cwd $p_cwd, stdin ${p_sq:-none})"
  printf 'parity stub: no world answer for %s\n' "${p_argv[*]}" >&2
  exit 127
fi
p_d="$P_WORLD/a/$P_ID"
p_count=$(<"$p_d/n")
p_i=0
if [ -f "$P_STATE/a$P_ID" ]; then p_i=$(<"$P_STATE/a$P_ID"); fi
printf '%s' $((p_i + 1)) > "$P_STATE/a$P_ID"
if (( p_i >= p_count )); then p_i=$((p_count - 1)); fi
if [ -f "$p_d/$p_i.fx" ]; then
  "$P_PY" -I "$P_HELPERS" effects "$P_SIDE" "$p_d/$p_i.fx" ||
    { p_error "harness: the effects of the answer to ${p_nargv[*]} failed (see above)"; exit 127; }
fi
if [ -s "$p_d/$p_i.out" ]; then p_cat "$p_d/$p_i.out"; fi
if [ -s "$p_d/$p_i.err" ]; then p_cat "$p_d/$p_i.err" >&2; fi
exit "$(<"$p_d/$p_i.status")"
