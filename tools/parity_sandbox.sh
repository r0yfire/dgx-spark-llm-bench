#!/usr/bin/env bash
# Runs a command, the gate's parity tier, inside an OS sandbox on the Spark, so that nothing it runs can reach the
# machine while a model serves there (tests/parity/README.md, Safety). tools/gate.sh runs it under the benchmark lock.
#
#   tools/parity_sandbox.sh [--print] SCRATCH PYTHON_DIR -- COMMAND [ARG...]
#
# SCRATCH is an empty folder the caller made for this run and removes after it, also on failure. PYTHON_DIR is uv's
# managed Python folder (`uv python dir`), which holds the test venv's interpreter. The script copies this repository
# (the gate's copy, without .venv) to SCRATCH/repo, starts a canary on the host (a process of the caller's user
# listening on a free port of every host address, for the sandbox's own tests to try to reach and signal), and runs
# COMMAND in the copy with:
#
#   /usr/bin/sudo -n /usr/bin/bwrap unprivileged namespaces are blocked on the Spark, so bwrap runs as root, only to
#                                   build the sandbox; setpriv drops every privilege before COMMAND starts. Every
#                                   program of the chain is named by its absolute path: one found through a PATH would
#                                   run as root with every capability
#     --ro-bind / /                 the whole host, read-only
#     --dev /dev --proc /proc       a minimal /dev of its own; the /proc of its own PID namespace
#     --perms 1777 --tmpfs /tmp     a private /tmp
#     --tmpfs /run                  hides every socket under /run (Docker's, D-Bus, the user's systemd and bus), then
#                                   --remount-ro /run
#     --tmpfs HOME                  hides the whole home (the state folder, ~/.ssh, the Hugging Face cache, the other
#                                   checkouts, the gate's own copy), binds back PYTHON_DIR read-only and SCRATCH/repo at
#                                   the repository's path (so the venv's absolute paths hold), with the gate's .venv
#                                   over it read-only, then --remount-ro HOME
#     --bind SCRATCH SCRATCH        the one writable folder of the host
#     --unshare-net --unshare-pid --unshare-ipc --unshare-uts --unshare-cgroup
#     --new-session --die-with-parent
#     --clearenv --setenv ...       the environment below and nothing of the caller's
#   /usr/bin/unshare --mount --propagation private
#                                   still as root: a mount namespace of its own with every mount private. bwrap leaves
#                                   its mounts slaves of the host's (to receive the host's mounts), so a file system
#                                   the host mounted during the run (a stick under /media, say) would appear inside,
#                                   writable; now nothing the host mounts reaches the tier
#   /usr/bin/setpriv --reuid=UID --regid=GID --clear-groups --no-new-privs --inh-caps=-all --ambient-caps=-all
#           --bounding-set=-all     the caller's uid and gid (id -u, id -g), no supplementary group, no capability,
#                                   no_new_privs
#
# The environment in the sandbox: HOME, USER and LOGNAME (the caller's), PATH (the venv's bin, then
# /usr/local/bin:/usr/bin:/bin), VIRTUAL_ENV, TMPDIR=SCRATCH/tmp, SPARK_LLM_HOME=SCRATCH/home, the caller's PORT,
# VG_PORT, SG_PORT, LANG, LANGUAGE, TERM and LC_* when set, and for tests/parity/conftest.py, which checks every
# property of the sandbox before the tier runs and fails the session when one is missing:
#   SPARK_LLM_SANDBOX_SCRATCH     SCRATCH
#   SPARK_LLM_SANDBOX_CANARY      "PID PORT" of the canary
#   SPARK_LLM_SANDBOX_HOST_ADDRS  the host's IPv4 addresses (hostname -I)
#   SPARK_LLM_SANDBOX_HOST_NS     the host's namespaces (this script's /proc/PID/ns/*: cgroup, ipc, mnt, net, pid, uts)
# sudo closes every file descriptor above 2 before bwrap starts.
#
# --print: print the sandbox's command line, one word per line, and do nothing else (no copy, canary or sudo); the
# canary's values are placeholders. tests/unit/test_parity_sandbox.py checks it on the Mac.
#
# Exit status: COMMAND's; 2 on a usage error, 1 when the sandbox cannot be prepared. Works with the Mac's bash 3.2
# (for --print).
set -euo pipefail

usage() {
  printf 'usage: tools/parity_sandbox.sh [--print] SCRATCH PYTHON_DIR -- COMMAND [ARG...]\n' >&2
  exit 2
}

die() {
  printf 'parity_sandbox: %s\n' "$1" >&2
  exit 1
}

print=0
if [ "${1:-}" = --print ]; then
  print=1
  shift
fi
[ $# -ge 4 ] && [ "$3" = -- ] || usage
scratch=$1
python_dir=$2
shift 3
command=("$@")
case $scratch in /*) ;; *) usage ;; esac
case $python_dir in /*) ;; *) usage ;; esac
scratch=${scratch%/}
python_dir=${python_dir%/}

SUDO=/usr/bin/sudo BWRAP=/usr/bin/bwrap UNSHARE=/usr/bin/unshare SETPRIV=/usr/bin/setpriv
repo=$(cd "$(dirname "$0")/.." && pwd -P)
home=${HOME%/}
uid=$(id -u)
gid=$(id -g)
user=$(id -un)

# --dir for each folder between ROOT and PATH (both exclusive), top down: bwrap makes a missing parent of a mount point
# 0700 and root's, which the sandbox's user could not enter.
dirs_below() {
  local root=$1 path=$2 rest part at
  case $path in "$root"/*) ;; *) return 0 ;; esac
  rest=${path#"$root"/}
  at=$root
  while [ "${rest#*/}" != "$rest" ]; do
    part=${rest%%/*}
    rest=${rest#*/}
    at=$at/$part
    printf '%s\n' --dir "$at"
  done
}

# The missing parents of a mount point DEST, in the sandbox's own folders (its /tmp and the hidden home).
parents() {
  dirs_below /tmp "$1"
  dirs_below "$home" "$1"
}

if [ "$print" = 1 ]; then
  canary_pid=CANARY_PID canary_port=CANARY_PORT host_addrs=HOST_ADDRS host_ns=HOST_NS
else
  [ "$(uname -s)" = Linux ] || die "runs only on Linux (the Spark)"
  [ "$uid" != 0 ] || die "run it as the gate's user, not as root"
  for program in "$SUDO" "$BWRAP" "$UNSHARE" "$SETPRIV"; do
    [ -x "$program" ] || die "$program is not there"
  done
  [ -d "$scratch" ] && [ -O "$scratch" ] || die "$scratch is not a folder of $user"
  [ -z "$(ls -A "$scratch")" ] || die "$scratch is not empty"
  [ -d "$python_dir" ] || die "$python_dir is not a folder"
  [ -x "$repo/.venv/bin/python" ] || die "$repo/.venv has no python (run uv sync first)"

  # The scratch copy of the repository, without the venv (bound read-only from the gate's copy, over an empty folder).
  mkdir "$scratch/repo" "$scratch/tmp" "$scratch/home"
  rsync -a --exclude=/.venv/ "$repo/" "$scratch/repo/"
  mkdir "$scratch/repo/.venv"

  host_addrs=""
  for addr in $(hostname -I); do
    case $addr in *:*) ;; *) host_addrs="$host_addrs${host_addrs:+ }$addr" ;; esac
  done
  [ -n "$host_addrs" ] || die "hostname -I gave no IPv4 address"
  host_ns=""
  for kind in cgroup ipc mnt net pid uts; do
    host_ns="$host_ns${host_ns:+ }$(readlink "/proc/$$/ns/$kind")"
  done

  # The canary: listens on every host address (never accepts), and exits by itself once this script is gone.
  exec 8< <(exec /usr/bin/python3 -I -c '
import os, socket, time
s = socket.socket()
s.bind(("0.0.0.0", 0))
s.listen(16)
print(os.getpid(), s.getsockname()[1], flush=True)
parent = os.getppid()
while os.getppid() == parent:
    time.sleep(0.5)
')
  read -r canary_pid canary_port <&8 || die "the canary did not start"
  exec 8<&-
  trap 'kill "$canary_pid" 2>/dev/null || true' EXIT
fi

sandbox=("$SUDO" -n "$BWRAP"
  --ro-bind / /
  --dev /dev
  --proc /proc
  --perms 1777 --tmpfs /tmp
  --tmpfs /run --remount-ro /run
  --tmpfs "$home")
while IFS= read -r word; do sandbox+=("$word"); done < <(parents "$python_dir")
sandbox+=(--ro-bind "$python_dir" "$python_dir")
while IFS= read -r word; do sandbox+=("$word"); done < <(parents "$repo")
sandbox+=(--bind "$scratch/repo" "$repo"
  --ro-bind "$repo/.venv" "$repo/.venv")
while IFS= read -r word; do sandbox+=("$word"); done < <(parents "$scratch")
sandbox+=(--bind "$scratch" "$scratch"
  --remount-ro "$home"
  --unshare-net --unshare-pid --unshare-ipc --unshare-uts --unshare-cgroup
  --new-session --die-with-parent
  --chdir "$repo"
  --clearenv
  --setenv HOME "$home"
  --setenv USER "$user"
  --setenv LOGNAME "$user"
  --setenv PATH "$repo/.venv/bin:/usr/local/bin:/usr/bin:/bin"
  --setenv VIRTUAL_ENV "$repo/.venv"
  --setenv TMPDIR "$scratch/tmp"
  --setenv SPARK_LLM_HOME "$scratch/home"
  --setenv SPARK_LLM_SANDBOX_SCRATCH "$scratch"
  --setenv SPARK_LLM_SANDBOX_CANARY "$canary_pid $canary_port"
  --setenv SPARK_LLM_SANDBOX_HOST_ADDRS "$host_addrs"
  --setenv SPARK_LLM_SANDBOX_HOST_NS "$host_ns")
for name in PORT VG_PORT SG_PORT LANG LANGUAGE TERM $(compgen -e | grep '^LC_' || true); do
  if [ -n "${!name+x}" ]; then sandbox+=(--setenv "$name" "${!name}"); fi
done
sandbox+=(-- "$UNSHARE" --mount --propagation private
  -- "$SETPRIV" --reuid="$uid" --regid="$gid" --clear-groups --no-new-privs
  --inh-caps=-all --ambient-caps=-all --bounding-set=-all
  -- "${command[@]}")

if [ "$print" = 1 ]; then
  printf '%s\n' "${sandbox[@]}"
  exit 0
fi
status=0
"${sandbox[@]}" </dev/null || status=$?
exit "$status"
