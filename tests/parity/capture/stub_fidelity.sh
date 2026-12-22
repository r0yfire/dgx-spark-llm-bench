#!/bin/bash
# stub_fidelity.sh OUT: ask every query step A recorded in OUT (record_spark.sh) again, the same way (ask.sh: the same
# argv and mode), and write whether the machine still answers as recorded into OUT/fidelity, one line per query:
# `N same`, or `N differs` and the fields that differ (stdout, stderr, status). It runs nothing but those queries: no
# oracle code, nothing started or changed; the fresh answers go to a folder of its own in OUT and are removed after
# the comparison, so only the verdicts are kept. The parity tier then checks the other half: that the stubs answer each
# recorded query as recorded (tests/parity/test_capture.py), so the stubs answer as the machine does.
set -u
umask 077
HERE=${BASH_SOURCE[0]%/*}; [ "$HERE" != "${BASH_SOURCE[0]}" ] || HERE=.
# shellcheck source=tests/parity/capture/ask.sh
. "$HERE/ask.sh"

[ $# -eq 1 ] && [ -d "$1/queries" ] || { echo "usage: stub_fidelity.sh OUT (a folder record_spark.sh wrote)" >&2; exit 2; }
OUT=$1
[ ! -e "$OUT/fidelity" ] || { echo "stub_fidelity.sh: $OUT/fidelity exists already" >&2; exit 2; }
again=$OUT/fidelity.again
mkdir "$again"
: > "$OUT/fidelity"
n=1 changed=0
while [ -d "$OUT/queries/$n" ]; do
  d=$OUT/queries/$n
  mapfile -d '' -t argv < "$d/argv"
  read -r mode < "$d/mode"
  mkdir "$again/$n"
  ask_into "$again/$n" "$mode" "${argv[@]}"
  differs=()
  for field in stdout stderr status; do
    cmp -s -- "$d/$field" "$again/$n/$field" || differs+=("$field")
  done
  if [ ${#differs[@]} -eq 0 ]; then echo "$n same"; else echo "$n differs ${differs[*]}"; changed=$((changed + 1)); fi \
    >> "$OUT/fidelity"
  rm -r "$again/$n"
  n=$((n + 1))
done
rmdir "$again"
echo "stub_fidelity.sh: $((n - 1)) queries asked again; $changed answer differently (see $OUT/fidelity)"
