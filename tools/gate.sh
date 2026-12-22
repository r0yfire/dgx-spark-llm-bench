#!/usr/bin/env bash
# The local gate, run before every commit.
#
#   tools/gate.sh [--mac | --spark] [-- <extra pytest args>]
#
# The Mac half: uv sync --locked (fails on a stale uv.lock), ruff check, ruff format --check, mypy, the unit
# tests with coverage, the secret scan, the docs (tools/check_links.py: links inside the repository lead somewhere;
# tools/readme_numbers/: every table row and number of the README at ORACLE_COMMIT is in README.md or docs/,
# unchanged, each number in its own sentence; no em dash in README.md, docs, CONTRIBUTING.md or CHANGELOG.md), the oracle drift check (tests/oracle/ is the Bash tools at the commit
# ORACLE_COMMIT names, and origin/main holds the same Bash tools; never fetched).
# The Spark half: copies this working tree to ~/spark-llm-pkg-test on the Spark, then, holding the benchmark lock
# ~/spark-llm/.bench.lock, installs the locked environment on a uv-managed CPython (the version in .python-version;
# on the first run uv downloads it, checksum-verified, into its own Python folder, ~/.local/share/uv/python, and
# keeps it for later runs; the Spark's system Python is never used for the venv, and the gate prints the interpreter
# it got) and runs the integration and parity tests with a temporary SPARK_LLM_HOME and free high ports, as two pytest
# runs: the integration tier as the gate's user (it needs Docker and its local stand-ins), then the parity tier inside
# an OS sandbox (tools/parity_sandbox.sh: bwrap under passwordless sudo, then setpriv; no network, no Docker, no host
# process, a read-only host but for a per-run scratch folder the gate makes and removes, the home hidden, no
# privilege), whose conftest refuses to run anywhere else. Both tier folders must be there (a missing one fails the
# gate before anything runs). The gate prints each tier's pytest status, and then tools/no_xfail.py reads the tier's
# JUnit report and fails the gate on any test expected to fail, skipped, or marked xfail and passed there (a tier
# whose every module skipped at import, pytest's status 5, included: no test of the Spark tiers may be skipped or
# expected to fail), and on a report that holds no test case at all (nothing ran: only a tier that extra args selecting
# tests, -k or -m, selected nothing of may hold none). The Mac's test run must have run a test too (tools/no_xfail.py
# --ran-only). The lock is a flock that only serializes the runs that take it: this gate, the owner's benchmark scripts
# and, later, the package's benchmarks. spark-llm.sh does not take it, so the gate does not wait for a --speed or
# --cybench-run started with the Bash tool. The tests themselves keep off the Spark's real state, ports 8000-8002 and
# the model it may be serving; opening the lock creates ~/spark-llm/.bench.lock when it is missing (and fails when
# ~/spark-llm is), the one file the gate puts in the real state folder. Every tier must run a test (pytest's status 5
# fails it); with extra pytest args that select tests (-k, -m), a tier may select none, but a run that selects no test
# of either (for example `-- -k <expr>` matching only Mac tests) fails the gate; args that only report or stop early
# never excuse a tier. A run with -k or -m ends `gate: passed (<halves>, narrowed by -k/-m)`, never like a full run's
# `gate: passed (<halves>)`. Before the copy to the Spark, the gate names any untracked file under tests/ (a warning:
# the copy takes it along).
# The Mac runs every other test under tests/ (tests/conftest.py ties each tier to its folder; tests/spark is left out
# by addopts). With no option both halves run; extra pytest args go to every test run. Neither half passes on a
# PYTEST_ variable of the caller's environment (PYTEST_ADDOPTS, PYTEST_PLUGINS, ...), which could add args or plugins
# past the check below, nor what could bring one back or run other code (drop_injected_env): every `uv run` loads no
# env file (--no-env-file), the uv variables that name another env file, project or environment and every PYTHON*
# variable (PYTHONPATH, PYTHONOPTIMIZE, ...) are dropped, and every pytest run names its config file
# (-c pyproject.toml), so a stray pytest.ini or pytest.toml cannot replace it.
#
# Extra pytest args may only select or report: -k EXPR, -m EXPR, -x, -q, -v (-vv, -vvv), -rCHARS (not P or A),
# --tb=STYLE (not long), --maxfail=N, --durations=N (each word on its own; EXPR not empty and starting with neither -
# nor @, which pytest reads as a file of more args). None of them prints more values than pytest does by default, so a
# key a failing test holds stays out of the log: -l/--showlocals (locals), --tb=long (every frame's arguments), -s and
# -rP/-rA (the output of passing tests) are refused. So is --co/--collect-only, with which every run collects, runs
# nothing and passes. Anything else, a path above all (an empty word is one), is refused before either half runs, and
# again by the Spark part: the integration tier runs outside the parity tier's sandbox, so an arg that adds a path (a
# parity test, through a link or not), drops the conftests (--noconftest), loads or blocks a plugin (-p), or moves the
# rootdir or the config (--rootdir, -c, -o, --confcutdir) would let it run a parity test on the machine.
#
# Settings (the Spark's address is not committed):
#   SPARK_LLM_GATE_HOST           ssh destination of the Spark, for example user@host (needed by the Spark half)
#   SPARK_LLM_GATE_SSH_OPTS       extra ssh options, split on spaces
#   SPARK_LLM_GATE_LITERALS_FILE  optional file of secret values (one per line) the secret scan must not find; the
#                                 scan always also looks for the Spark's address and /home/<user>, <user>@ from
#                                 SPARK_LLM_GATE_HOST (the file must sit outside the repository, or be ignored)
#
# Works with the Mac's bash 3.2.
set -euo pipefail

REMOTE_DIR=spark-llm-pkg-test
REMOTE_UV_VERSION=0.13.12

usage() {
  printf 'usage: tools/gate.sh [--mac | --spark] [-- <extra pytest args>]\n' >&2
  exit 2
}

halves=both
while [ $# -gt 0 ]; do
  case $1 in
    --mac | --spark)
      [ "$halves" = both ] || usage
      halves=${1#--}
      ;;
    --) shift; break ;;
    -h | --help) sed -n '2,/^set -euo pipefail/p' "$0" | sed '$d'; exit 0 ;;
    *) usage ;;
  esac
  shift
done
pytest_args=("$@")

# check_pytest_args ARG...: status 2, naming the first arg, unless every one is an allowed form (see above).
# drop_injected_env: unset what could give a pytest run args, plugins or code check_pytest_args never saw: every
# PYTEST_ variable (PYTEST_ADDOPTS, PYTEST_PLUGINS, ...); UV_ENV_FILE, whose variables `uv run` loads after this
# (PYTEST_ADDOPTS among them; every uv run also passes --no-env-file); UV_PROJECT, UV_WORKING_DIR, UV_NO_PROJECT,
# UV_ISOLATED, UV_PROJECT_ENVIRONMENT and UV_NO_SYNC, which make `uv run` run another project's or environment's
# pytest, or one left unsynced; and every PYTHON* variable, which changes how Python runs the tests: PYTHONPATH, whose
# folders come before the venv's (a sitecustomize, a pytest of their own), PYTHONOPTIMIZE, which strips every assert
# pytest does not rewrite (the shared oracle-comparison helpers), PYTHONWARNINGS, PYTHONINSPECT, PYTHONSTARTUP and the
# rest. selects_tests ARG...: status 0 when the args select tests (-k EXPR, -m EXPR), so a tier may select none
# of its tests; the others (-q, -v, -x, -rCHARS, --tb, --maxfail, --durations) only report or stop early. Defined
# once, run here and sent ahead of the Spark part's script.
read -r -d '' ARGS_CHECK <<'CHECK' || true
drop_injected_env() {
  local name
  for name in $(compgen -e); do
    case $name in PYTEST_* | PYTHON*) unset "$name" ;; esac
  done
  unset UV_ENV_FILE UV_PROJECT UV_WORKING_DIR UV_NO_PROJECT UV_ISOLATED UV_PROJECT_ENVIRONMENT UV_NO_SYNC
}
selects_tests() {
  local word
  for word in "$@"; do  # an EXPR never starts with - (check_pytest_args), so a -k or -m word is the option
    case $word in -k | -m) return 0 ;; esac
  done
  return 1
}
check_pytest_args() {
  local ok word
  while [ $# -gt 0 ]; do
    ok=0 word="'$1'"  # refused unless a form below accepts it: an empty word, for one, is not accepted
    case $1 in
      -k | -m)
        if [ $# -ge 2 ]; then
          word="'$1' '$2'"
          # Not an option (-...) nor a file of more args: pytest's parser reads any word starting with @ as one
          # (fromfile_prefix_chars="@"), the value of an option included.
          case $2 in "" | -* | @*) ;; *) ok=1 ;; esac
          shift
        fi
        ;;
      -x | --exitfirst | -q | --quiet | -v | -vv | -vvv | --verbose)
        ok=1
        ;;
      -r?*) case ${1#-r} in *[!a-zA-Z]* | *[PA]*) ;; *) ok=1 ;; esac ;;  # P, A: the output of passing tests
      --tb=auto | --tb=short | --tb=line | --tb=native | --tb=no) ok=1 ;;
      --maxfail=?* | --durations=?*) case ${1#*=} in *[!0-9]*) ;; *) ok=1 ;; esac ;;
    esac
    if [ "$ok" != 1 ]; then
      printf 'gate: refused pytest argument %s: extra args may only be -k EXPR, -m EXPR, -x, -q, -v,' "$word" >&2
      printf ' -rCHARS (not P or A), --tb=STYLE (not long), --maxfail=N or --durations=N' >&2
      printf ' (tools/gate.sh --help)\n' >&2
      return 2
    fi
    shift
  done
}
CHECK
eval "$ARGS_CHECK"
check_pytest_args ${pytest_args[@]+"${pytest_args[@]}"} || exit 2

cd "$(dirname "$0")/.."

failed() {
  printf '\ngate: FAILED: %s\n' "$1" >&2
  exit 1
}

# step NAME CMD...: run CMD; stop the gate, naming the step, when it fails.
step() {
  local name=$1
  shift
  printf '\n== gate: %s\n' "$name"
  "$@" || failed "$name"
}

# scan_literals FILE: write to FILE the values the secret scan must never find: the Spark's address and the forms of
# its user name that name the machine (/home/<user>, <user>@; a bare short name would match ordinary words), from
# SPARK_LLM_GATE_HOST (user@host, or ssh://user@host:port), then every line of SPARK_LLM_GATE_LITERALS_FILE.
scan_literals() {
  local out=$1 dest=${SPARK_LLM_GATE_HOST:-} user="" address
  dest=${dest#ssh://}
  if [ -n "$dest" ]; then
    case $dest in *@*) user=${dest%%@*}; address=${dest#*@} ;; *) address=$dest ;; esac
    case $address in
      \[*\]*) address=${address#\[}; address=${address%%\]*} ;;  # [IPv6] or [IPv6]:port
      *:*:*) ;;                                                    # a bare IPv6 address
      *:*) address=${address%:*} ;;                                # host:port
    esac
    printf '%s\n' "$address" >>"$out"
    if [ -n "$user" ]; then printf '%s\n' "/home/$user" "$user@" >>"$out"; fi
  else
    echo "gate: SPARK_LLM_GATE_HOST is not set: the secret scan does not look for the Spark's address" >&2
  fi
  if [ -n "${SPARK_LLM_GATE_LITERALS_FILE:-}" ]; then
    cat -- "$SPARK_LLM_GATE_LITERALS_FILE" >>"$out" ||
      failed "cannot read SPARK_LLM_GATE_LITERALS_FILE ($SPARK_LLM_GATE_LITERALS_FILE)"
  fi
}

# no_em_dash: grep -rn for an em dash (U+2014, written as its UTF-8 bytes) in the docs: status 0 when it finds none, 1
# when it finds one (each printed as file:line:text) or cannot read a doc (grep's status 2: a doc missing).
no_em_dash() {
  local status=0
  grep -rn $'\xe2\x80\x94' README.md docs CONTRIBUTING.md CHANGELOG.md || status=$?
  case $status in
    1) return 0 ;;
    0) echo "gate: the lines above hold an em dash: use a colon, a comma or parentheses" >&2 ;;
  esac
  return 1
}

mac_half() {
  # Nothing of the caller's environment adds to the unit run (as on the Spark: gate_remote).
  drop_injected_env
  # The literals live in a mode-600 file outside the repository (the scan refuses one git could commit), removed
  # when the gate ends, whatever happens; so does the folder of the test run's JUnit report.
  GATE_LITERALS=$(umask 077 && mktemp "${TMPDIR:-/tmp}/spark-llm-gate-literals.XXXXXX")
  GATE_REPORTS=$(mktemp -d "${TMPDIR:-/tmp}/spark-llm-gate-reports.XXXXXX")
  trap 'rm -f "$GATE_LITERALS"; rm -rf "$GATE_REPORTS"' EXIT
  scan_literals "$GATE_LITERALS"
  local run=(uv run --frozen --no-env-file) report=$GATE_REPORTS/junit-unit.xml
  step "uv sync --locked (the lockfile matches pyproject.toml)" uv sync --locked
  step "ruff check" "${run[@]}" ruff check
  step "ruff format --check" "${run[@]}" ruff format --check
  step "mypy" "${run[@]}" mypy
  # Every test except the two Spark tiers, whatever its folder; addopts leaves out tests/spark. It must have run a
  # test, whatever emptied it (no_xfail.py --ran-only).
  step "tests (all but tests/integration and tests/parity)" "${run[@]}" pytest -c pyproject.toml tests \
    --ignore=tests/integration --ignore=tests/parity --cov=spark_llm --cov-report=term-missing \
    --junitxml="$report" ${pytest_args[@]+"${pytest_args[@]}"}
  step "the tests ran (tools/no_xfail.py --ran-only)" \
    "${run[@]}" python -I tools/no_xfail.py tests "$report" 0 --ran-only
  step "secret scan" "${run[@]}" python -I tools/secret_scan.py --literals-file "$GATE_LITERALS"
  # The docs: every link inside the repository leads somewhere, every table row and number of the README at
  # ORACLE_COMMIT (the Bash tool's results) is in README.md or docs/, unchanged and in its sentence, and no doc holds
  # an em dash.
  step "links (tools/check_links.py)" "${run[@]}" python -I tools/check_links.py
  step "README numbers (tools/readme_numbers/)" "${run[@]}" python -I tools/readme_numbers
  step "no em dash in README.md, docs, CONTRIBUTING.md and CHANGELOG.md" no_em_dash
  # Offline: tests/oracle/ against the files at ORACLE_COMMIT, and those against origin/main's Bash tools as origin/main
  # already is here (fetch first to compare with GitHub's main), followed along its own commits; the wrappers are never
  # compared.
  step "oracle drift (tests/oracle/ is ORACLE_COMMIT's, and origin/main's Bash tools are the same)" \
    "${run[@]}" python -I tools/oracle_drift.py --against origin/main
}

# The part that runs on the Spark, fed to `bash -s` over ssh. Everything is inside one function, called on the
# last line with stdin from /dev/null, so no command in it can read the rest of the script from stdin.
read -r -d '' REMOTE_SCRIPT <<'REMOTE' || true
set -euo pipefail
gate_remote() {
  local dir=$HOME/$1 want_uv=$2 uv=$HOME/.local/bin/uv lock=$HOME/spark-llm/.bench.lock
  shift 2
  # Before anything runs: the extra pytest args only select or report (check_pytest_args, sent ahead of this script),
  # and no environment adds args or plugins to the integration run (the parity run's environment is cleared anyway).
  check_pytest_args "$@" || return 2
  drop_injected_env
  cd "$dir"
  # Both tiers have landed: a tier folder the copy lacks (moved, renamed or deleted in the working tree) fails the
  # gate, which would otherwise pass without it.
  local tier
  for tier in tests/integration tests/parity; do
    if [ ! -d "$tier" ]; then
      echo "gate: $tier is missing" >&2
      return 1
    fi
  done

  local have_uv
  have_uv=$("$uv" --version) || { echo "gate: cannot run $uv" >&2; return 1; }
  have_uv=${have_uv#uv }
  have_uv=${have_uv%% *}
  if [ "$have_uv" != "$want_uv" ]; then
    echo "gate: the Spark has uv $have_uv at $uv; the gate needs $want_uv" >&2
    return 1
  fi

  # The benchmark lock: it serializes the gate with the other runs that take it (the owner's benchmark scripts and,
  # later, the package's benchmarks); spark-llm.sh does not. Opened for append: the lock file is never truncated,
  # even while another holder has it.
  exec 9>>"$lock"
  if ! flock -n 9; then
    echo "gate: waiting for the benchmark lock $lock"
    flock 9
  fi
  echo "gate: holding the benchmark lock $lock"

  # The test venv runs on a uv-managed CPython, never on or over the system Python: only-managed makes uv skip every
  # interpreter it did not install itself, and automatic lets it download the managed one it lacks (a SHA-256
  # verified archive unpacked under `uv python dir`, kept between runs). `uv sync` does that download without
  # adding python3.15 shims to ~/.local/bin, as `uv python install` would. The version is the one the Mac uses.
  local want_py
  want_py=$(tr -d '[:space:]' <.python-version)
  [ -n "$want_py" ] || { echo "gate: .python-version is empty" >&2; return 1; }
  export UV_PYTHON_PREFERENCE=only-managed UV_PYTHON_DOWNLOADS=automatic
  echo "== gate: uv sync (Spark, uv $have_uv, uv-managed CPython $want_py)"
  "$uv" sync --frozen --python "$want_py"
  local py_dir py_version py_base
  py_dir=$("$uv" python dir)
  py_version=$(.venv/bin/python -I -c 'import platform; print(platform.python_version())')
  py_base=$(.venv/bin/python -I -c 'import sys; print(sys.base_prefix)')
  case $py_base in
    "$py_dir"/*) ;;
    *) echo "gate: the test venv runs on $py_base, not on a uv-managed Python under $py_dir" >&2; return 1 ;;
  esac
  case $py_version in
    "$want_py" | "$want_py".*) ;;
    *) echo "gate: the test venv runs Python $py_version, not the $want_py of .python-version" >&2; return 1 ;;
  esac
  echo "gate: Spark test interpreter: CPython $py_version, uv-managed, $py_base"

  # The integration run, outside the sandbox, is given tests/integration and nothing else: no link in it may lead out.
  if [ -n "$(find tests/integration -type l -print -quit 2>/dev/null)" ]; then
    echo "gate: tests/integration holds a symbolic link; its run is outside the sandbox and must reach nothing else" >&2
    return 1
  fi

  local ports port vg_port sg_port
  ports=$(/usr/bin/python3 -I -c '
import socket
socks = [socket.socket() for _ in range(3)]
for s in socks:
    s.bind(("", 0))
print(" ".join(str(s.getsockname()[1]) for s in socks))
')
  read -r port vg_port sg_port <<<"$ports"
  # GATE_WORK holds the integration tier's SPARK_LLM_HOME; SANDBOX_WORK is the parity tier's scratch folder, the one
  # host folder its sandbox can write. Both go when this script ends, whatever happened.
  GATE_WORK=$(mktemp -d)
  SANDBOX_WORK=$(mktemp -d)
  trap 'rm -rf "$GATE_WORK" "$SANDBOX_WORK"' EXIT
  mkdir "$GATE_WORK/home"
  # A tier may select no test (pytest's status 5, a report with no test case) only when the extra args select tests:
  # no_xfail.py --narrowed, and the status-5 rule below. Args that only report or stop early never let a tier that
  # collects nothing by itself through.
  local status results=() failed=0 ran=0 report narrowed=()
  if selects_tests "$@"; then narrowed=(--narrowed); fi
  for tier in tests/integration tests/parity; do
    status=0
    case $tier in
      tests/integration)  # outside the sandbox: it needs Docker and its local stand-ins
        echo "== gate: $tier (every test in it)"
        echo "SPARK_LLM_HOME=$GATE_WORK/home PORT=$port VG_PORT=$vg_port SG_PORT=$sg_port"
        report=$GATE_WORK/junit-integration.xml
        SPARK_LLM_HOME=$GATE_WORK/home PORT=$port VG_PORT=$vg_port SG_PORT=$sg_port \
          "$uv" run --no-env-file --no-sync pytest -c pyproject.toml "$tier" \
          --junitxml="$GATE_WORK/junit-integration.xml" "$@" || status=$?
        ;;
      tests/parity)  # inside the OS sandbox; the benchmark lock's descriptor stays out of it
        echo "== gate: $tier (every test in it, in the OS sandbox of tools/parity_sandbox.sh)"
        echo "scratch folder $SANDBOX_WORK, PORT=$port VG_PORT=$vg_port SG_PORT=$sg_port"
        report=$SANDBOX_WORK/junit-parity.xml
        PORT=$port VG_PORT=$vg_port SG_PORT=$sg_port \
          "$dir/tools/parity_sandbox.sh" "$SANDBOX_WORK" "$py_dir" -- \
          "$dir/.venv/bin/pytest" -c pyproject.toml "$tier" --junitxml="$SANDBOX_WORK/junit-parity.xml" "$@" 9>&- ||
          status=$?
        ;;
    esac
    results+=("$tier: pytest status $status")
    # No test of a Spark tier may be expected to fail, skipped or marked xfail, a tier skipped whole (status 5)
    # included, and a tier must have run a test unless the extra args narrowed it to none
    case $status in
      0 | 5)
        "$dir/.venv/bin/python" -I "$dir/tools/no_xfail.py" "$tier" "$report" "$status" \
          ${narrowed[@]+"${narrowed[@]}"} || {
          results+=("$tier: tools/no_xfail.py found tests expected to fail or skipped, or no test run")
          failed=1
        }
        ;;
    esac
    case $status in
      0) ran=1 ;;
      5)  # no test ran: only extra args that select tests may deselect a whole tier
        if [ ${#narrowed[@]} -eq 0 ]; then
          echo "gate: $tier ran no test (pytest status 5)" >&2
          failed=1
        fi
        ;;
      *) failed=1 ;;
    esac
  done
  echo "== gate: Spark tiers"
  printf 'gate: %s\n' "${results[@]}"
  if [ "$failed" = 0 ] && [ "$ran" = 0 ]; then  # the folders exist, so the selecting args deselected every test
    echo "gate: no integration or parity test ran (pytest status 5) although both tier folders exist" >&2
    return 5
  fi
  [ "$failed" = 0 ]
}
gate_remote "$@" </dev/null
REMOTE
REMOTE_SCRIPT="$ARGS_CHECK"$'\n'"$REMOTE_SCRIPT"

# warn_untracked_tests: name the untracked files under tests/ (not ignored), which the copy to the Spark takes along
# with the rest of the working tree: an untracked conftest.py there could change what a tier runs. A warning, not a
# refusal; outside a git checkout it names none.
warn_untracked_tests() {
  local untracked
  untracked=$(git ls-files --others --exclude-standard -- tests 2>/dev/null) || return 0
  [ -n "$untracked" ] || return 0
  printf '\ngate: warning: untracked files under tests/, copied to the Spark with the working tree:\n' >&2
  printf '%s\n' "$untracked" | sed 's/^/  /' >&2
}

spark_half() {
  local host=${SPARK_LLM_GATE_HOST:-}
  if [ -z "$host" ]; then
    failed "SPARK_LLM_GATE_HOST is not set, so the Spark tiers (integration, parity) did not run;\
 set it, or pass --mac to run only the Mac half"
  fi
  local ssh_opts=()
  read -r -a ssh_opts <<<"${SPARK_LLM_GATE_SSH_OPTS:-}"
  # An exact copy: whatever is not in the working tree is deleted there, ignored files and caches included. That
  # takes the Spark's .venv too (an rsync protect rule is not honored by macOS's openrsync); uv rebuilds it from its
  # cache in about a second.
  warn_untracked_tests
  step "copy the working tree to the Spark (~/$REMOTE_DIR)" \
    rsync -a --delete --delete-excluded -e "ssh ${SPARK_LLM_GATE_SSH_OPTS:-}" \
    --exclude-from=.gitignore --exclude=/.git/ --exclude=.venv/ --exclude=__pycache__/ --exclude=.mypy_cache/ \
    --exclude=.ruff_cache/ --exclude=.pytest_cache/ --exclude=.coverage ./ "$host:$REMOTE_DIR/"
  local remote_cmd="bash -s -- $REMOTE_DIR $REMOTE_UV_VERSION" arg
  for arg in ${pytest_args[@]+"${pytest_args[@]}"}; do
    remote_cmd+=" $(printf '%q' "$arg")"
  done
  step "Spark tiers" ssh ${ssh_opts[@]+"${ssh_opts[@]}"} "$host" "$remote_cmd" <<<"$REMOTE_SCRIPT"
}

case $halves in
  mac) mac_half ;;
  spark) spark_half ;;
  both) mac_half; spark_half ;;
esac
# A run whose extra args select tests (-k, -m) says so, since a tier may then have selected none of its tests.
narrowing=""
if selects_tests ${pytest_args[@]+"${pytest_args[@]}"}; then narrowing=", narrowed by -k/-m"; fi
printf '\ngate: passed (%s%s)\n' "$halves" "$narrowing"
