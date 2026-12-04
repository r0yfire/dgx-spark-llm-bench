# Parity tests

The package must do what the Bash tools do. This tier proves it by running both on the same scenarios: the Bash
oracle (`tests/oracle/spark-llm.sh` and `aider-polyglot.sh`, frozen byte for byte) and the package, each on its own
copy of a state folder materialized on real disk, with every side effect stubbed. For every case the two traces (what
each tool ran, launched and requested), the changes to the tree, the output and the exit status must match, after
normalization and apart from the listed intentional differences.

It runs in the Spark half of the gate (bash 5, GNU tools, `/proc`):

```
tools/gate.sh --spark                       # every integration and parity test
tools/gate.sh --spark -- -k test_harness    # the harness's own tests
tools/gate.sh --spark -- -k "installed-default-start"
```

## How a case runs

A case (`cases.py`) is a scenario, a variant (environment), an action with its arguments (a build for `start` and
`install`), dry run or not, and a locale (`en_US.UTF-8`, the Spark's, or `C`). For each side, `harness.prepare`:

1. materializes the scenario (`materialize.py`) into a case folder of its own: the state folder (`{BASE}`), a home
   folder (`{HOME}`), a working folder (`{WORK}`, with two files so an unquoted `*` matches something), sparse files of
   the right size, real symlinks, modes and times;
2. compiles the world (`world.py`): the answer to every command and HTTP request the case can make;
3. writes the stubs: `bin/stubs/` (docker, git, curl, sleep, date, df, ss, pgrep, pkill, python3, ...), `bin/tools/`
   (the allowed real tools: text tools and read-only file tools; the writing ones behind `stubs/guard.sh`), and the
   executables the tools call by path inside the tree (engine interpreters, recipe scripts), all sourcing
   `stubs/stub.sh`;
4. starts the scenario's running servers as harness dummy processes.

Then `bash_runner.sh` runs the oracle function (or, for Aider, the whole script with its own arguments) with that
environment and nothing else, and `package_runner.run` runs `spark-llm` in this process through `cli.main(argv,
env=..., ports=...)`. Both sides' programs hit the same stubs, so one implementation answers both. `compare.py` then
compares the two `trace.Result`s.

The trace record kinds (`exec`, `launch`, `http`, `sleep`) and their fields are described in `trace.py`; the record
files' format in `stubs/helpers.py`; the world's tables in `world.py`. The tree both sides are compared on is the
state folder, the home folder, the working folder and the run's TMPDIR. A dummy's PID and start time are masked only
where the tools print them (`pid N`, `session N`, `-s N`, a PID file), never elsewhere. `test_harness_sides.py`
checks that each record kind comes out the same from both producers for the same call.

## Safety

The parity tier runs on the Spark while it may be serving a model.

- PATH holds only the stubs and the allowed tools. A command that is neither is caught by the runner's
  `command_not_found_handle` and fails the case; it never falls through to the machine.
- HOME, SPARK_LLM_HOME and TMPDIR are inside the case folder. Every case-folder check, on both sides, is made twice:
  on the path as written (no `..`) and physically, once every link on the way is followed, so a link made inside
  the case folder that points out cannot carry a write, a log, a working folder, a PID file or a program out. Making
  such a link is allowed (the oracle links snapshot files to `/src/...` on purpose); writing through it is not.
- The tools that write or could write (`stubs/guard.sh`) fail closed: each has an allow-list of the options the two
  oracles use and refuses any other dash word. The writers (mkdir -p; rm -f/-r; mv -f; cp -r/-R/-a/-p/-f; ln
  -s/-f/-n; touch; tee -a; chmod with a mode that does not start with `-`, -R; mktemp with no template, -d) check
  every path they write, so -t/--target-directory, --reference, a template, -p/--tmpdir and `chmod -w` are refused.
  find only reads (no -delete, -exec, -execdir, -ok, -okdir, -fprint*, -fls), sort writes no file (no -o, -T,
  --compress-program), sed has no -i or -f and runs under `--sandbox` (no w, W, r or e), awk (gawk) takes only -F
  and -v and runs under `--sandbox` (no system(), pipes or redirections). uniq and realpath are not allowed at all.
  The package side's file adapter (`GuardedFiles`) makes the same checks for every change.
- The package side runs only what resolves inside the case folder (`GuardedCommands`): an absolute program elsewhere,
  a program reached through a link that points out (the allowed tools' own links excepted), or a name its PATH does
  not find there runs nothing, and neither does a run whose folder or log is outside (checked before the log is
  opened). The `env` and `timeout` stubs (both sides) run another program only when it resolves inside the case
  folder with the folder and PATH they would give it, and fail closed on the rest: `-i` or unsetting PATH leaves no
  search path, `-S` and any option they do not know are refused. A launch whose PID file, log or folder is outside the
  case folder is refused on both sides.
- `python3 -` and `python3 -c` (the oracle's heredocs, which the world runs as the real python3, unsandboxed) are the
  oracle's only: on the package side the python3 stub refuses any run whose program comes from stdin or `-c`.
- Each refusal is a harness error.
- Nothing opens a socket: curl to the model server and the package's HTTP port are answered from the world; the
  package side's `socket.connect` raises for the whole run. Ports 8000-8002 are only numbers in argv.
- Native launches are recorded and replaced by dummy processes (`stubs/helpers.py`), whose command line holds the
  launched argv so the tools' own `/proc` checks find their markers. The oracle's launch record holds the environment
  its server would get, printed by the real `env -0` after the oracle's own scrub_env (not the recorder's own:
  CPython adds `LC_CTYPE` under the C locale). `pkill` and `pgrep` are stubs, so neither tool
  signals anything. The harness kills only its own dummies, checking PID, start time and their command line, and a
  dummy exits by itself once its case folder is gone.
- The API key is generated at run time, per side, and normalized to `{KEY}` in every record; a record keeps the value
  of an environment variable only when it is on an allow-list (`stubs/helpers.py`), so a credential in a variant is
  kept by name only.
- `/usr/local/cuda` is the one machine path the oracle reads (ps_install's nvcc): the runner points that line at the
  case's `machine/` folder (a scenario fact, kit `machine-cuda`), and the package side's file adapter does the same.

## Harness faults

A fault of the harness itself fails the case, even while its owner has not landed: an unlisted command, a query the
world cannot answer (oracle side), a refused path or program, the effects of a world answer that cannot be applied,
a launch recorder or dummy that fails, and any exception in the package side's own adapters (`WorldHttp`,
`WorldClock`, the launch recorder). Each is a `harness:` line in the side's `errors`, and `Result.check` raises
`HarnessError`, which a strict xfail (`raises=ParityMismatch`) does not absorb (`test_harness_sides.py` proves it
with a pytester run of a case marked as not landed).

## Owners and expected failures

Every case has one owner: the task whose landing makes it pass, the latest task its path through the oracle needs
(`cases.owner`). Until its owner is in `cases.LANDED`, a case is `xfail(strict=True, raises=ParityMismatch)`:

- it may fail only with a parity mismatch: a harness error (an unlisted command, a query the world cannot answer, a
  stray write, a hang) fails the run even for such a case;
- if it passes, strict XPASS fails the run: either its owner has landed (add the task to `LANDED`) or its owner is
  wrong (correct it in `cases.owner`).

When a task lands, it adds its number to `LANDED`, and every case it owns must pass.

## Adding to it

- **A scenario**: a file in `scenarios/` naming kits (`kits.toml`) and adding entries, images, containers, running
  servers, answers or HTTP answers on top. A scenario where a build is installed must be installed for the oracle's
  own `missing_for` (see `test_installed_scenario_is_installed_for_the_oracle`).
- **A world answer**: in `world.py` (a fact every case needs) or in the scenario (`answers`). Write argv, folders and
  stdin as the stub sees them: normalized (`{BASE}`, `{TS}`, `{HOSTIP}`...). An answer that changes the tree lists its
  effects as kits or entries; both sides apply them the same way.
- **A variant**: `cases.VARIANTS`, with the builds and actions the variable affects only. One invalid value per
  variant (`test_no_variant_sets_two_invalid_engine_values`).
- **An intentional difference**: `differences.toml`, then regenerate `INTENTIONAL_DIFFERENCES.md` with
  `uv run python -c "from tests.parity import compare; open('tests/parity/INTENTIONAL_DIFFERENCES.md', 'w').write(compare.differences_markdown())"`
  (`test_intentional_differences_are_machine_readable_and_listed` checks they agree).
- **The package's command line**: `Case.package_argv` maps each action to the design's `spark-llm` commands (global
  options first). The task that adds a command adjusts it if its options differ.

## Speed

On the Spark, the whole tier (772 cases and the harness tests) takes about 3 minutes; the oracle side costs about
0.2 s a case. There is no cache of the oracle side.
