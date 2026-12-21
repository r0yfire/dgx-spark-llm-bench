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
compares the two `trace.Result`s. In a menu case, the oracle's menu runs each action as a new run of the script
(`self`), which goes through `bash_runner.sh` too: SELF is the case folder's `oracle-self.sh` wrapper, which runs the
oracle's argument parser there as `parity_cli`, after the same definitions and with the same overrides; the package's
menu runs each action in its own `cli._run` inside the menu's process, on the same environment and adapters. Neither
side runs the repository's root wrappers (`spark-llm.sh`, `aider-polyglot.sh`, which read the old flags and run
`uv run --frozen ... spark-llm` with the package's command): `tests/unit/test_wrappers.py` and
`tests/integration/test_wrappers_bash.py` check that they read the flags as the oracle's parsers do and run these
command lines.

The trace record kinds (`exec`, `launch`, `http`, `sleep`) and their fields are described in `trace.py`; the record
files' format in `stubs/helpers.py`; the world's tables in `world.py`. The tree both sides are compared on is the
state folder, the home folder, the working folder and the run's TMPDIR. A dummy's PID and start time are masked only
where the tools print them (`pid N`, `session N`, `-s N`, a PID file), never elsewhere. The number of the size `du -sh`
prints for a path of the state folder (status's disk lines, cleanup's usage) is masked as `{DU}` on both sides
(trace.du_sizes_masked: `80K` is `{DU}K`; its unit and the path stay, so a du run with other options, `du -s` with no
unit, still fails the case): it counts the blocks the file system gives the materialized tree, which are not the same
on every run. On the Spark's ext4 the same tree, written in the same order, sometimes gets one block more
in a folder of a few blocks: the folder's blocks fell in more pieces than the 4 extents its inode holds, so it needs a
block of extent tree too (its size, st_size, is the same; checkpoint 4, ruling CP4-3). The sizes add nothing to the
comparison: both sides start from the same materialized tree, du runs before cleanup changes anything and status
changes nothing, and every file a run adds, removes or changes is compared with its size by the tree comparison
(test_du_sizes.py shows a real tree difference, and a du without `-h`, still fail the case). The one block more could
still show as a unit if a path's size sat at a unit's edge (`1020K` on one side, `1.0M` on the other); no scenario's
path is within a few blocks of one (the largest, the recorded `spark` scenario's state folder and its biggest entry,
are about 1.5M and 1.1M). `test_harness_sides.py`
checks that each record kind comes out the same from both producers for the same call.

## Safety

The parity tier runs on the Spark while it may be serving a model.

- The whole tier runs inside an OS sandbox (`tools/parity_sandbox.sh`, started by `tools/gate.sh --spark` under the
  benchmark lock; the integration tier runs outside it), so nothing either tool runs can reach the machine, whatever
  it does: bwrap (`/usr/bin/bwrap` under passwordless `/usr/bin/sudo`, since unprivileged namespaces are blocked
  there) gives it a network namespace of its own (only `lo`: ports 8000-8002, the host's addresses and everything
  else are out of reach), a PID namespace of its own (no host process is visible or can be signaled), its own IPC and
  UTS namespaces and a new session; the whole host read-only, with a private `/tmp`, `/dev` and `/proc`, `/run` hidden
  (Docker's socket, D-Bus, the user's systemd), and the home hidden but for uv's Python folder (read-only) and the
  repository, which is the run's scratch copy (the gate's `.venv` over it read-only); the one writable host folder is
  a scratch folder the gate makes per run and removes after it. Still as root, `/usr/bin/unshare --mount
  --propagation private` makes every mount private (bwrap leaves them slaves of the host's, so a file system the host
  mounted during the run would appear inside, writable). `/usr/bin/setpriv` then runs pytest as the gate's user with
  no supplementary group (so no docker group), no capability and no_new_privs, with a cleared environment. Every
  program of that chain is named by its absolute path, never found through PATH.
- `conftest.py` checks each of these properties for real as soon as it is loaded (`pytest_configure`, whatever path,
  link or selection reached the tier, before any of its modules is imported) and fails the session (a usage error,
  or a collection error for `tests/parity` when a run reaches it from a folder above; never a skip) when one is
  missing, so the tier does not run outside the sandbox; `test_sandbox.py` proves each one again as a test (it fails
  when its property does not hold), against a canary the sandbox script starts on the host (a listener on every host
  address, a process of the same user), and runs copies of the tier through its own path and through a link to see
  them refused. Only a deliberate `--noconftest` skips that check, which is why the gate refuses it.
- The gate passes on only extra pytest args that select or report (`-k EXPR`, `-m EXPR`, `-x`, `-q`, `-v`,
  `-rCHARS` but P and A, `--tb=STYLE` but long, `--maxfail=N`, `--durations=N`; EXPR neither empty nor starting with
  `-` or with `@`, which pytest reads as a file of more args); it refuses `-s`, `-l`, `-rP`, `-rA` and `--tb=long`,
  which print locals and the output of passing tests, where a key can be, and `--co`/`--collect-only`, with which every
  run collects, runs nothing and passes. Neither half passes on a `PYTEST_` variable of the caller's environment
  (`PYTEST_ADDOPTS`, `PYTEST_PLUGINS`, ...), which could add args past that check, nor on what could bring one back
  or run other code: every `uv run` of the gate loads no env file (`--no-env-file`; `UV_ENV_FILE` is dropped too),
  `UV_PROJECT`, `UV_WORKING_DIR`, `UV_NO_PROJECT`, `UV_ISOLATED`, `UV_PROJECT_ENVIRONMENT`, `UV_NO_SYNC` and
  every `PYTHON*` variable (`PYTHONPATH`; `PYTHONOPTIMIZE`, which strips the asserts pytest does not rewrite;
  `PYTHONWARNINGS`, ...) are dropped, and every pytest run names its config file (`-c pyproject.toml`), so a stray
  `pytest.ini` or `pytest.toml` cannot replace it. It checks them on the Mac and
  again on the Spark before anything runs, and gives the integration run (outside the sandbox) only
  `tests/integration`, which may hold no link: a path (an empty word is one), `@FILE`, `--noconftest`, `-p`,
  `--rootdir`, `-c` or `-o` there could run a parity test on the machine.
  `tests/unit/test_parity_sandbox.py` checks those refusals and the sandbox's command line on the Mac. The guards
  below stay as the loud layer: an escape attempt is still a `harness:` error and fails the case.
- PATH holds only the stubs and the allowed tools. A command that is neither is caught by the runner's
  `command_not_found_handle` and fails the case; it never falls through to the machine. Every stub, guard wrapper and
  stub node starts as `#!/bin/bash -p`, so a `BASH_ENV`, `ENV` or exported function (`BASH_FUNC_name%%`) in the
  environment a tool passes runs nothing it wrote.
- HOME, SPARK_LLM_HOME and TMPDIR are inside the case folder, and a tool may change only those three and its working
  folder (`materialize.Side.writable`). The rest of the case folder is the harness's own (`stub.conf`, `side.json`,
  `world/`, `bin/` with its stubs, tool links and guards, `errors`, `runner.conf`, `trace/`, `state/`, `pids`, `made`,
  `machine/`, the run's `in`, `out` and `err`) and read-only to both tools: a write there could turn a guard off.
- Every such check, on both sides, is made twice: on the path as written (no `..`) and physically, once every link on
  the way is followed, so a link made inside the case folder that points out (or at the harness's own files) cannot
  carry a write, a log, a working folder, a PID file or a program there. Making such a link is allowed (the oracle
  links snapshot files to `/src/...` on purpose); writing through it is not. The physical test compares with the case
  folder's and the writable folders' physical paths as the harness laid them out, resolved once when it writes the
  case folder (the guards' `P_SIDE_REAL` and `P_TOPS_REAL`, `stubs/helpers.physical_tops`), never as they are now: a
  tool may remove a writable folder (the oracle removes its state folder) and make a link at its name, but nothing is
  written through that link unless it leads into a writable folder (a link from one writable folder into another is
  allowed; never out, to the case folder or to `bin/tools`). A world answer's effects
  (`materialize.write_nodes`, `remove_paths`) are held to the same folders, and the tree snapshot records a writable
  folder made a link as that link, without reading what it leads to.
- The tools that write or could write (`stubs/guard.sh`) fail closed: each has an allow-list of the options the two
  oracles use and refuses any other dash word. The writers (mkdir -p; rm -f/-r; mv -f; cp -r/-R/-a/-p/-f; ln -s with
  -f/-n; touch; tee -a; chmod with a mode that does not start with `-`, -R; mktemp with no template, -d) check every
  path they write, so -t/--target-directory, --reference, a template, -p/--tmpdir and `chmod -w` are refused. `ln`
  without `-s` is refused: neither oracle makes a hard link, and one to an outside file would carry every later write
  out past any path check. `ln -n` replaces the link it is given rather than following it. `cp` checks every path it
  writes: the destination, or in a folder `<folder>/<name>` of each source and, with -r/-R/-a, every path of the tree
  under it, through a link at each (cp writes a file through one) unless the source entry is a link it copies as a link
  (named without a trailing slash: `lk/` is the folder the link leads to, whose tree cp copies). find only reads (no
  -delete, -exec, -execdir, -ok, -okdir, -fprint*, -fls), sort writes no file (no -o, -T, --compress-program), sed has
  no -i or -f and runs under `--sandbox` (no w, W, r or e), awk (gawk) takes only -F and -v and runs under `--sandbox`
  (no system(), pipes or redirections). uniq and realpath are not allowed at all. The package side's file adapter
  (`GuardedFiles`) makes the same checks for every change. The curl stub writes no file for the model server but
  `/dev/null`.
- The package side runs only what the harness made (`GuardedCommands`, `stubs/helpers.runnable`): its stubs, its own
  tool links (a name of `harness.TOOLS` still linking `world.system_tool(name)`), its guards and the tree's stub nodes.
  Each is recorded when the harness writes it (`<case folder>/made`: its physical path and identity, device, inode and
  the SHA-256 of its bytes), so a file the package writes, copies, renames there or rewrites in place, any other link
  (one put into `bin/tools`, a tool's name linked elsewhere, a link to a stub), an absolute program elsewhere and a name
  its PATH does not find and a name looked up through a PATH with an empty or relative entry (the child's exec would
  read that entry against its own folder, not the one checked) run nothing; neither does a run whose folder is outside
  the case folder or whose log is not where a tool may write (checked before the log is opened). The `env` and `timeout`
  stubs (both sides) apply the same test to the program they would run, found with the folder and PATH they would give
  it, and fail closed on the rest: `-i` or unsetting PATH leaves no search path, `-S` and any option they do not know
  are refused. A launch whose PID file or log is not where a tool may write, or whose folder is outside the case folder,
  is refused on both sides.
- Each refusal is a harness error.
- Nothing opens a socket: curl to the model server and the package's HTTP port are answered from the world; the
  package side's `socket.connect` raises for the whole run. Ports 8000-8002 are only numbers in argv.
- Native launches are recorded and replaced by dummy processes (`stubs/helpers.py`), whose command line holds the
  launched argv so the tools' own `/proc` checks find their markers. The oracle's launch record holds the environment
  its server would get, printed by the real `env -0` after the oracle's own scrub_env (not the recorder's own:
  CPython adds `LC_CTYPE` under the C locale). `pkill` and `pgrep` are stubs, so neither tool
  signals anything. The harness kills only its own dummies, checking PID, start time and their command line, and a
  dummy exits by itself once its case folder is gone.
- The API key is generated at run time, per side, and normalized to `{KEY}` in every record, the tree and the output:
  the key in the side's state folder after the run, or, when the run removed the key file (`cleanup all` removes the
  whole state folder), the key it started with, read from the snapshot taken before it (`trace.started_key`); a key a
  run made and then removed itself stays as it is, so it shows. A record keeps the value of an environment variable
  only when it is on an allow-list (`stubs/helpers.py`), so a credential in a variant is kept by name only.
- `/usr/local/cuda` is the one machine path the oracle reads (ps_install's nvcc): the runner points that line at the
  case's `machine/` folder (a scenario fact, kit `machine-cuda`), and the package side's file adapter does the same.

## The recorded scenario

One scenario is recorded from the Spark (design, "Test-first and the parity tests", item 4; plan Task 8): a folder
`scenarios/<name>/` (`spark`) instead of a TOML file, which `scenario.load_recorded` reads. It is made in two steps,
and the oracle never runs outside the sandbox:

- **Step A**, `capture/record_spark.sh PLAN OUT`, runs on the Spark outside the sandbox and holds no oracle code: it
  only reads the machine, by the lists of `capture/plan.tsv` (written by `capture/plan.py` from the oracles' own
  constants: `uv run python -m tests.parity.capture.plan > tests/parity/capture/plan.tsv`, with bash 5). It lists
  the plan's paths with `find -printf` (lstat: type, the type a link leads to, size, mtime, mode, link target; a
  missing path is recorded as absent; a folder the plan lists whole that is a link is recorded as the link, and what
  is under it through it), reads with `head -c` the bytes of the small text files the plan's `content`
  patterns name (never a `secret` one: the key file, any `.env`, a Hugging Face token), looks up the tools `need`
  checks (`command -v`), records the plan's environment variables (a credential only as set), and runs the plan's
  read-only queries (`capture/ask.sh`: `timeout 60`, stdin from `/dev/null`, git with `GIT_OPTIONAL_LOCKS=0` and
  `core.fsmonitor` off), keeping their answers as each query's mode says (some keep only the exit status, an
  image's environment only its `PATH`-like lines, `hostname -I` only its first word). It runs from a plain ssh
  session (not a login shell), so `command -v` sees that session's PATH, not an interactive shell's; a tool on the
  owner's interactive PATH only is recorded as missing. It also asks `hostname` and `hostname -I` (every address),
  kept only in OUT's meta for the writer's checks (never in the scenario). Everything goes into OUT.
- `capture/stub_fidelity.sh OUT` asks the same queries again, the same way, and writes into `OUT/fidelity` whether
  each answer is still the recorded one.
- `capture/writer.py OUT scenarios/<name>` (on the Mac) writes the folder: `scenario.json` (environment, tools,
  absent paths, globs, key file), `tree.jsonl`, `answers.jsonl`, `fidelity.jsonl`. It replaces the state folder with
  `{BASE}`, the home with `{HOME}`, the Bash tool's checkout with `{REPO}`, the host's address with `{HOSTIP}` (and
  the gateway of `ip route get` with 192.0.2.1), `/usr/local/cuda` with the case's machine folder, and refuses to
  write anything that still names the machine: `/home/<user>`, `<user>@`, its host name, or any address step A saw
  but the host's (the route's `src`, which the oracle reads as the host's address and which is never rewritten, the
  gateway, a listener's address, every word of `hostname -I` when step A keeps them). Step A keeps those words from
  the next recording on: the committed `spark` recording predates it, and the review found no other address of the
  machine in it. It also refuses two listings of one path that disagree (a folder that changes while step A runs:
  the recording is then made again). The key file is left out (`api_key`: the harness writes a fresh key); another
  secret file gets a dummy text. The loader puts what was listed under a link where the link leads (a target outside
  the state folder and the home goes under `{HOME}/.spark-llm-link-targets`, the link made to lead there).
- **Step B** is the gate: `cases.recorded_cases` runs every action that applies on the recorded scenario, in the
  machine's recorded environment and locale, inside the sandbox. Its world (`world.build_world`) answers what the
  machine is (disk, memory, ports, address, Docker's images and containers, checkout heads) from the recording only,
  so a query step A did not record is a harness error; what a tool does (downloads, removals, runs, builds, engines'
  own programs) and what a run itself made stay the world's. The programs the tools run by path (the kits' stub
  nodes) are stub nodes there too; a checkout's head and state are where the git stub reads them.

Before the recording leaves the Spark, `tools/secret_scan.py --literals-file <mode-600 file holding the API key and
HF_TOKEN>` runs over it (the file is deleted after). `test_capture.py` checks the pieces against the oracle itself:
`plan.tsv` is `plan.py`'s output; the plan names every setting the oracles read; every machine query the oracle
makes (its trace, over every action on four scenarios) is in the plan and every plan query is made; every path an
oracle run's `set -x` trace names is read by step A, or under a folder step A reads that did not exist; step A and
`stub_fidelity.sh` run against a Spark-like case folder whose stubs answer them, the writer and the loader turn that
into a recorded scenario, and the oracle does exactly the same on it as on its source (but `du`'s sizes: step A
records only the files the oracle reads, and the bytes of only the small text files it reads); step A lists secret
files a `content` pattern names and reads none of their bytes; on every recorded scenario (the round trip's and each
committed one, `spark` included) the stubs answer every recorded query as recorded, and `fidelity.jsonl` holds every
answer as `same` (`stub_fidelity.sh`'s half, through the writer): together, the stubs answer as the machine does.

Known limits of a recording: a PID file names a process of the host, which the sandbox does not show (a recorded
native server reads as not running); `du` counts only the recorded files; a file whose bytes step A does not read is
a sparse file of its size; a link out of the state folder and the home leads to `{HOME}/.spark-llm-link-targets/...`
in the case (its target text differs from the machine's; what was under it is there, and it is still a link); a
folder that changes while step A runs makes the writer refuse the recording.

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

When a task lands, it adds its number to `LANDED`, and every case it owns must pass. Since Task 23 (Aider) every
owner has landed, so no case is expected to fail: `tools/no_xfail.py` runs in the gate on each Spark tier's JUnit
report and fails the gate on any expected failure or skip in `tests/parity` and `tests/integration` (a tier whose
every module skipped at import, pytest's status 5, included). It also fails on a test marked xfail that passed
(XPASS): pytest's report holds it as a plain pass, so `tests/conftest.py` records it on the test case as the
property `xpass`. And it fails on a report that holds no test case at all, whatever pytest's status (nothing ran);
the one exception is a run whose extra pytest args select tests (`-k EXPR`, `-m EXPR`: the gate then passes
`--narrowed`) that pytest ended with status 5, a tier those args selected no test of. Args that only report or stop
early (`-q`, `-v`, `-x`, `-rCHARS`, `--tb`, `--maxfail`, `--durations`) never excuse a tier that collects nothing.
Both tier folders must exist: a missing one fails the gate. The Mac's own test run must have run a test too
(`tools/no_xfail.py --ran-only` on its JUnit report; its tests may skip).

## Adding to it

- **A recorded scenario**: see "The recorded scenario"; a query or path step B reports unread goes into `plan.py`
  (and `plan.tsv`), which the owner approves before step A runs again.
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
  (`test_intentional_differences_are_machine_readable_and_listed` checks they agree). Scope what it tolerates to
  the cases its reason names with `actions` and `dry_run` (`compare.applies`; the comparator gets the case), so the
  same difference elsewhere is still reported. A transitional difference (one an engine task removes) says so in its
  reason. A pin the package has and the oracle lacks (Task 24: a build's or the drafter's revision, an image's digest,
  a tool's version) is a `pins` tolerance: it maps only that exact value, read from the declarations, back to the
  oracle's form (`compare.resolve_pin`), and the world answers the pinned form as it answers the oracle's
  (`world._downloads`, `world._pinned_images`, and the kits' images listed by both names).
  A pin both have that the package moved (Task 31: an engine's version, its tarball's SHA-256, a commit, a repository)
  is a `bump` pin: `{bump = "<SETTING>" or "<engine>:<pin>", oracle = "<the oracle's value, exactly>"}`, with `chars`
  for a value's first characters. The comparator reads the declared value as the oracle's everywhere
  (`compare.BumpPin`), and the package's side gets the oracle's scenario and world with the oracle's value read as the
  declared one (`bumps.py`), in every case: such an entry takes no `actions` or `dry_run`. The unit tests run the
  oracle at the declared values (`tests/unit/oracle_shell.py`); `tests/unit/test_parity_bumps.py` checks each pair.
  An image pin moved since the Spark was recorded keeps the image ID its tag has there in `world.BUMPED_IMAGE_IDS`.
  A message the package words differently on purpose is an `output` tolerance: one side's whole line, exactly, read
  as the other side's (`compare._swap_line`; Task 27's `aider-model-settings-message`).
  A build the package has and the oracle lacks (Task 32: a model added since v1.0.0) is an `added` pin,
  `{added = "<model>:<engine>"}` in `builds-added-since-v1`: the comparator drops the package's `spark-llm list` row
  and menu row for that build (`compare.AddedBuild`), and nothing else, so every other line of a list or menu is still
  compared. The build must be in the registry under its model's id (not an alias) and in no oracle row, and the
  pins go in registry order (model files by name, then models and builds as each file lists them), all checked by
  `tests/parity/test_harness_added.py`. The menu's last case reads one past the registry's last build
  (`cases._menu`).
- **The package's command line**: `Case.package_argv` maps each action to the design's `spark-llm` commands (global
  options first). The task that adds a command adjusts it if its options differ.

## Speed

On the Spark, the whole tier (922 cases, 99 of them on the recorded `spark` scenario, and the harness and capture
tests) takes about 5 minutes; the oracle side costs about 0.2 s a case on a synthetic scenario, about 1.6 s on `spark`
for a real start (it polls the port the serving model holds 60 times). There is no cache of the oracle side.
