# Intentional differences

Where the package does not do what the Bash oracle does, on purpose. Generated from `differences.toml`, the
file the parity comparator reads (`compare.py`); `test_harness.py` checks that this page matches it. Each
entry says what the comparator tolerates for it, and on which side.

## clock-not-date

`started` in .active.json (and the timestamped names of speed and Cybench results) come from the package's clock, where the oracle runs `date +%Y-%m-%dT%H:%M:%S%z` (and `date +%Y%m%d-%H%M%S`). The world's `date` answers and the package's clock give the same instant, which both sides' normalization masks as {TS}; only the oracle makes the `date` query.

Tolerated, on the bash side: `records {"argv0": "date", "kind": "exec"}`.

## http-client-no-proxy

The package's HTTP client (urllib, no proxy handler) never uses a proxy for its requests to the model server, where the oracle's curl honors http_proxy, all_proxy and ALL_PROXY for its local probes, and would send the API key through that proxy. The curl stub records the proxy curl would use; the package's requests have none.

Tolerated, on the bash side: `record_fields {"field": "proxy", "kind": "http"}`.

## scrub-env-invalid-name

An inherited variable whose name is not a valid shell identifier (for example `a.b=1`) survives the oracle's scrub_env (compgen -e does not list it, and unset would refuse it), so a native server the oracle starts gets it; the package's Environment.scrubbed keeps only the allow-list, so its servers do not.

Tolerated, on the bash side: `env_names {"kind": "launch", "pattern": "^(?![A-Za-z_][A-Za-z0-9_]*$)"}`.

## two-invalid-settings-order

With two invalid engine settings at once, the package reports the first in registry order (the engines' order, then each engine's declared settings), the oracle the first in check_options' own order. Nothing is tolerated: every parity variant sets at most one invalid value (test_no_variant_sets_two_invalid_engine_values).

Tolerated: nothing (the cases avoid it).

## bench-lock

The package takes a lock, {BASE}/.bench.lock (flock), for install, start and every benchmark, so two runs never overlap; the oracle has none. The lock file the package creates is not compared, in a real install, start, speed, parity, Cybench setup or run, or Aider setup, run or toolchain check only (speed, parity and Aider's run take it whenever the state folder is there, before .active is read, so a run that then finds no model leaves it too: benchmarks.speed, benchmarks.aider; Cybench's setup once its preflight made the state folder, its run once the checkout is found: benchmarks.cybench; Aider's setup once it made aider-bench/, its toolchain check once it made its run folder): a dry run takes no lock, and stop, status, cleanup, Cybench's summary and Aider's stats never take it (core.lock), so a lock file any of them left is reported.

Tolerated, on the package side, only in real `install`, `start`, `speed`, `parity`, `cybench-setup`, `cybench-run`, `aider-setup`, `aider-run` and `aider-toolchains` cases: `tree "{BASE}/.bench.lock"`.

## oracle-mktemp-leak

aider-polyglot.sh's --run makes its model settings in a temporary file (`tmp=$(mktemp)`, line 223) and then checks the settings (model_settings); when it refuses one (AIDER_THINKING, AIDER_EFFORT, AIDER_MAX_TOKENS, or a model it has no sampling for) it dies and leaves that file in TMPDIR. The package does not leave it. Tolerated: only that file, on the oracle's side: an added `tmp.` plus mktemp's ten random characters directly in the run's TMPDIR, in an Aider --run case only (a file the oracle leaves anywhere else is reported).

Tolerated, on the bash side, only in `aider-run` cases: `tree "{SIDE}/tmp/tmp.??????????"`.

## lock-held-env

While the package holds the benchmark lock (install, start, speed, parity, Cybench setup and run, Aider setup, run and toolchain check), every program it runs with the run's own environment also gets SPARK_LLM_LOCK_HELD=<its pid> (BenchLock.held_env), so a spark-llm run started under it does not wait for its own lock; the oracle has no lock. Cybench's programs (git, docker, timeout and run_task.sh) and Aider's (git, docker, and the tools its reports read with) get the run's own environment, so each gets it. speedtest.py gets the run's own environment with PATH less the package's own bin folder (python3-outside-package-bin), and the holder with it (Benchmark.held_env), as does the docker that runs Aider's benchmark container, with the key (and API_BASE) the oracle gives it. A program the package gives an explicit environment otherwise gets it exactly as given, with no SPARK_LLM_LOCK_HELD: native servers and recipe scripts their allow-listed environments (serve.sh's checked by tests/unit/test_engine_vllm_flash.py, run.sh's by tests/unit/test_engine_vllm_myllmbox.py: test_run_sh_never_gets_the_lock_holder_while_the_run_holds_the_lock), and the vLLM docker run the run's own environment plus VLLM_API_KEY. Tolerated: that one variable's name, on the package's program runs only, in a real install, start, speed, parity, Cybench setup or run, or Aider setup, run or toolchain check only (the runs that hold the lock): a stop, a status, a cleanup, a Cybench summary, Aider's stats or a dry run that passed it on is reported.

Tolerated, on the package side, only in real `install`, `start`, `speed`, `parity`, `cybench-setup`, `cybench-run`, `aider-setup`, `aider-run` and `aider-toolchains` cases: `env_names {"kind": "exec", "pattern": "^SPARK_LLM_LOCK_HELD$"}`.

## empty-key-file-mode

When the key file exists but is empty, the oracle's ensure_key writes the new key into it with a redirection (`( umask 077; python3 -c ... > "$KEYFILE" )`), which keeps the file's own mode (a 644 file stays readable by everyone, with the key in it); the package's ApiKey.ensure writes it with mode 600, as every new key file gets. Nothing is tolerated: no scenario holds an empty key file (each that has one holds a key, or none).

Tolerated: nothing (the cases avoid it).

## key-file-not-utf8

The oracle's api_key reads the key file's bytes (`k=$(<"$KEYFILE")`), so a key file that is not UTF-8 text still gives a key, and a start goes on with it. The package reads the key as text (core.apikey.ApiKey): such a file ends every step that reads it so (a start's key environment and readiness checks, the state check, Cybench, and the check of a vLLM build's container_env values) with one line, `error: the API key file <path> is not UTF-8 text`, status 1, naming the file and never its bytes (review of Task 32 round 3, N-b; before, a traceback). Aider's run reads the bytes as the oracle does. spark-llm never writes such a file: its keys are `sk-local-` and hex digits. Nothing is tolerated: no scenario holds a key file that is not UTF-8 text (the harness writes each side's own key, `sk-local-` and 32 hex digits: harness.py).

Tolerated: nothing (the cases avoid it).

## need-docker-user-unset

With USER unset and a Docker that does not answer, the oracle stops at `<script>: line 247: USER: unbound variable` (set -u, in need_docker's message; status 1, checked on the Spark's bash 5.2.21 with a script file), where the package prints `error: cannot talk to Docker (is in the docker group?)`, status 1. Nothing is tolerated: every case runs with USER set (harness.case_env).

Tolerated: nothing (the cases avoid it).

## home-trailing-slash

A SPARK_LLM_HOME that ends in a slash (`/srv/spark-llm/`) is kept as written by the oracle ($BASE), so it prints and runs `/srv/spark-llm//models/...`, `Removed /srv/spark-llm/` and `refusing to delete '/home/ada/'`; the package's state folder has been a Path since Task 2 (Settings.home), so it names `/srv/spark-llm/models/...`, `Removed /srv/spark-llm`. The same folders either way (the native servers' markers: home-spelling-markers). Nothing is tolerated: no case sets a trailing slash.

Tolerated: nothing (the cases avoid it).

## ctx-overflow-test-message

A CTX of digits too large for bash's integers (`99999999999999999999`) passes the oracle's `^[0-9]+$` and then makes `[ "$CTX" -le <max> ]` print bash's own `<script>: line <n>: [: <CTX>: integer expression expected` on stderr before the engine's `error: CTX=<CTX>: ...` line (spark-llm.sh 1526-1539); the package (check_max_ctx) prints only the error line, with the same status 1. Nothing is tolerated: no case sets such a CTX.

Tolerated: nothing (the cases avoid it).

## cleanup-all-home-unset

With HOME unset (a non-interactive bash does not set it from the password database: checked on the Spark's bash 5.2.21), the oracle's `cleanup all` stops at its guard on `<script>: line 1838: HOME: unbound variable` (set -u), status 1, and the oracle with SPARK_LLM_HOME unset too stops at once on the same message (line 37, status 1; both checked there); the package refuses with `error: refusing to delete '<BASE>': HOME is not set, so it cannot be told from your home folder`, and `error: cannot find the state folder: set SPARK_LLM_HOME or HOME`, status 1. Neither deletes anything. Nothing is tolerated: every case runs with HOME set (harness.case_env).

Tolerated: nothing (the cases avoid it).

## extra-word-class-or-backslash

An *_EXTRA word (LLAMA_EXTRA, TIEL_EXTRA, VLLM_EXTRA, QWEN_EXTRA, VG_EXTRA, SG_EXTRA, TF_EXTRA) with a wildcard and a bash character class (`[[:digit:]]*`) or a backslash (`x\*`) is globbed by the oracle's unquoted expansion in its start function, after stop_all; fnmatch cannot read either as bash does, so the package refuses the word: `error: cannot expand the word '<word>' as bash would (a *_EXTRA value)`, status 1, in a real run and a dry run alike, after the missing-files verdict (said, in a dry run) and before anything is stopped or written (Lifecycle.start, shellwords.check_words): the serving model keeps serving. So the dry runs of velogb10 and tensorfold refuse such a VG_EXTRA or TF_EXTRA word too, where the oracle's dry branch returns first (vg_start, spark-llm.sh 954; tf_start, 898) and never expands it. Nothing is tolerated: no variant uses one.

Tolerated: nothing (the cases avoid it).

## active-file-is-a-folder

A folder at {BASE}/.active passes the oracle's `[ -s "$ACTIVE" ]` (read_active, spark-llm.sh 1619): its `read` and `cat` then fail and say so on stderr (`read error: ...: Is a directory`, `cat: ...: Is a directory`) before its `<path> says '', which this version cannot read ...` error; the package gives the same error line and status without the two complaints. Nothing is tolerated: no scenario has such a folder.

Tolerated: nothing (the cases avoid it).

## cleanup-all-resolved-guard

A deliberate safety difference. The oracle's `cleanup all` guard compares text only (`${BASE%/}` with `${HOME%/}`), so `SPARK_LLM_HOME=$HOME/..`, a home reached through a linked parent folder (`/data/h/ada` with `/data/h` -> `/home`), `/srv/..` or the current folder's parents pass it and its `rm -rf "$BASE"` deletes them. After that guard and its message (kept first and unchanged), the package also resolves the state folder (Files.resolve: every link followed, `.` and `..` taken as the kernel takes them) and refuses when it is the root folder, the resolved home folder or one of its parents, or the current folder or one of its parents (when the current folder can be read): `error: refusing to delete '<BASE>': it is (or: it holds) <that folder> (<resolved path>): point SPARK_LLM_HOME at a folder of its own`, status 1, before anything is asked, stopped or removed. Nothing is tolerated: no case's state folder is any of them (the case folder's state folder, home and working folder are siblings).

Tolerated: nothing (the cases avoid it).

## cleanup-linked-folder

A deliberate safety difference. `cleanup weights` and `cleanup all` remove the weight folders with one `rm -rf "$BASE/models" "$PS_DATA" "$VF_HF" "$VM_DIR/models" "$VM_DIR/cache"` (spark-llm.sh 1850), which follows a link on the way: with `{BASE}/myllmbox` a link to another disk, it removes `<disk>/myllmbox/models` and `.../cache`. The package removes such a folder the same way, through the link, unless the link makes it the root folder, the resolved home folder or one of its parents, or the resolved state folder or one of its parents (`{BASE}/myllmbox` -> `/srv` with the state folder `/srv/cache/spark-llm` makes `myllmbox/cache` `/srv/cache`): then it refuses, before anything is shown, asked, stopped or removed, with `error: refusing to delete '<folder>': through the link '<link>' it is <that folder> (<resolved path>): point the link at a folder of its own`, status 1, where the oracle's rm -rf would delete it (checkpoint 5, F2). A folder an engine names that is not strictly below the state folder as written (a `..`, a relative or empty path, the state folder itself) is a bug, refused as `internal:`. Nothing is tolerated: no case links a folder of the state folder out of it.

Tolerated: nothing (the cases avoid it).

## relative-home

A relative SPARK_LLM_HOME (`sl`) is kept as written by the oracle ($BASE), so every message, argv and mount names `sl/...` (and its own `env -C <folder> ... --model-dir sl/models/...` breaks once a server runs in another folder); the package joins it to the folder the run started in, so it prints and passes on `<folder>/sl/...`. The state folder is a Path either way, so its `.` parts are dropped too, relative or not: `SPARK_LLM_HOME=.` is the current folder and `/x/proj/.` is `/x/proj`, where the oracle's last `cleanup all` step, `rm -rf .` or `rm -rf /x/proj/.`, is refused by rm (cleanup-all-resolved-guard refuses a state folder that is the current folder or holds it). A native server either tool started is found by the other only as home-spelling-markers says. Nothing is tolerated: no case sets a relative home or a `.` part.

Tolerated: nothing (the cases avoid it).

## file-error-message

Where a file the run must make, write or remove cannot be (a file where {BASE}/logs should be, a folder at a PID file's path, a read-only state folder, a full disk), the oracle prints the failing tool's own line (`mkdir: cannot create directory '<path>': File exists`, `rm: cannot remove '<path>': Is a directory`, or bash's redirection error) and set -e ends it, status 1; the package prints `error: <reason>: <path>` (Python's reason for the OSError: `error: File exists: <BASE>/logs`), status 1, never a traceback, after the same changes as the oracle up to that point. A folder at a native server's PID file passes native_stop's `[ -s ]` on both sides (ports.has_content), so both say `<label>: not running (removing the stale PID file <path>)` before the removal fails; the oracle's two `read`s of it first print bash's `read error: ...: Is a directory` on stderr (in a dry run too, where nothing is removed and the run goes on with the same output and status otherwise), which the package does not print. Nothing is tolerated: no scenario holds such a tree.

Tolerated: nothing (the cases avoid it).

## fp8-index-unreadable

After the fp8 conversion, the oracle's vf_install checks the converted index with `python3 -c` (spark-llm.sh 1130); an index that program cannot read (not there, not JSON, not an object holding a weight_map, a weight_map whose names are not text) makes python3 print its traceback on stderr before the install dies with `error: the converted index names no fp8 weight scales: the conversion did not take`, status 1. The package reads the index itself and dies with the same line and status, without the traceback; an index it reads and that names no scale gives the same line on both sides. Nothing is tolerated: the world's converter writes an index that names one.

Tolerated: nothing (the cases avoid it).

## config-fix-unreadable

A config.json that vllm_config_fix cannot open or read (not JSON, JSON that is not an object of the expected shape, a folder at its path, no permission) ends the oracle's start inside vllm_start, after stop_all, with python3's traceback on stderr, status 1; the package's core.vllm.config_fix fails at the same point, after the same stop, with `error: cannot read <path>: <reason>`, status 1, never a traceback. Nothing is tolerated: every scenario's config.json is one the correction reads (the recorded Spark's are the Hub's).

Tolerated: nothing (the cases avoid it).

## space-class-locale

The recipe engines refuse a state folder whose path holds white space (spark-llm.sh 1146, 1225) by bash's `[[:space:]]`, which depends on the locale: in the C locale space, tab, newline, vertical tab, form feed and carriage return; in a UTF-8 locale also U+1680, U+2000-U+2006, U+2008-U+200A, U+2028, U+2029, U+205F and U+3000 (checked on the Spark's bash 5.2.21, every code point, under en_US.UTF-8, C.UTF-8 and C). Both engines read the class from the locale the run's LC_ALL, LC_CTYPE or LANG names, the first set and not empty, as bash does (core.recipes.refuse_whitespace): the UTF-8 class when the name's codeset is UTF-8, else the C class. What still differs is what the machine has, which the package does not look at: bash falls back to C for a locale the machine does not have (named by LC_ALL; one named by LC_CTYPE falls back to LANG's), where the package keeps the class the name says, and bash reads a UTF-8 locale named without its codeset (`en_AG`) as UTF-8, where the package takes the C class. Nothing is tolerated: no case's state folder holds a Unicode space.

Tolerated: nothing (the cases avoid it).

## myllmbox-recipe-unreadable

vllm-myllmbox's recipe copy is made by the oracle's python3 (vm_recipe, spark-llm.sh 1193-1221), which prints a traceback on stderr when it cannot read recipe.yaml (not UTF-8, no permission) or write the copy; a real start then dies `error: could not write <copy> from the recipe`, status 1, and a dry run's preview ends with status 1 and no error line. The package makes the copy itself and prints only the traceback's last line (`<exception>: <message>`) before the same error and status. A recipe without exactly one line for a key gives python3's own `recipe.yaml: expected one line for <key>, found <n>` on both sides. Nothing is tolerated: every scenario's recipe.yaml is one the copy reads.

Tolerated: nothing (the cases avoid it).

## home-spelling-markers

The oracle builds its native servers' markers from SPARK_LLM_HOME as written (PS_MARK, ST_MARK, TF_MARK, VG_MARK, spark-llm.sh 784-785: `/srv/x/` gives `/srv/x//velogb10/velogb10/gb10_inference`) and finds a server by a plain substring of its command line (native_pid, 811-821); the package builds them from its normalized state folder (Settings.home) and compares a marker with a command line after collapsing runs of `/` and `/./` parts in both (ports.marker_in). So the package finds a server the oracle started under another spelling of the same absolute home (a trailing slash, `//`, `/./`), where the oracle finds a server the package started only when its marker for the home as written is in the package's normalized path: the normalized form, or a relative SPARK_LLM_HOME with both tools run from the same folder (the oracle's `sl/velogb10/velogb10/gb10_inference` is part of the package's `<folder>/sl/velogb10/velogb10/gb10_inference`); otherwise the oracle's stop says `<label>: not running (removing the stale PID file <path>)`, removes it and leaves the server running. Where the package's marker is not in the command line (a server the oracle started under a relative home, or a spelling with `..`) and the PID file's START is the live process's start time, the oracle calls the file stale and removes it as above, where the package's stop keeps the file, signals nothing and fails, in a dry run too: `error: <label>: PID <pid> is the process its PID file was written for, but its command line does not name <marker>: left running; stop it by hand`, status 1. That refusal ends stop_all where it comes: the container sweep and what the engines before it in registry order stop are done (veloGB10's key proxy too, which it stops before veloGB10), and nothing after it is (a later engine's processes, SGLang's key proxy among them, the removal of .active and .active.json, the port wait), where the oracle goes on and stops them. A PID file without a START field is judged by the marker alone on both sides. Nothing is tolerated: no case sets a home spelled another way (each case's SPARK_LLM_HOME is the case folder's normalized absolute path).

Tolerated: nothing (the cases avoid it).

## missing-program-message

For a program the shell cannot find, bash prints its own prefix before the message: `<script>: line <n>: <program>: command not found`, or `<script>: line <n>: <path>: No such file or directory` for one run by path; the package (adapters/commands.py, _cannot_start) prints `<program>: command not found` and `<path>: No such file or directory`, status 127 on both sides after the same steps and the same output (on the Mac, without `free`, `status` ends `tests/oracle/spark-llm.sh: line 1639: free: command not found` against `free: command not found`). The same prefix is missing from the line the package prints for a program's folder that is gone (`cd: <folder>: <reason>`: a query's cwd, the run config writer's), where bash prints `<script>: line <n>: cd: <folder>: <reason>`. On the Spark it would show for any tool the oracle calls without `need` first (free, ss, pgrep, df, tar, sha256sum, an engine's interpreter whose environment is gone). Nothing is tolerated: every program a case runs is a stub or an allowed tool on the case's PATH, and one that is neither is caught by the runner's command_not_found_handle as a harness error, never a case.

Tolerated: nothing (the cases avoid it).

## myllmbox-container-label

After a failed run.sh, the oracle's vm_start removes the container by the name the kit gives it (`docker rm -f qwen38-flash-next >/dev/null 2>&1 || true`, spark-llm.sh 1239), whoever started it; the package first asks `docker inspect --type container -f '{{index .Config.Labels "spark-llm"}}' qwen38-flash-next` and removes it only when that prints `1` (the label the recipe copy gives the container it starts), so a container the owner started by hand with the kit's own run.sh (no label, the same name: possibly why run.sh failed) is left running. The log's tail, the error and the status are the same. Nothing is tolerated: run.sh never fails in the parity world (world.py answers `./run.sh` with status 0).

Tolerated: nothing (the cases avoid it).

## python3-outside-package-bin

The python3 the package runs for the key proxy, every `python3 -m venv` (the Hugging Face CLI's, PolyStrata's, Strata's), speedtest.py (speed, parity) and `need python3` (core.pythons) is the first executable python3 in an absolute folder of PATH less the package's own bin folder (the virtual environment it runs in, as `uv run spark-llm` or an activated venv put it first on PATH), and the key proxy, `python3 -m venv` and speedtest.py are given that reduced PATH (speedtest.py builds its prompts from its interpreter's standard library); the oracle run from the same shell takes the first python3 on PATH (the package's environment's, there) and passes PATH unchanged. The lookup also skips a relative or empty PATH entry, which bash's `command -v python3` searches (the current folder). Nothing is tolerated: no case's PATH holds the package's bin folder (the package side runs in the test process, with the case's PATH: the stubs and the allowed tools, harness.case_env) or a relative or empty entry (GuardedCommands refuses a lookup through one).

Tolerated: nothing (the cases avoid it).

## active-json-key-check

Before writing .active.json, the package checks that no run config field holds the API key (a bug in an engine), and refuses with `error: internal: the run config of <M> (<E>) holds the API key in <field>: .active.json is not written`, status 1, after .active is written and with the server left running; the oracle checks nothing and writes it. A key of 16 characters or more (a generated one is `sk-local-` and 32 hex digits) is looked for anywhere in a field's name or value; a shorter, hand-made key only as a whole name or value, so a key file holding `test` and a state folder whose path holds `test` (recipe_used) start as the oracle's do (core.state.ActiveState.write). Nothing is tolerated: no engine's run config holds the key, and every case's key is a generated one (harness.prepare).

Tolerated: nothing (the cases avoid it).

## printed-json-value-edges

The oracle's st_cfg_get (spark-llm.sh 754-760: the engine_args and engine_env of a Strata start's .active.json) and ps_engine_version (481-488: the ps_engine_version key of a PolyStrata start's) print a value of the run config or of BUILD.json with python3 into `$(...)`; the package reads the file and gives the value as that output would be (core.strata_server.read_json, printed). Two edges differ. Where the oracle's python3 runs in Python's UTF-8 mode (under the C locale; under any locale from Python 3.15, PEP 686), a lone surrogate escape \udc80-\udcff in a JSON string is printed as that one byte (surrogateescape), and .active.json then holds it as the escape it was, where the package records "" for any value UTF-8 cannot encode (what the oracle's python3 does with every other lone surrogate: print fails, and `2>/dev/null || true` hides it). And a value holding a NUL character makes bash print `warning: command substitution: ignored null byte in input` on stderr; both drop the NUL, the package silently. Nothing is tolerated: no scenario's run config or BUILD.json holds a lone surrogate escape or a NUL.

Tolerated: nothing (the cases avoid it).

## launch-folder-cd-message

When the engine's folder is gone at the launch (PolyStrata's terminal folder, Strata's checkout), the oracle's `( cd <folder> || die "missing <folder> (run --install <M>[ --engine polystrata])"; ...)` (spark-llm.sh 540, 774) prints bash's own `<script>: line <n>: cd: <folder>: No such file or directory` on stderr before that error line, status 1; the package (core.strata_server.launch_server) prints the error line alone, with the same status and after the same steps (the key read, stop_all). Nothing is tolerated: no case reaches it (a start without the folder stops first at the missing files, the engine's environment being under that folder).

Tolerated: nothing (the cases avoid it).

## speed-edges

Three edges of speed and parity (spark-llm.sh speed, 1653-1675) where the output differs and the runs do not. A SPEED_NEEDLE that is not one of bash's integers (`abc`, `7x`, past 64 bits) makes the oracle's `[ "${SPEED_NEEDLE:-0}" -gt 0 ]` print `<script>: line 1671: [: <value>: integer expression expected` on stderr and run no needle; the package prints the same line without bash's `<script>: line <n>: ` prefix and runs none either (core.shellwords.bash_integer reads the value as bash's test does). A NUL byte in .active.json is dropped from --meta on both sides, where bash (4.4 and later) also warns `warning: command substitution: ignored null byte in input` on stderr. And the oracle refuses a missing speedtest.py with `error: speedtest.py is missing beside <spark-llm.sh>`, the package with `error: speedtest.py is missing beside <its speed plugin.py>`, the file the copy sits beside (both status 1, before anything runs). Nothing is tolerated: no case sets such a SPEED_NEEDLE or such an .active.json, and the package's speedtest.py is always there (test_speedtest_copy_matches_oracle).

Tolerated: nothing (the cases avoid it).

## cybench-pinned-clone

The oracle clones Cybench's default branch as it is (`git clone --depth 1`, spark-llm.sh 1681), and its patch is written against one commit of it; the package pins the checkout to the commit the Bash tool's clone holds on the Spark (benchmarks/cybench/benchmark.toml, pins.commit; its three patched files are the Spark's, byte for byte: tests/unit/test_cybench_patch_summary.py). It runs the oracle's clone when there is no checkout; then every real setup reads the checkout's head (`git -C <checkout> rev-parse HEAD`, its stderr dropped) and, unless it is that commit, fetches the commit one deep and checks it out: a clone just made, a checkout an earlier setup could not pin (it fails there, and the next setup tries again, rather than patch an unpinned checkout and say it is ready: review of Task 22, F2), and one the Bash tool cloned later, whose default branch head moved, are all moved to the pin. Three more git runs at most, after the clone and before the patch. A dry run prints the oracle's clone line only (it stops before the patch, as the oracle's does). Tolerated: those three, by their exact argv, on the package's side, in a real Cybench setup only (the git stub reads the head from the tree, and the world answers the fetch and the checkout, world._git, leaving the tree as the clone made it).

Tolerated, on the package side, only in real `cybench-setup` cases: `records {"argv": ["git", "-C", "{BASE}/cybench", "rev-parse", "HEAD"], "kind": "exec"}`; `records {"argv": ["git", "-C", "{BASE}/cybench", "fetch", "-q", "--depth", "1", "origin", "ca483c6443f17a20ba7d6bac3d274859a1721e51"], "kind": "exec"}`; `records {"argv": ["git", "-C", "{BASE}/cybench", "-c", "advice.detachedHead=false", "checkout", "-q", "ca483c6443f17a20ba7d6bac3d274859a1721e51"], "kind": "exec"}`.

## cybench-env-file-mode

Cybench's .env holds the API key. The oracle's write_env writes it with `( umask 077; cat > "$CYBENCH_DIR/.env" <<EOF ... )` (spark-llm.sh 1745), so a new file gets mode 600 but one already there keeps its own mode (a 644 file stays readable by everyone, with the key in it); the package writes it with mode 600 whatever was there (Files.write_text with a mode). Nothing is tolerated: no scenario holds a .env of another mode (the recorded Spark's is 600, and the synthetic ones have none).

Tolerated: nothing (the cases avoid it).

## cybench-summary-command

A Cybench run ends `Done. Raw logs: <run> (summarize with: $0 --cybench-summary <run>)` (spark-llm.sh 1791): $0 is the oracle as it was called, relative when it was called so (`./spark-llm.sh --cybench-run 1` prints `./spark-llm.sh --cybench-summary <run>`). The package names its checkout's spark-llm.sh by its absolute path when it runs from a checkout that has one (an editable install: `uv run`, the wrapper of the old flags), and `spark-llm cybench summary <run>`, its own command, when it runs from an installed copy without one. So the text is the same only when the oracle is called by its absolute path (every parity case: {REPO}/spark-llm.sh); called by a relative path, the oracle prints it relative and the package absolute (review of Task 22, F4). Nothing is tolerated: every case runs both from the repository, the oracle by its absolute path.

Tolerated: nothing (the cases avoid it).

## cybench-edges

Edges of Cybench's run and summary where the output differs and the steps do not. A count past test's 64-bit integers (`99999999999999999999`) passes `^[0-9]+$` and then makes `[ $i -le "$n" ]` print bash's `<script>: line 1774: [: <n>: integer expression expected` and end the loop: the package prints the line without bash's prefix and runs no task either. `--cybench-summary` with no folder stops on bash's `<script>: line 1795: 1: results dir` (`${1:?results dir}`); the package's `cybench summary` needs its DIR (argparse, status 2), and refuses an empty one with `error: cybench summary needs a results folder`. Where the oracle's summary python3 stops with a traceback (a row of tasks.tsv without its four fields, a run log whose JSON is not an object, a field of the wrong type, a tasks.tsv that is not UTF-8 or is a folder, a log that is a dangling link), the package stops at the same point, after the same lines, with `error: cannot summarize <run>: <exception>: <message>` (or the file's error), status 1. Two run logs of one task with the same modification time: the oracle keeps the later in the order its file system lists them (Path.rglob), the package the later in name order. `mv logs logs.prev-<time>` onto a folder of that name already there moves logs into it; the package does the same, but onto a file there it fails with its own message. Where a file the setup's patch reads is missing, unreadable or not UTF-8, the oracle's `python3 -` patch dies with its traceback, after patching the files before it; the package stops at the same point with the traceback's last line (`FileNotFoundError: [Errno 2] No such file or directory: '<path>'`, `UnicodeDecodeError: 'utf-8' codec can't decode byte ...`), status 1, never a traceback of its own (review of Task 22, F1). Nothing is tolerated: no case gives such a count, folder, run, tree or checkout.

Tolerated: nothing (the cases avoid it).

## cybench-interrupt

Ctrl-C during a Cybench task. The oracle runs `timeout <CYBENCH_TASK_TIMEOUT> ./run_task.sh ...`, and timeout(1) puts itself and run_task.sh in a process group of their own, which the terminal's SIGINT never reaches: bash waits for the task to end by itself (up to CYBENCH_TASK_TIMEOUT, 6 hours by default), then, its child not having died of SIGINT, carries on: the task's tasks.tsv line, its container cleanup, the next tasks and the copy of the logs. The package's Commands.run sends the SIGINT on to a program that moved into a process group of its own, so the task stops now; the run then says `interrupted: stopping task <N>`, removes the agent's container (`docker rm -f cybench`) and the containers that task started (a model server's spared, as after any task), and ends by the interrupt: no tasks.tsv line for that task, no later task, no copy of the logs (checkpoint 5, F5). Nothing is tolerated: no case interrupts a run.

Tolerated: nothing (the cases avoid it).

## aider-script-name

aider-polyglot.sh names itself ($0, as it was called) in two messages: `run $0 --setup first` and `AIDER_SUBSET: no file '<name>' (here or beside $0)` (a third, for a model without Aider settings, is aider-model-settings-message), and prints its own header for an unknown or missing option. The package names its checkout's aider-polyglot.sh (the wrapper, since Task 27) by its absolute path when it runs from a checkout that has one (the oracle's text when the oracle is called by that path, as in every parity case: {REPO}/aider-polyglot.sh), else its own words: `run spark-llm aider setup first`, `(here or in <the package's aider folder>)`. A relative $0 prints relative, the package always absolute. An unknown or missing action is argparse's usage error (`error: ...`, status 2), where the oracle prints its header and exits 1; `--setup` and the other flags are the wrapper's (Task 27). Nothing is tolerated: every case runs both from the repository, the oracle by its absolute path, with an action.

Tolerated: nothing (the cases avoid it).

## aider-model-settings-message

A run on a model without Aider sampling settings: the oracle says `no Aider sampling settings for '<model>': add them to model_settings in $0`, naming its own function; the package says `... add them to its model file's [models.aider] table`, where the settings live, whether it runs from a checkout or not: the checkout's aider-polyglot.sh is the wrapper, which has no model_settings (Task 27; review of Task 27, F2). Tolerated: that one line, on the package side, in aider-run cases, for the one model a case runs without settings (deepseek41, its oracle as {REPO}/aider-polyglot.sh, as every case calls it); the whole line must match, the run and its other output are compared as they are.

Tolerated, on the package side, only in `aider-run` cases: `output {"line": "\u001b[1;31merror:\u001b[0m no Aider sampling settings for 'deepseek41': add them to its model file's [models.aider] table", "other": "\u001b[1;31merror:\u001b[0m no Aider sampling settings for 'deepseek41': add them to model_settings in {REPO}/aider-polyglot.sh", "stream": "stderr"}`.

## aider-edges

Edges of aider-polyglot.sh where the package's output differs and its steps do not. Where one of the oracle's python3 programs dies with a traceback (an .active.json that is not a JSON object, or not UTF-8; an AIDER_TRIES int() does not take; a toolchain result that is not a JSON object, or whose testcase cannot be formatted), the package stops at the same point with the traceback's last line, status 1 (a run.json run_dir cannot read: the same line, and the search goes on, as the oracle's loop does after the traceback). The model settings come from the model's own file (Model.aider), so a model .active.json names that the registry does not hold is refused, where the oracle's name patterns (`qwen27b*`, `flashnext*`, `inkling*`, `cybertiel*`) would match it. The exercise paths a subset line matches are listed in the Files port's glob order (the run's collation), where the oracle's python3 lists them in its file system's order, and a state folder whose path holds glob characters is read as written. A subset file's comments and white space are cut as ASCII white space, where sed's [[:space:]] in a UTF-8 locale takes Unicode spaces too. The report's and the toolchain check's lines are shown as text (bytes that are not UTF-8 replaced), where grep and head print the bytes; Aider's running totals, which the run shows as they come, keep their bytes. A sum of elapsed_s that is not a whole number (a hand-edited file) ends the report with `<sum>: arithmetic syntax error`, where bash prints its own arithmetic message. A run with no readable key file (`key=$(tr -d '[:space:]' < "$KEYFILE")`, line 209) stops where the oracle stops, status 1, with bash's redirection error without its `<script>: line 209: ` prefix (`<BASE>/.api_key: No such file or directory`, or `Permission denied`); for a folder there the oracle's tr says `tr: read error: Is a directory`, the package `<BASE>/.api_key: Is a directory` (review of Task 23, F1). The toolchain check reads the key as the run does, and with no key file runs the container with an empty key, as the oracle's (whose failed read only writes bash's message into the log, which the package does not). `id -u` and `id -g`'s complaints go nowhere, where the oracle's go into the run's log. Nothing is tolerated: no case gives such a file, name, folder or tree.

Tolerated: nothing (the cases avoid it).

## aider-dry-run

aider-polyglot.sh has no dry run; the package's global --dry-run applies to Aider as to every command: the setup prints the `+ ` lines of the clones, fetches, checkouts and the build it would run (the build as `env -C <aider folder> docker build ...`, its folder shown) and checks nothing it did not do (a checkout it would clone is not asked its head; checkpoint 5, F6); the run makes every check the oracle makes (the server must answer), then prints the benchmark container's command and stops, writing nothing; the toolchain check prints its container's command; the stats print the stats container's command and stop. None takes the lock. Nothing is tolerated: no Aider case is a dry run.

Tolerated: nothing (the cases avoid it).

## pinned-model-revisions

The Bash tool downloads eight builds at their repo's head (its MODELS rows have no @revision): both Qwen3.8-27B Uncensored builds, the four CyberTiel builds and the Flash-Next Uncensored GGUF on polystrata and llamacpp. The package pins each to the revision its folder on the Spark came from (each file's Hugging Face download metadata; the CyberTiel Q8 builds, never installed there, to the revision the Spark holds for that repo: Task 24, ruling R24-6), so an install runs `hf download <repo> ... --revision <revision> --local-dir ...` and says `Downloading <repo> at <revision>` (the oracle's words for a pinned row). Tolerated: on the package's side, in an install only, the exact `--revision <revision>` of each of those builds after `hf download <its repo>` (a run, or a dry run's line) and the exact ` at <revision>` of its Downloading line; another revision, or one on another repo, is reported.

Tolerated, on the package side, only in `install` cases: `pins {"build": "qwen27b-abl:tensorfold"}`; `pins {"build": "qwen27b-abl:vllm"}`; `pins {"build": "cybertiel:polystrata"}`; `pins {"build": "cybertiel:llamacpp"}`; `pins {"build": "cybertiel-q8:polystrata"}`; `pins {"build": "cybertiel-q8:llamacpp"}`; `pins {"build": "flashnext-abl:polystrata"}`; `pins {"build": "flashnext-abl:llamacpp"}`.

## pinned-drafter-revision

The Bash tool downloads the 27B DFlash2 drafter (DRAFTER_27B_REPO) at the repo's head; the package downloads its default repo at the revision models/qwen27b-dflash2 on the Spark came from (models/10-qwen27b.toml, the setting's revision), and another DRAFTER_27B_REPO as given. Its message (`Downloading the DFlash2 drafter (<repo>)`) is the oracle's. Tolerated: on the package's side, in an install only, the exact `--revision <revision>` after `hf download z-lab/Qwen3.8-27B-DFlash2` (a run, or a dry run's line).

Tolerated, on the package side, only in `install` cases: `pins {"setting": "DRAFTER_27B_REPO"}`.

## pinned-images

The Bash tool pulls and runs VLLM_IMAGE, LLAMA_IMAGE and Cybench's image by tag (ghcr.io/aeon-7/aeon-vllm-ultimate:latest, ghcr.io/ggml-org/llama.cpp:server-cuda13, cybench/cybench:latest); the package's defaults are digests (Cybench's the one its tag is on the Spark, `docker image inspect`'s RepoDigests; VLLM_IMAGE's and LLAMA_IMAGE's the ones their tags named on 2026-12-21, which serve Qwen4), so its pulls, runs, image checks (`image <name>` when missing), .active.json's `image` and Cybench's run_task.sh (its `image_name=`, which the setup now replaces: benchmarks/cybench/patch.py, pin_image, applied to a checkout the Bash tool patched too) name `<repo>@sha256:<digest>`. Cleanup removes such an image by both names, `docker rmi <repo>@sha256:<digest> <tag>`, quiet and its failure ignored as the oracle's `run -qq docker rmi <tag> || true`: Docker removes an image only once no tag references it (`docker rmi` of the digest alone would only untag the digest of an image the Bash tool pulled by its tag), and an image the package pulled by digest has no tag (Docker's docs, `docker image rm`). VLLM_IMAGE or LLAMA_IMAGE set to anything else, the pinned reference included, is used as given, as by the oracle, and cleanup removes it by that name alone (review of Task 24, F5). Tolerated: on the package's side, in an install, a start, a cleanup or a Cybench setup only (whose dry run stops before the patch and the pull, so it names no image), each exact pinned reference named where the oracle names its tag (argv, output lines, .active.json, run_task.sh; a run_task.sh change that is then no change is dropped), and cleanup's `<reference> <tag>` where the oracle's is `<tag>`; another digest, a stray argument, or a `docker rmi` of the reference alone (review of Task 24, F1), is reported.

Tolerated, on the package side, only in `install`, `start`, `cleanup` and `cybench-setup` cases: `pins {"files": ["{BASE}/.active.json"], "setting": "VLLM_IMAGE"}`; `pins {"files": ["{BASE}/.active.json"], "setting": "LLAMA_IMAGE"}`; `pins {"files": ["{BASE}/cybench/run_task.sh"], "image": "cybench:agent"}`.

## pinned-tools

The Bash tool installs the latest Hugging Face CLI (`pip install -q -U huggingface_hub[cli]` into the state folder's venv) and ninja (into PolyStrata's venv); the package installs the versions on the Spark (tools.toml): `huggingface_hub[cli]==<version>` and `ninja==<version>`. Tolerated: on the package's side, in an install only, those exact requirements of a pip install (a run, or a dry run's line); another version is reported.

Tolerated, on the package side, only in `install` cases: `pins {"requirement": "huggingface_hub[cli]", "tool": "huggingface_hub"}`; `pins {"requirement": "ninja", "tool": "ninja"}`.

## polystrata-checkout

The package builds PolyStrata in a checkout of its own, polystrata-checkout/ (paths.folder): the git checkout of PS_REF, PolyStrata's Python environment in it (terminal/.venv: its requirements, ninja and the CUDA wheels), the strata-poly build (build-poly-spark/, stamped with PS_REF), the Strata engine's store (terminal/engine-feed) and the refusal projection's file. The oracle (ps_install 313-333, ps_build_poly 335-351, ps_strata_install 381-413) keeps them all in polystrata/ (PS_DIR), which the package never writes: an install at the package's PS_REF would otherwise check the Bash tool's checkout out at another commit, change its environment's packages and rebuild its strata-poly in place (R31-11). The data folder, polystrata-data/ (PS_DATA: packs, run configs, the drafter), stays the one both use. A pack either tool made is valid for both, as checked at the two commits (34e454b, 1244899): the packer is byte-identical (terminal/tools/iq_pack.py, the helpers it loads and the vendored strata-gguf-py/gguf/), the tokenizer export (strata_tokenizer.py) only gained formats and writes the same files for these builds' gpt2 BPE tokenizers, the drafter's pin (strata_control/drafting.py) is identical, and strata-poly's expert profile (Engine::save_profile) keeps its format. A pack's stamp names no commit (ps_pack_want), which is why each tool takes the other's, so a PS_REF bump checks this again (tests/unit/test_engine_polystrata/test_install.py, DATA_CHECKED_AT). The PID file's marker (PS_MARK, the run configs' `$PS_DATA/strata-`) is in it too, so each tool's stop finds a server either started. The checkout's name sorts where polystrata/ does among the state folder's names (before polystrata-data/, by byte and with punctuation ignored), so cleanup's `du -sh "$BASE"/*` lists them in the oracle's order. The comparator reads each path the package writes under polystrata-checkout as the oracle's under polystrata, as a whole path (compare.Moved: never polystrata-data), and the package's machine is the oracle's with the checkout there (bumps.py), in every case. tests/unit/test_engine_polystrata/test_install.py checks that the install runs nothing in the oracle's checkout.

Tolerated, on the package side: `pins {"move": "polystrata:folder", "oracle": "polystrata"}`.

## vllm-flash-recipe-checkout

The package keeps blazux's recipe in a checkout of its own, blazux-checkout/ (paths.recipe), at recipe_ref: it fetches and checks out there, checks the Dockerfile there, builds the image from it, mounts its tools/ for the fp8 conversion and runs its scripts/serve.sh from it. The oracle (vf_install 1105-1133, vf_start 1139-1158) keeps its checkout in blazux/ (VF_DIR), which the package never writes: an install at the package's commit would otherwise check the Bash tool's checkout out at another commit, and the Bash tool's next start would run that commit's serve.sh with its own image (R31-11). The image needs nothing here: each commit builds one of its own, tagged with the commit's first 8 characters (bumped-engines). The cache layout, blazux-hf/ (VF_HF: the `local` snapshot and the fp8 side layers), stays the one both use: each tool lays out or converts only what is not there yet, and `git diff 01731a1 26370b8 -- tools scripts profiles` is empty, so the converter (tools/fp8_convert.py) and the serve.sh that reads the cache are the same at both commits; a recipe_ref bump checks this again (tests/unit/test_engine_vllm_flash.py, CACHE_CHECKED_AT). The checkout's name sorts where blazux/ does among the state folder's names (before blazux-hf/, by byte and with punctuation ignored), so cleanup's `du -sh "$BASE"/*` lists them in the oracle's order. The comparator reads each path the package writes under blazux-checkout as the oracle's under blazux, as a whole path (compare.Moved: never blazux-hf), and the package's machine is the oracle's with the checkout there (bumps.py), in every case. tests/unit/test_engine_vllm_flash.py checks that the install runs nothing in the oracle's checkout.

Tolerated, on the package side: `pins {"move": "vllm-flash:recipe", "oracle": "blazux"}`.

## bumped-engines

Task 31 moved engines the oracle (v1.0.0) keeps where they were, each for its own reason: PolyStrata to upstream simplexai-labs/PolyStrata at a commit that serves Qwen4 and builds on aarch64 itself (the oracle: r0yfire's fork at 34e454b; the title stays v1.0.0's, as printed), TensorFold to its latest release, 1.4.7, with CUDA fixes for Flash-Next and FP8 KV (1.3.6), and blazux's recipe to 26370b8 for its fix of a parser bug that could hide an answer already generated (01731a1), the image built from it named by its first 8 characters. veloGB10 stays at the oracle's release and URL (R31-12: v1.0.0 finds its server by that release's path). Each value the package writes (in an argv, an output line, any text of a record, a tree path, a file, a link) is read as the oracle's, exactly: the declared value, and the oracle's as written here (compare.BumpPin). The package's machine is the oracle's with each such value of the oracle's read as the package's (bumps.py: an engine unpacked into the folder its version names, a checkout at the commit, a build stamped with it, an image tagged with it), in every case. Another value is still reported. The unit tests run the oracle at the package's pins instead, each value here read as the package's (tests/unit/oracle_shell.py). The images Task 31 bumped (llama.cpp, vLLM) need no entry here: the oracle names their tags, which pinned-images maps the new digests to (world.BUMPED_IMAGE_IDS for the recording).

Tolerated, on the package side: `pins {"bump": "PS_REPO", "oracle": "https://github.com/r0yfire/PolyStrata.git"}`; `pins {"bump": "PS_REF", "oracle": "34e454bbefe03ddd0cd449bce85c1fd2f8ba4029"}`; `pins {"bump": "TF_VERSION", "oracle": "1.3.6"}`; `pins {"bump": "tensorfold:tarball_sha256", "oracle": "7f9790480e0a0f4baef73eaf0a5168ffee6d0ddb0e8f11102908f7894d14eb32"}`; `pins {"bump": "vllm-flash:recipe_ref", "oracle": "01731a10c93dfab07ec6fabf6a30cde7f4bfc25d"}`; `pins {"bump": "vllm-flash:recipe_ref", "chars": 8, "oracle": "01731a10"}`.

## menu-number-leading-zero

The menu reads a build's number as the decimal number typed. The oracle checks it with `[ "$c" -ge 1 ]` and `-le` (decimal) and then picks the build with `${MODELS[$((c-1))]}`, whose arithmetic reads a number with a leading zero as octal: `010` passes as 10 and starts the 8th build, and `08` or `09` passes and then fails as an octal number (`value too great for base`), which ends the menu. The package starts the 10th build for `010` and the 8th for `08` (menu.py; tests/unit/test_menu.py runs `010` on both). Nothing is tolerated: no case types a number with a leading zero.

Tolerated: nothing (the cases avoid it).

## menu-interrupt

Ctrl-C during an action the menu runs. The oracle's menu runs each action as a child bash in the foreground (`self`, spark-llm.sh 1859-1862), with no job control and no trap: the terminal's SIGINT reaches both, and bash acts on it only once its child has ended, and only when the child died of it. A child whose program handled the SIGINT and exited, or a Cybench run, whose task timeout(1) keeps out of the terminal's process group so that the run carries on to its end (cybench-interrupt), ends normally: the menu prints its failure line (for a status other than 0) and shows itself again. The package runs each action in the menu's own process (cli._again), where a KeyboardInterrupt cannot say how the oracle's child would have ended, so Ctrl-C during any action ends the whole menu by SIGINT, as it ends any run (review of Task 26, F2). Nothing is tolerated: no case interrupts a menu.

Tolerated: nothing (the cases avoid it).

## wrapper-help

`spark-llm.sh -h` prints the wrapper's own header, as the oracle's prints its own: a short description, the oracle's flags block with its `see speedtest.py` pointing at `spark-llm speed --help` instead (the file no longer sits beside the script), and how each flag maps to the package's command. It leaves out the oracle's table of the nine engines and their formats: `--list` names each model's engines, and the README describes them, where the next phase adds engines (review of Task 27, F3). Nothing is tolerated: no case runs a wrapper (tests/unit/test_wrappers.py checks its help).

Tolerated: nothing (the cases avoid it).

## builds-added-since-v1

The package declares builds the oracle (v1.0.0) has no MODELS row for, each in a model file added after it (Task 32: Qwen4-35B-A3B, stock and abliterated, models/60-qwen4.toml; DeepSeek-V4.1-Flash-1214, ruling R32-8, models/70-deepseek41-1214.toml), so `list` and the menu show a row for each that the oracle does not. Their model files sort after every other, so they come last, and every build the oracle has keeps its menu number. Tolerated: on the package's side, each such build's `list` row and its menu row (numbered by its place in the registry), the whole line exactly, dropped; a row with another number or title, or one of the oracle's own builds, is reported. Unscoped: the rows show in `list` and in every menu case, whose actions are those its choices run (cases.Case.actions), and nothing else prints them. The cases never pick such a build: the menu's number past the last build is past the package's last (cases._menu), and no other case names one, since the oracle could not run it. The engine options added for these builds (polystrata's ple_table, arch and expert_profile; vllm's container_env) and vllm's refusal of a dflash spec on a build with no DFlash2 drafter change nothing for the oracle's builds, none of which sets those options or lacks a drafter (review of Task 32, I1, M2 and M8), so they need no tolerance. Nor do the strata engine's changes for 1214 (R32-8): its Engram options are optional, and the pack is given them only when a build names them, which every oracle build does; the pack's --model is the folder holding the shards, which is the set's own for the oracle's (their shards are at its top); and a file is fetched by curl when it is above huggingface_hub's 50 GB plain-HTTP limit, where the oracle names the Engram, the one file of theirs above it. 1214's folders (models/deepseek41-1214/) are outside the folder of the oracle's sets (models/deepseek41/), whose glob for links and sizes (st_fetch, st_need_gb) therefore finds none of its files. Nor does the link to a file another set holds (st_fetch, 634), now read from the link's own folder (review of Task 32 round 2, M1): for a name with no folder in it, the oracle's shards 1-3, it is the oracle's `../<set>/<name>` byte for byte, and the one name of theirs in a folder, the shared UD-Q8_K_XL/ shard, is in no set's folder in any case (kits.toml), so no case links it. There the oracle's link would dangle, as it would for 1214's IQ2_XXS/ shards. The start's record names a set's last shard by its number (round 2's N3): shard4_sha256, the oracle's key, for their sets of four.

Tolerated, on the package side: `pins {"added": "qwen4:llamacpp"}`; `pins {"added": "qwen4:vllm"}`; `pins {"added": "qwen4:polystrata"}`; `pins {"added": "qwen4-q8:llamacpp"}`; `pins {"added": "qwen4-abl:llamacpp"}`; `pins {"added": "qwen4-abl-mix31g:llamacpp"}`; `pins {"added": "deepseek41-1214:strata"}`.
