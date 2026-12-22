# Contributing

spark-llm is a Python package (`src/spark_llm/`) run with [uv](https://docs.astral.sh/uv/). Its main users are the owner and Claude; others are welcome to clone it, run it and send changes. [Adding an engine, a model or a benchmark](docs/adding.md) describes the plugin folders.

## Setup

```bash
git clone https://github.com/r0yfire/dgx-spark-llm-bench.git
cd dgx-spark-llm-bench
uv sync                         # .venv with the package and its dev tools (pytest, ruff, mypy)
uv run pytest tests/unit        # the unit tests: no GPU, no Docker, no network
```

The package needs Python 3.15 or newer, which uv downloads when the machine has none. Its one runtime dependency is pydantic; any other needs a written reason.

## Tests

Write the test first, watch it fail, then write the code. Everything that touches the machine (programs, processes, files, HTTP, the clock, the terminal) goes through the interfaces in `src/spark_llm/ports.py`, and `src/spark_llm/cli.py` is the only place that builds the real ones. Unit tests use the fakes in `tests/fakes/`.

| Folder | What | Where it runs |
|---|---|---|
| `tests/unit/` | the logic, against the fakes | anywhere, in seconds |
| `tests/integration/` | the real adapters against local stand-ins: a fake OpenAI-compatible server, a dummy native process, a small container, local HTTP servers | the Spark (it needs Linux and Docker) |
| `tests/parity/` | the package and the Bash tool run the same cases, and their traces must match ([tests/parity/README.md](tests/parity/README.md)) | the Spark, inside an OS sandbox |
| `tests/spark/` | the real installation: every build's lifecycle, what it exposes, where the key goes ([below](#the-spark-tier)) | the Spark, by hand, with nothing serving; never in the gate |
| `tests/oracle/` | not tests: the Bash tool, byte for byte, which the parity tests run | |

No test in the integration or parity tiers may be marked to fail or skip; the gate checks it.

`tests/unit/sse/` holds streamed chat responses for `speedtest.py`'s rate tests. Each `<name>.json` there names its stream (`<name>.sse`) and is a recording, replayed through `speedtest.py` by `tests/unit/test_recorded_sse.py`, which must give the record `speedtest.py` computed when it was recorded. A new one is recorded on the Spark from a serving build (`tests/unit/sse_recording.py` shows how) and comes into the repository only through the secret scan. The six `recorded-<family>` pairs (llamacpp, sglang, strata, tensorfold, velogb10, vllm) are the verification's recordings from the Spark, their streams byte for byte and their `.json` files as recorded but for the `stream` name; the tests in that file replay every recording through the oracle's `speedtest.py` too, and check each family's rates against the numbers its own stream and readings give. That file lists the recordings it expects: a new `recorded-<family>` pair also needs its name in `FAMILY_NAMES` and its row in `MEASURED` there.

## The gate

`tools/gate.sh` runs before every commit, and both halves must pass:

```bash
git fetch -q origin main        # the gate compares tests/oracle/ with origin/main and never fetches
SPARK_LLM_GATE_HOST=user@spark tools/gate.sh            # both halves
tools/gate.sh --mac             # the Mac half only
tools/gate.sh --help            # what it runs, and its settings
```

The Mac half runs `uv sync --locked`, ruff, ruff's format check, mypy, the unit tests, the secret scan, the docs checks and the oracle drift check. The Spark half copies the working tree to the Spark and runs the integration and parity tiers there, holding the benchmark lock. The copy takes untracked files too, so the gate names any untracked file under `tests/` before it (a warning: commit it, or remove it, before trusting the run). Extra pytest args after `--` may select tests (`-k`, `-m`) or change the report; a run they narrowed ends `gate: passed (both, narrowed by -k/-m)`, never like a full run's `gate: passed (both)`. `SPARK_LLM_GATE_SSH_OPTS` passes ssh options, and `SPARK_LLM_GATE_LITERALS_FILE` names a file of secret values the scan must not find.

## The Spark tier

`tests/spark/` checks the real installation on the Spark: every build's install (nothing downloaded), start, the harness's own key probes, status and stop, with nothing left running (`test_lifecycle.py`); what each server listens on, and that the LAN address refuses every probe without the key (`test_exposure.py`); and that canary credentials and the key reach no server's environment, command line or log, no tool's output, nor any file of the state folder (`test_no_key_leaks.py`). It starts and stops every model, so it runs only by hand, with the owner's OK, while nothing serves and no benchmark runs. The gate never selects it: pyproject's `addopts` leaves out the `spark` marker, and it is skipped unless `SPARK_LLM_SPARK_TESTS=1`.

```bash
# on the Spark, in the checkout under test, after uv sync
SPARK_LLM_SPARK_TESTS=1 uv run pytest -m spark tests/spark -v
SPARK_LLM_SPARK_TESTS=1 SPARK_LLM_SPARK_BUILDS=cybertiel:llamacpp uv run pytest -m spark tests/spark   # one build
```

Where it runs is a choice, and the real state folder and the tool's ports are used only when asked:

| Setting | Default | Other values |
|---|---|---|
| `SPARK_LLM_SPARK_TESTS_HOME` | `scratch`: a scratch state of the state folder (`SPARK_LLM_HOME`, default `~/spark-llm`), mounted when the run begins and unmounted and removed at its end | `real`: the state folder itself; or an absolute folder, used as it is |
| `SPARK_LLM_SPARK_TESTS_PORTS` | `free`: three free high ports for `PORT`, `VG_PORT` and `SG_PORT` | `default`: the tool's (`PORT`, `VG_PORT`, `SG_PORT`, else 8000, 8001 and 8002); or three ports, `PORT,VG_PORT,SG_PORT` |
| `SPARK_LLM_SPARK_TESTS_SCRATCH` | the state folder's parent | where the scratch state's area is made (its upper layer takes every write the run makes, so give it room) |

The scratch state (`tests/spark/scratch.py`) is an overlay mount: the real state folder is its read-only lower layer, and the upper and work layers sit in a new area under `SPARK_LLM_SPARK_TESTS_SCRATCH`; the merged mount is the state the run works on. Every write through it lands in the upper layer (a write to an existing file copies it up first, so an in-place write such as `curl -o` never reaches the real file), the weights are read in place, and a container's bind mount of a merged path sees the merged tree. Before anything runs on it, the scratch is prepared. Only the run markers at its top are hidden (the key, `.active`, `.active.json`, the lock and the PID files), so the first start makes the scratch's own key. Every spelling of the state's path is made the scratch's own: in every text file (a venv's script shebangs, `activate`, `pyvenv.cfg`, `.pth` files, editable finders, a build's Makefiles, `-I/state/include` included), and in every absolute link, the path read as the file system reads it (`//`, `/./`, `..`, a trailing slash, another path to the same folder through a link); so the scratch's venvs and tools are its own, and a `pip` run in it installs into it. Then every link is judged from its own place in the scratch, read as text and through the links on its way, broken or not: one that lands in the real state, in the state's parent folder, or anywhere outside the scratch refuses the scratch, naming each such link. Two kinds may stay, and the evidence lists them: a container's own path (an absolute target under a folder the host does not have, away from `/home`, `$HOME`, the state and its parent: `/src/...`, `/npm-install/...`), listed by that folder; and a file no one here can write, outside `/home`, the state and its parent (a venv's `bin/python` -> `/usr/bin/python3`), listed by the file. A venv on an interpreter this user can write (Homebrew's, uv's under `$HOME`) refuses the scratch. A regular file of the state that this user cannot read (one a container wrote as root, mode 600) is not refused. It is left as it is and, outside `verification/` (the harness's own evidence folder), listed in the evidence with its path, owner, mode and size: the overlay keeps it read-only to the scratch (a write copies it up), the rewrite cannot apply to it, and the fingerprint covers it by its metadata. A file this user cannot read but can write refuses the scratch, and so does a FIFO, socket or device. A text that names the state from the home folder (`~/spark-llm`, `$HOME/spark-llm`), a form the rewrite does not change, is listed too. Nothing else is left out, and anything that cannot be done (an unreadable folder of the state, say) stops the run before it begins. A binary file that names the state's path (a compiled library's search path, a `.pyc`'s source path) is not rewritten: what guards against a write through one is the real state's fingerprint (every entry's type, size, mtime, inode, mode and link target, `verification/` aside), taken before the mount and compared after the unmount; any change fails the run.

The mount needs root: the tier runs `sudo -n mount -t overlay ...` and, at its end, `sudo -n umount` and `sudo -n rm -rf --one-file-system` for the area (the overlay's work folder and files a container wrote are root's), so the user running it needs those without a password. Under `SPARK_LLM_SPARK_TESTS=1`, the two key scans (`tests/spark/test_no_key_leaks.py`) also read each file of the state this user cannot read as root, with `sudo -n /usr/bin/dd if=PATH iflag=nofollow,nonblock,noctty bs=1M status=none count=<SIZE+1>B` (`dd` by its absolute path, not found through sudo's `secure_path`), so the user running it needs `sudo -n /usr/bin/dd` without a password too. `dd` is handed the path, never the key. It reads only a regular file under the scan's root that is at most `SPARK_LLM_SPARK_SCAN_LIMIT_MB` large, with a plain folder at every step of its path, and at most one byte more than the file's size (`count` is the file's size plus one, in bytes: `count=1025B` for a 1,024-byte file); after the read the folders and the file must be the same ones (device and inode, and the file's size and mtime) and the bytes exactly its size (`RootReader` in `tests/spark/observe.py`). A file not read that way is unreadable, which fails the scan. A failed mount, a refused scratch or a failed preparation leaves nothing mounted or made. The overlay itself is checked by the gate's integration tier on the Spark, on a stand-in state in the test's own temporary folder (`tests/integration/test_scratch_overlay.py`; that tier runs without the owner's OK, with the same `sudo -n mount|umount|rm` the tier runs, each only once its exact shape is the scratch's and every path in it is inside the test's own temporary folder). Set `SPARK_LLM_SPARK_SCRATCH_RECORD` to a file to keep the scratch's evidence: what its preparation did, the container paths and read-only files its links may reach, the files it left as they were (unreadable to this user) and the texts it could not rewrite, and how it closed (`verify/spark_tier.sh` sets it).

- It refuses to begin while anything runs: an engine or proxy process, one of our containers (even an exited one, which `docker ps -a` lists: removing it is the owner's call), the tool's ports or its own in use, a PID file, a holder of the benchmark lock, or an Aider or Cybench container. So it never stops a server it did not start, and at its end it stops what it started, then, once nothing runs from its scratch state, unmounts it, removes it and compares the real state with its fingerprint. A scratch state something still runs from stays mounted, named in the error.
- It runs the package as a program, with fresh canary values for `HF_TOKEN`, `OPENAI_API_KEY` and `CC`. It never takes the benchmark lock itself and never signals a process: only `spark-llm stop` stops a server. An install it is about to run must find the build installed (a dry-run start says what is missing): the tier never downloads one.
- Its other settings: `SPARK_LLM_SPARK_CLI` (the package's command; default this interpreter's `-m spark_llm`), `SPARK_LLM_SPARK_BUILDS` (`model:engine`, comma-separated), `SPARK_LLM_SPARK_LAN` (the address the exposure probes use; default the source of the default route), `SPARK_LLM_SPARK_RX_LIMIT_MB` (what an install may receive, 256), `SPARK_LLM_SPARK_SCAN_LIMIT_MB` (files above it are listed, not read, 256), `SPARK_LLM_SPARK_MEM_TOLERANCE_GIB` (4) and `SPARK_LLM_SPARK_STOP_WAIT` (seconds a stop may take to leave nothing running, 180).
- A new test there takes its place in `tests/spark/session.py` (`STEPS`, `LOOPBACK_STEP` or `FINAL`); one without a place is refused. Its pure logic gets unit tests with made-up machine output (`tests/unit/test_spark_observe.py`, `tests/unit/test_spark_session.py`, `tests/unit/test_spark_scratch.py`).
- Never pass `-l` (`--showlocals`): it prints every local of a failing test, the key included.

## Style

- ruff (lint and format, lines of 120), and mypy in strict mode on `src/`.
- A module that grows past 1,000 lines becomes a package folder whose `__init__.py` re-exports its public names.
- Printed messages, settings and file formats stay as the Bash tool had them, unless the change is listed as an intentional difference ([tests/parity/README.md](tests/parity/README.md#adding-to-it)) and in the [changelog](CHANGELOG.md).
- Commit messages are plain sentences that say what the commit does.
- Never commit a key, a token, the Spark's address or anything recorded from it unscanned: the secret scan runs in the gate.

## Docs

The README says what the tool is, its results and how to start; everything else is under `docs/`. Write in US English, in short, plain sentences, with no em dashes. The gate checks three things:

- `tools/check_links.py`: every link inside the repository leads to a file, folder or heading that exists.
- `tools/readme_numbers/` (run as `python -I tools/readme_numbers`), on the README at `tests/oracle/ORACLE_COMMIT` (the Bash tool's results). It reads tables as GitHub renders them, inside blockquotes and alerts too, and a row's first cell as GitHub shows it: escapes and entities decoded, formatting and links dropped. What it pins, with the reasons, is in `tools/readme_numbers/pinned.py`.
  - The results: its `## Results` section is in the README's Results section (its old headings at any level, and the README's Summary) and in `docs/results.md`, line for line and in the old order. Every line there is one of its lines, with only white space, heading levels and link targets inside the repository normalized, but for the few lines of the new text's own that the tool names (`NEW_RESULTS_LINES`), none with a number. Its results tables are whole in `docs/results.md`. The README's results hold only the summary's tables, and under each caption `SUMMARY` pins the rows by their line numbers in the old README: the old table's header, then the rows chosen.
  - Elsewhere, each of its table rows is a row of `README.md` or `docs/`, cell by cell. A row whose first cell names an old result (a build, a task) is held to that old row, under that row's table's header; any other row with an old row's first cell and width is one of the old rows. Each of its sentences that holds a number is on one line, with every number and the words on each side of it.
  - Measured results are never recomputed or edited. A row or line changed on purpose is listed in the tool (`CHANGED_ROWS`, `UNCHANGED_EXCEPT`), with the reason.
  - A new measurement goes in the last section of `docs/results.md`, [Bumped engines and new models](docs/results.md#bumped-engines-and-new-models) (or one after it), with how it was measured. The guard holds the old results above that section, and of the section itself three things only: the rows the README copies from it (`NEW_SUMMARY`), the numbers of a README line that quotes one of its rows (`NEW_RESULTS_CLAIMS`), and in its tables that compare builds measured again with their published rows (`COMPARISONS`), the published side of each `new vs published` cell: read left to right, the published sides must be all the numbers of the old row the first two cells name, in order, in a row as wide as its table's header. The rest of the section is not held: a row named exactly like an old result there, or a sentence that quotes an old number, can say it wrong and pass, so check such a restatement against the old row by hand. Outside the results, a row named exactly like an old result is held to that row, so a new build there is named apart from the old rows, as the old README's "(earlier)" rows do.
  - A new `ORACLE_COMMIT` whose README moved its lines means updating `SUMMARY` in `tools/readme_numbers/pinned.py`: its numbers are line numbers of the README at `ORACLE_COMMIT`.
- `grep -rn` finds no em dash in `README.md`, `docs`, `CONTRIBUTING.md` or `CHANGELOG.md`.

Each claim in [docs/security.md](docs/security.md) names the test or gate check that proves it. A change to what it describes changes that page and its test together.

## Merging a pull request

`tools/oracle_drift.py`, in the gate, checks that `tests/oracle/` is the Bash tools as they are at `ORACLE_COMMIT`, and that `main` has not changed them since. It follows them along `main`'s own commits (its first-parent line) from `ORACLE_COMMIT`, so `ORACLE_COMMIT` must stay one of those commits.

- Merge with GitHub's merge button: a merge commit, a squash or a rebase all keep the check working.
- Do not fast-forward `main` locally to a branch that has merged `main`. If the branch also ported a fix from `main` (below), its `ORACLE_COMMIT` is then no longer one of `main`'s own commits, and the check exits 2 for every later checkout until the tool changes. If it did not port the fix, the same fast-forward hides the lost fix: the check passes.

## Porting a later fix from `main`

Until this package's pull request merges, the Bash tool is still the tool on `main`. A fix made there after `ORACLE_COMMIT` fails the gate's drift check (exit 1), naming the commit. To port it:

1. Make the same change in the package, test first.
2. In the same commit, copy the Bash tools as `main` has them at the commit the check names into `tests/oracle/` (`git show <commit>:<file> > tests/oracle/<file>`, for each of `spark-llm.sh`, `aider-polyglot.sh`, `auth-proxy.py`, `speedtest.py` and `aider-subset-60.txt`), and write that commit's full hash into `tests/oracle/ORACLE_COMMIT`. Keep the scripts' executable bit.
3. A fix to `speedtest.py`, `auth-proxy.py` or `aider-subset-60.txt` goes into the package's copy too: tests check that each copy is the oracle's, byte for byte.
4. Check that the oracle's `python3 -` and `python3 -c` programs still open no socket and write only under `$BASE`, `$HOME` or `TMPDIR`: the parity tier runs them for real on the Spark.
5. If `main`'s README changed (new results, say), bring the change into `README.md` or `docs/`: `tools/readme_numbers/` reads the README at the new `ORACLE_COMMIT`. Update `SUMMARY` in `tools/readme_numbers/pinned.py` when the lines it names moved.
6. Run the gate, both halves.
