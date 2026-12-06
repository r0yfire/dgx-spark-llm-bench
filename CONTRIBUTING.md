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
| `tests/oracle/` | not tests: the Bash tool, byte for byte, which the parity tests run | |

No test in the integration or parity tiers may be marked to fail or skip; the gate checks it.

## The gate

`tools/gate.sh` runs before every commit, and both halves must pass:

```bash
git fetch -q origin main        # the gate compares tests/oracle/ with origin/main and never fetches
SPARK_LLM_GATE_HOST=user@spark tools/gate.sh            # both halves
tools/gate.sh --mac             # the Mac half only
tools/gate.sh --help            # what it runs, and its settings
```

The Mac half runs `uv sync --locked`, ruff, ruff's format check, mypy, the unit tests, the secret scan, the docs checks and the oracle drift check. The Spark half copies the working tree to the Spark and runs the integration and parity tiers there, holding the benchmark lock. `SPARK_LLM_GATE_SSH_OPTS` passes ssh options, and `SPARK_LLM_GATE_LITERALS_FILE` names a file of secret values the scan must not find.

## Style

- ruff (lint and format, lines of 120), and mypy in strict mode on `src/`.
- A module that grows past 1,000 lines becomes a package folder whose `__init__.py` re-exports its public names.
- Printed messages, settings and file formats stay as the Bash tool had them, unless the change is listed as an intentional difference ([tests/parity/README.md](tests/parity/README.md#adding-to-it)) and in the [changelog](CHANGELOG.md).
- Commit messages are plain sentences that say what the commit does.
- Never commit a key, a token, the Spark's address or anything recorded from it unscanned: the secret scan runs in the gate.

## Docs

The README says what the tool is, its results and how to start; everything else is under `docs/`. Write in US English, in short, plain sentences, with no em dashes. The gate checks three things:

- `tools/check_links.py`: every link inside the repository leads to a file, folder or heading that exists.
- `tools/readme_numbers.py`, on the README at `tests/oracle/ORACLE_COMMIT` (the Bash tool's results). Its `## Results` section is in the README's Results section (its old headings at any level, and the README's Summary) and in `docs/results.md`, line for line: every line there is one of its lines, with only white space, heading levels and link targets inside the repository normalized, but for the few lines of the new text's own the tool names, none with a number. Its results tables are whole in `docs/results.md`, and the README's tables there are a selection of one, row for row. Elsewhere, each of its table rows is a row of `README.md` or `docs/`, cell by cell, and a copy of one of its tables keeps that table's rows; each of its sentences that holds a number is on one line, with every number and the words on each side of it. Measured results are never recomputed or edited; new results go beside them, with how they were measured. A row or line changed on purpose is listed in the tool, with the reason.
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
5. If `main`'s README changed (new results, say), bring the change into `README.md` or `docs/`: `tools/readme_numbers.py` reads the README at the new `ORACLE_COMMIT`.
6. Run the gate, both halves.
