# Adding an engine, a model or a benchmark

Engines, models and benchmarks are folders and files inside the package, found by folder when spark-llm starts (`src/spark_llm/registry.py`). Adding one touches no shared code, though a model added since v1.0.0 needs a few lines in the tests that compare spark-llm with the Bash tool ([The tests](#the-tests)). Every file is checked against its schema (`src/spark_llm/schema.py`) when the registry loads, and an error names the file and the field.

```
src/spark_llm/
  models/<NN-family>.toml             a family's models and their builds, read in file-name order
  engines/<name>/engine.toml          one engine: what it is, its settings, images, pins, options
  engines/<name>/engine.py            its class, named ENGINE
  benchmarks/<name>/benchmark.toml    one benchmark: its settings, images, pins
  benchmarks/<name>/plugin.py         its class, named BENCHMARK, beside its data files
  tools.toml                          the tools installed from PyPI, each at a version
```

A folder's name is the engine's or benchmark's name with `-` as `_` (`vllm-flash` is `engines/vllm_flash/`). Work test first, against the fakes in `tests/fakes/` ([Contributing](../CONTRIBUTING.md)).

## A model build

A build is a model on one engine. Add a `[[models.builds]]` table to the model's family file, or a new `[[models]]` table for a new model, in the family's file or a new `models/<NN-family>.toml` (`NN` places it in `spark-llm list` and the menu, after the files before it). The fields are those of `Model` and `Build` in `src/spark_llm/schema.py`.

A model holds:

- `id`, the name every command takes, and `aliases`, other names for it;
- `thinking_off`, the request field that turns its thinking off (`{ chat_template_kwargs = { enable_thinking = false } }` for a Qwen chat template);
- `cybench_temperature` and `cybench_extra` (the sampling Cybench sends, together or neither), and `[models.aider]` (Aider's: its sampling, the template's thinking switch, and the `reasoning_effort` words it takes, `efforts`, with the `effort_message` any other `AIDER_EFFORT` gets). Without them the model can be started and measured for speed, but `spark-llm cybench run` and `spark-llm aider run` refuse it. Take the sampling from the model card ([Cybench](benchmarks/cybench.md), [Aider Polyglot](benchmarks/aider.md)). A model left without `[models.aider]` on purpose, as the DeepSeek models are, is named in `tests/unit/test_aider_settings.py`, which checks that every other model has it;
- its builds, at least one. The first is its default engine: `spark-llm start <model>` without `--engine` runs it.

A model has one build per engine. Two builds on one engine (two sizes of a GGUF, say) are two models, each with its own `id`, as `qwen4` and `qwen4-q8` are.

A build holds:

- `engine`, `title`, `folder` (under `models/` in the state folder) and `served` (the served model name), and `disk_gb`, the free space its install needs (80 GB when left out);
- `repo` and `revision`: the Hugging Face repo and the commit to download it at. Every build needs a revision; `tests/unit/test_pins.py::test_every_download_is_pinned` fails on one without. Take the full commit SHA of the revision you install, which for the repo's head is `sha` in `https://huggingface.co/api/models/<repo>/revision/main` (a gated repo answers it without a token). `spark-llm pins check` then reports whether the repo has moved on;
- `include`: the `--include` patterns of the download, when the build reads only some of the repo's files. Most engines serve the first GGUF in the build's folder (by name, as `ls` sorts it), so a folder holds one build's files only, and a split GGUF's shards all;
- `options`: what the engine needs to know about this model, as the engine's `[[options]]` declare them (its server's flags, a drafter, a context limit); an option the engine does not declare fails the registry load. Engine code holds no model names (`tests/unit/test_engine_contract.py::test_no_model_names_in_engine_code`), so whatever is particular to a model goes here. The engine's `[[options]]` say what each option is for, and its page what its builds have needed so far.

`spark-llm list` shows the new build, and `spark-llm --dry-run install <model> --engine <engine>` what its install would do.

### The tests

spark-llm's tests compare it with the Bash tool it replaces, `tests/oracle/spark-llm.sh`, whose `MODELS` table has the v1.0.0 builds only. A build added since has no row there, so:

- the unit tests that compare a build with the Bash tool take its builds only (`is_oracle_build` in `tests/unit/oracle_shell.py`), and those that compare whole tables the registry cut to them (`oracle_registry`). Test the new build's download (its `include` against the repo's files), what its install finds missing and how it starts in the engine's own test module, as `tests/unit/test_engine_llamacpp.py` and `test_engine_vllm.py` do for Qwen4: their `ADDED_SERVES` say, by model and engine, what each build added since installs and serves with, so a new build adds its entry there;
- the parity tests compare `spark-llm list` and the menu with the Bash tool's: add the build to the `pins` of `builds-added-since-v1` in `tests/parity/differences.toml` (`{ added = "<model>:<engine>" }`), in registry order (model files by name, then models and builds as each file lists them: `tests/parity/test_harness_added.py` checks it), and regenerate `tests/parity/INTENTIONAL_DIFFERENCES.md` ([Adding to it](../tests/parity/README.md#adding-to-it));
- the Spark tier (`tests/spark`) checks every build of the registry on the Spark, so it fails on a build that is not installed there, until it is (or `SPARK_LLM_SPARK_BUILDS` names the builds to check).

`tests/unit/test_pins_check.py` counts the Hugging Face pins from the registry, so a new build needs nothing there.

### The docs

A new model shows in:

- the README: the model table, the stock models in the warning under it, the gated repos under Requirements, the served names under API, a `Commands` example if it needs one, and the Acknowledgements. `tools/readme_numbers/` guards what the Bash tool's README said there (the engines table, the warning and the served names among it), in two ways. Each of its table rows is still a row, cell by cell, and a row whose first cell is an old row's is held to that row, unless the tool's `CHANGED_ROWS` names it: by file and first cell, with the one cell that may differ and the reason; the old row must then still be there elsewhere, as [From the Bash tool](from-the-bash-tool.md) keeps those. And each of its sentences with a number in it keeps every number, in order, with the word or number on each side of it, on one line; the rest of such a sentence, and a sentence with no number, may change. So name a new model in a row of its own (whose first cell is no old row's), in a sentence of its own, or in an old sentence away from its numbers, and change an old row's cell only through `CHANGED_ROWS`;
- [Results](results.md): the numbers the build's runs give, in the page's last section, [Bumped engines and new models](results.md#bumped-engines-and-new-models) (or one after it): its text is free, since `tools/readme_numbers/` holds the old results above it, and each old row and number there is never edited. What the README repeats from it is held to it: the rows of its two tables of the models added since (`NEW_SUMMARY`: a build's cell and an engine's cell for each row, so a build added to the README's tables is added there, with the caption's rule) must be, cell by cell, rows of the page's tables, and the numbers of a bullet that quotes a row (`NEW_RESULTS_CLAIMS`) must be that row's, in order. So must the old numbers its comparison tables say again (`COMPARISONS`, by each table's header): read left to right, the published sides of the `new vs published` cells are all the numbers of the old row the first two cells name, in order, in a row as wide as the table's header. Other text that quotes an old number is not held: check it against the old row. Until a run has measured a build, the page may list it in a table of its own, under `## Not yet measured` and a caption, after the last old table and above the new section: the tool's `UNMEASURED_ROWS` pins that table row by row (the build's cell and the engine's, exactly, with `not yet measured` in each result's cell, and the heading and the caption among `NEW_RESULTS_LINES`). The engine's cell may hold no number, so a version is left out of it (`Strata (its DeepSeek engine), DSpark`), and the build's cell may not start with a measured row's. Every build is measured now, so `UNMEASURED_ROWS` is empty and the page has no such table;
- each engine's page, for what is particular to the build there;
- the README's [What is pinned](../README.md#what-is-pinned): its table holds only the pins the package added over the Bash tool (`tests/unit/test_docs_pins.py`), so list a new build's revision under it, as the Qwen4 list does;
- [What is pinned](security.md#what-is-pinned), for its revision, and `CHANGELOG.md`.

## An engine

An engine is a folder with two files.

`engine.toml` declares it: `name`, `title`, `order` (its place in `status`, `stop` and `cleanup`), `kind` (`docker` or `native`), the `formats` it reads, and `auth`, how its server requires the API key (`native`: its own key option; `middleware`: vLLM's middleware; `proxy`: `auth-proxy.py` in front of it). Then what it needs:

- `[[env]]`: each environment setting it reads, with its `default`, and its check (`choices` or a `pattern`, and the `message` a bad value gets);
- `[[options]]`: what each build of it can or must carry;
- `[images]` by digest, with the tag each was read from in `[image_tags]`; `[pins]` for commits, releases and their SHA-256s; `[paths]` for its folders under the state folder;
- `must_refuse_extra`: routes beyond `/v1/chat/completions` that must refuse a request without the key;
- `[tracks]`, for `pins check` only: what a pin follows upstream, or `held: <reason>` for a pin that must not move ([Pins](pins.md)).

`engine.py` holds one class that subclasses `Engine` (`src/spark_llm/core/engine.py`), or `SingleNativeServer` for an engine that runs one native server, and names it `ENGINE`. The start and install flows call its hooks in a fixed order; a hook's default is what most engines do. The ones every engine writes are `missing` (what an install still has to fetch), `install`, `launch`, `check_alive` and `run_config` (what `.active.json` records). Others it may write: `check_settings`, `context`, `model_args`, `prepare` (files a start writes, such as a run config), `preview` (what a dry run prints instead), `after_ready`, `stop`, `status_lines`, and the folders, images and process identities it owns, which `status` and `cleanup` use.

An engine never touches the machine itself. It runs programs, reads and writes files, makes HTTP requests and starts processes through the context it is given (`ctx.cmd`, `ctx.files`, `ctx.http`, `ctx.procs`, `ctx.clock`, `ctx.console`), and `tests/unit/test_ports_only.py` fails on a module that does otherwise. The shared pieces in `src/spark_llm/core/` (downloads and SHA-256 checks, containers, native processes and their PID files, the key proxy, readiness and the key check) do most of the work. A native server gets the reduced environment of `core/allowlists.py`, never the caller's ([Security](security.md#credentials-in-your-shell)).

Then write its page, `docs/engines/<name>.md`, and add it to [the engines' list](engines/README.md).

## A benchmark

A benchmark is a folder with its `benchmark.toml` (settings, images and pins, as an engine's), its data files, and a `plugin.py` whose class subclasses `Benchmark` (`src/spark_llm/benchmarks/__init__.py`) and is named `BENCHMARK`. The class adds its own commands to the command line (`add_commands`: `spark-llm <benchmark> <action>`), and keeps a small contract: set up, run against the server that is running, summarize a results folder, and remove its containers and images in `cleanup`. A run that holds the benchmark lock takes it once the state folder exists, and every program it runs with the run's own environment gets the lock's holder, so a `spark-llm` it starts does not wait for its own lock. Its code holds no model names (`tests/unit/test_speed_benchmark.py::test_no_model_names_in_benchmark_code`): a model's benchmark settings live in its model file (Aider's in `[models.aider]`).

Then write its page, `docs/benchmarks/<name>.md`.

## Pins

Whatever a new engine, model or benchmark downloads is pinned: a build's revision, an image's digest (with its tag in `[image_tags]`), a checkout's commit, a release's SHA-256, a tool's version in `tools.toml`. `tests/unit/test_pins.py::test_every_download_is_pinned` walks the files and fails on a download without one, and [What is pinned](security.md#what-is-pinned) should list it.
