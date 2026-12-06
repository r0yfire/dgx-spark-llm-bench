# Adding an engine, a model or a benchmark

Engines, models and benchmarks are folders and files inside the package, found by folder when spark-llm starts (`src/spark_llm/registry.py`). Adding one touches no shared code. Every file is checked against its schema (`src/spark_llm/schema.py`) when the registry loads, and an error names the file and the field.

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

A build is a model on one engine. Add a `[[models.builds]]` table to the model's family file, or a new `[[models]]` table (with its `id`, `thinking_off` and at least one build) for a new model. A model's first build is its default engine. A build holds:

- `engine`, `title`, `folder` (under `models/` in the state folder), `served` (the served model name) and `disk_gb`;
- `repo` and `revision`: the Hugging Face repo and the commit to download it at. Every build needs a revision; `tests/unit/test_pins.py::test_every_download_is_pinned` fails on one without;
- `include`: the `--include` patterns of the download, when the build reads only some of the repo's files;
- `options`: what the engine needs to know about this model, as the engine's `[[options]]` declare them (its server's flags, a drafter, a context limit). Engine code holds no model names (`tests/unit/test_engine_contract.py::test_no_model_names_in_engine_code`), so whatever is particular to a model goes here.

`spark-llm list` shows the new build, and `spark-llm --dry-run install <model> --engine <engine>` what its install would do.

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
