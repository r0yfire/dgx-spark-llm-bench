# Moving from the Bash tool

Version 1.0.0 of this repository was two Bash scripts, `spark-llm.sh` and `aider-polyglot.sh`, beside `speedtest.py` and `auth-proxy.py`. Version 2.0.0 is the `spark-llm` Python package, which does what they did. The last Bash version is commit `4c52fb6` on `main`, and `tests/oracle/` holds its scripts byte for byte; the [results](results.md) were measured with it.

## What stays the same

- The state folder (`SPARK_LLM_HOME`, default `~/spark-llm`), with every file name and format: nothing is downloaded again, and results written by either tool read the same ([The state folder](files.md)).
- Every setting the README documents, with its name, default, check, message and exit status. Two defaults are pinned now (below).
- What is measured and how: `speedtest.py` and `auth-proxy.py` are the Bash tool's files, unchanged, run the same way, and the Cybench and Aider subsets, patches and settings are the same.
- The containers, PID files and process markers each engine runs under, so a server either tool started can be reported and stopped by the other.
- The command line: `spark-llm.sh` and `aider-polyglot.sh` are still here. They read the old flags exactly as before and run the package's command for them ([Commands](../README.md#commands) maps each flag), with the same messages for a flag they refuse. They now need [uv](https://docs.astral.sh/uv/getting-started/installation/): without it, they stop and print that link.

## Defaults that changed

The two images the Bash tool pulled by tag are pinned by digest now, to the image each tag was on the Spark:

| Variable | Default in the Bash tool | Purpose |
|---|---|---|
| `VLLM_IMAGE` | `ghcr.io/aeon-7/aeon-vllm-ultimate:latest` | vLLM image built for the Spark |
| `LLAMA_IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-cuda13` | llama.cpp server image |

[Settings](../README.md#settings) has the package's defaults. Setting either variable runs that image as given, as before. The other downloads the Bash tool left floating are pinned too ([What is pinned](../README.md#what-is-pinned)).

## What is new

- A lock, `.bench.lock` in the state folder, so two installs, starts or benchmark runs never overlap. `--no-wait` makes a run fail at once instead of waiting.
- `spark-llm pins check`, which reports the pins upstream has moved past ([Pins](pins.md)).
- Global `--version`.

## Differences on purpose

The package differs from the Bash tool in a few places on purpose: the pins and the lock above, stricter safety checks before anything is deleted, and edge cases (invalid input, broken files) where it prints a plain error instead of a traceback or a shell message. The [changelog](../CHANGELOG.md) lists each one, and [tests/parity/INTENTIONAL_DIFFERENCES.md](../tests/parity/INTENTIONAL_DIFFERENCES.md) gives the details the parity tests hold the package to.
