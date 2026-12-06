# llama.cpp (`llamacpp`)

The llama.cpp server image for CUDA 13 on arm64, run in Docker. It reads the API key file, mounted read-only, with `--api-key-file`. Its image is pinned by digest ([What is pinned](../../README.md#what-is-pinned)).

CyberTiel drafts with the MTP head in its GGUF (`--spec-type draft-mtp`). Both Qwen3.8-Flash-Next models are loaded into memory with `--load-mode none` (this llama.cpp build refuses `--no-mmap`). The stock model (`flashnext`) runs without a drafter; `flashnext-abl` drafts with OrcaRouter's separate MTP draft model (`-md`, with the `--spec-draft-n-max 3` its model card recommends): on the Spark it decoded about 49% faster, for prompt reading 6-7% slower (see [Results](../results.md)). `LLAMA_ABL_MTP=off` runs it without the draft model; `spark-llm install flashnext-abl --engine llamacpp` downloads the draft model (4.1 GB) either way.

## Settings and logs

Settings: `LLAMA_IMAGE`, `LLAMA_ABL_MTP` and `LLAMA_EXTRA` (`TIEL_EXTRA` still works) ([Settings](../../README.md#settings)).

The server's log: `docker logs llm-<model>`.
