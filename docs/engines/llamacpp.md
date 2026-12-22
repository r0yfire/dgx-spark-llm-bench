# llama.cpp (`llamacpp`)

The llama.cpp server image for CUDA 13 on arm64, run in Docker. It reads the API key file, mounted read-only, with `--api-key-file`. Its image is pinned by digest ([What is pinned](../../README.md#what-is-pinned)).

CyberTiel drafts with the MTP head in its GGUF (`--spec-type draft-mtp`). Both Qwen3.8-Flash-Next models are loaded into memory with `--load-mode none` (this llama.cpp build refuses `--no-mmap`). The stock model (`flashnext`) runs without a drafter; `flashnext-abl` drafts with OrcaRouter's separate MTP draft model (`-md`, with the `--spec-draft-n-max 3` its model card recommends): on the Spark it decoded about 49% faster, for prompt reading 6-7% slower (see [Results](../results.md)). `LLAMA_ABL_MTP=off` runs it without the draft model; `spark-llm install flashnext-abl --engine llamacpp` downloads the draft model (4.1 GB) either way.

The Qwen4-35B-A3B builds (`qwen4`, `qwen4-q8`, `qwen4-abl`, `qwen4-abl-mix31g`) draft with the MTP head in their GGUF too (`--spec-type draft-mtp`), and run with the sampling their model cards recommend for thinking (`--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0`). All four draft 2 tokens (`--spec-draft-n-max 2`), the depth OrcaRouter's card gives for the abliterated ones; Unsloth's card names none, and llama.cpp's default is 3. One depth for all four keeps stock and abliterated like for like. Unsloth splits each stock GGUF in two, the second shard holding the model's n-gram table; llama.cpp is given the first and reads the second beside it, so each size has a folder of its own. These builds were added after the Bash tool and measured on 2026-12-22 ([Results](../results.md#single-prompts-all-19-builds)): the stock model on the UD-Q4_K_XL file decodes fastest of its builds, and the abliterated one on the Mix-33G file is the Cybench pick.

## Settings and logs

Settings: `LLAMA_IMAGE`, `LLAMA_ABL_MTP` and `LLAMA_EXTRA` (`TIEL_EXTRA` still works) ([Settings](../../README.md#settings)).

The server's log: `docker logs llm-<model>`.
