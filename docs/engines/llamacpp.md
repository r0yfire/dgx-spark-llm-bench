# llama.cpp (`llamacpp`)

The llama.cpp server image for CUDA 13 on arm64, run in Docker. It reads the API key file, mounted read-only, with `--api-key-file`. Its image is pinned by digest ([What is pinned](../../README.md#what-is-pinned)).

CyberTiel drafts with the MTP head in its GGUF (`--spec-type draft-mtp`). Both Qwen3.8-Flash-Next models are loaded into memory with `--load-mode none` (this llama.cpp build refuses `--no-mmap`). The stock model (`flashnext`) runs without a drafter; `flashnext-abl` drafts with OrcaRouter's separate MTP draft model (`-md`, with the `--spec-draft-n-max 3` its model card recommends): on the Spark it decoded about 49% faster, for prompt reading 6-7% slower (see [Results](../results.md)). `LLAMA_ABL_MTP=off` runs it without the draft model; `spark-llm install flashnext-abl --engine llamacpp` downloads the draft model (4.1 GB) either way.

The Qwen4-35B-A3B builds (`qwen4`, `qwen4-q8`, `qwen4-abl`, `qwen4-abl-mix31g`) draft with the MTP head in their GGUF too (`--spec-type draft-mtp`), and run with the sampling their model cards recommend for thinking (`--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0`). All four draft 2 tokens (`--spec-draft-n-max 2`), the depth OrcaRouter's card gives for the abliterated ones; Unsloth's card names none, and llama.cpp's default is 3. One depth for all four keeps stock and abliterated like for like. Unsloth splits each stock GGUF in two, the second shard holding the model's n-gram table; llama.cpp is given the first and reads the second beside it, so each size has a folder of its own. These builds were added after the Bash tool and measured on 2026-12-22 ([Results](../results.md#single-prompts-all-19-builds)): the stock model on the UD-Q4_K_XL file decodes fastest of its builds, and the abliterated one on the Mix-33G file is the Cybench pick.

## Images

Qwen4-35B-A3B reads images, but OrcaRouter's abliterated GGUFs are text-only (its card: vision not measured). With `LLAMA_VISION=on`, `qwen4-abl` and `qwen4-abl-mix31g` are given Unsloth's image projector of the stock model (`--mmproj`, `mmproj-F16.gguf`, 0.9 GB): abliteration changed the language weights, not the vision tower, and the projector's output width is the model's. The start then says `vision`, and requests may carry `image_url` parts. `spark-llm install` downloads the projector into the build's folder whatever `LLAMA_VISION` says, so turning it on needs no new install; a start with it on and the file absent names the file and stops nothing.

It is off by default: the projector and its buffers take memory a long context can use instead. While it is loaded, llama.cpp turns off a `--context-shift` or `--cache-reuse` given in `LLAMA_EXTRA` (both are off by default); the prompt cache still works. The MTP head keeps drafting: llama.cpp feeds image embeddings to the drafter too. Other llama.cpp builds ignore `on` and `off` (any other value is refused on a llama.cpp start), and other engines never read the setting.

```bash
LLAMA_VISION=on spark-llm start qwen4-abl
```

Each image takes at least 1024 tokens (`--image-min-tokens 1024`, the builds' option `mmproj_args`). llama.cpp warns that Qwen-VL models need that many, and with its default of 256 a short line of text in a 1024x256 image lost a brace. `LLAMA_EXTRA` comes after these flags on the command line, so `LLAMA_EXTRA="--image-min-tokens 256"` sets a lower minimum.

Measured on the Spark on 2026-12-31, `qwen4-abl` with a 262144 context, each start fresh:

| | Memory in use after the start | Decode 4k / 16k / 32k (tok/s) | Prefill 4k / 16k / 32k (tok/s) |
|---|---|---|---|
| `LLAMA_VISION=off` | 43,850 MiB | 87.3 / 90.1 / 86.5 | 1,940 / 1,997 / 1,974 |
| `LLAMA_VISION=on`, without the image minimum | 44,973 MiB | 91.0 / 89.1 / 85.3 | 1,954 / 1,994 / 1,964 |
| `LLAMA_VISION=on`, with the minimum of 1024 | 44,962 MiB | not measured | not measured |

The projector takes about 1.2 GB (1,123 MiB); text speed is the same within run-to-run noise (the medians of `spark-llm speed 4k,16k,32k`, three runs each). The minimum took no more memory and does not touch text requests; a small image with its 1024 tokens took 0.9 s to read, against 0.3 s at 256 tokens. The runs with the minimum passed it through `LLAMA_EXTRA`, at the end of the command line, where the builds now pass it before `--host`; llama.cpp reads the same value either way. `qwen4-abl` named the color of an image and that of one of its four quadrants, copied a line of text and a password from a terminal screenshot exactly, and still made tool calls with the projector loaded; `qwen4-abl-mix31g` named the color and copied the line of text.

## Settings and logs

Settings: `LLAMA_IMAGE`, `LLAMA_ABL_MTP`, `LLAMA_VISION`, `LLAMA_EXTRA` (`TIEL_EXTRA` still works) and `QWEN4_MMPROJ_REPO`, the repo of the abliterated Qwen4's image projector ([Settings](../../README.md#settings)).

The server's log: `docker logs llm-<model>`.
