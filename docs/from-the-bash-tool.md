# Moving from the Bash tool

Version 1.0.0 of this repository was two Bash scripts, `spark-llm.sh` and `aider-polyglot.sh`, beside `speedtest.py` and `auth-proxy.py`. Version 2.0.0 is the `spark-llm` Python package, which does what they did. The last Bash version is commit `4c52fb6` on `main`, and `tests/oracle/` holds its scripts byte for byte; the [results](results.md) were measured with it.

## What stays the same

- The state folder (`SPARK_LLM_HOME`, default `~/spark-llm`), with every file name and format: the weights are not downloaded again, and results written by either tool read the same ([The state folder](files.md)). Two engines spark-llm builds at newer commits than the Bash tool, in checkouts of its own, so their first install downloads and builds again: PolyStrata's clones upstream into `polystrata-checkout/`, builds `strata-poly` (about 10 minutes) and installs the Strata engine there (the Bash tool's checkout is 2.7 GB on the Spark), and `vllm-flash`'s clones blazux's recipe into `blazux-checkout/` and builds its image from it. TensorFold `1.4.7` is a download too, unpacked beside the Bash tool's `1.3.6` in `tensorfold/`, and so are the newer vLLM and llama.cpp images ([below](#defaults-that-changed)).
- Every setting the README documents, with its name, default, check, message and exit status. Two defaults are pinned now, and three moved with the engines (below).
- What is measured and how: `speedtest.py` and `auth-proxy.py` are the Bash tool's files, unchanged, run the same way, and the Cybench and Aider subsets, patches and settings are the same.
- The containers, PID files and process markers each engine runs under, so a server either tool started can be reported and stopped by the other.
- The command line: `spark-llm.sh` and `aider-polyglot.sh` are still here. They read the old flags exactly as before and run the package's command for them ([Commands](../README.md#commands) maps each flag), with the same messages for a flag they refuse. They now need [uv](https://docs.astral.sh/uv/getting-started/installation/): without it, they stop and print that link.

## Defaults that changed

The two images the Bash tool pulled by tag are pinned by digest now, to the image each tag named on 2026-12-21 (newer than the ones the first results were measured with, and serving Qwen4; the results of [2026-12-22](results.md#bumped-engines-and-new-models) ran on them). spark-llm pulls them by digest when it installs a vLLM or llama.cpp build, so that first install downloads them again, and the images the Bash tool pulled by tag stay as they are until a cleanup removes them ([below](#what-cleanup-containers-removes)):

| Setting | Default in the Bash tool | Purpose |
|---|---|---|
| `VLLM_IMAGE` | `ghcr.io/aeon-7/aeon-vllm-ultimate:latest` | vLLM image built for the Spark |
| `LLAMA_IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-cuda13` | llama.cpp server image |

[Settings](../README.md#settings) has the package's defaults. Setting either variable runs that image as given, as before. The other downloads the Bash tool left floating are pinned too ([What is pinned](../README.md#what-is-pinned)).

Some engines moved past the Bash tool's pins, each for its own reason ([bumped-engines](../tests/parity/INTENTIONAL_DIFFERENCES.md#bumped-engines)): PolyStrata's upstream serves Qwen4 and now builds on aarch64 itself, TensorFold `1.4.7` is its latest release, with CUDA fixes for Flash-Next and FP8 KV, and blazux's recipe fixes a parser bug that could hide an answer already generated. PolyStrata's title still says "(r0yfire fork)", as v1.0.0 printed it. The first results were measured with the Bash tool's, which this table lists (those of [2026-12-22](results.md#bumped-engines-and-new-models) were measured with the package's):

| Setting | Default in the Bash tool | Purpose |
|---|---|---|
| `PS_REPO` / `PS_REF` | our fork / a pinned commit | PolyStrata source to build (and, for Qwen3.8-Flash-Next, the release whose engine and drafter it installs) |
| `TF_VERSION` / `TF_SHA256` | `1.3.6` / that release's tarball hash | TensorFold release, and the SHA-256 its tarball must match. Another version needs its own `TF_SHA256`. |

| Engine | What it runs here | How it runs |
|---|---|---|
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) | GGUF mixture-of-experts models | native: `strata-poly` built from [our fork](https://github.com/r0yfire/PolyStrata/tree/spark-aarch64) (CyberTiel), the Strata engine's signed release (Qwen3.8-Flash-Next) |

The Bash tool also built `vllm-flash`'s image from blazux's recipe at `01731a1` (the package: `26370b8`), which is not a setting. veloGB10 stays at the Bash tool's `v0.8.1`, in the Bash tool's folder: the Bash tool finds a running veloGB10 server by that release's path, so spark-llm moves to `v0.8.6`, its latest, only once the Bash tool no longer shares the state folder ([veloGB10](engines/velogb10.md)).

## What `cleanup containers` removes

`spark-llm cleanup containers` (and `weights` and `all`, which go on from it) stops every server, removes Cybench's containers and its network as the Bash tool's `--cleanup containers` does, then removes these images. A removal that fails (an image not there, or one a container still uses) is ignored, as in the Bash tool.

| Image | What is removed |
|---|---|
| vLLM and llama.cpp, at their defaults | The pinned image, by its digest, and the tag the Bash tool pulled (`ghcr.io/aeon-7/aeon-vllm-ultimate:latest`, `ghcr.io/ggml-org/llama.cpp:server-cuda13`). Docker removes an image once no tag names it, so this also removes the older image the Bash tool pulled by that tag, as the Bash tool's own cleanup does. |
| vLLM or llama.cpp set to another image (`VLLM_IMAGE`, `LLAMA_IMAGE`) | That image, by the name given, as in the Bash tool. |
| vllm-flash | The image spark-llm built, `qwen38-flash-dgx:v0.33-26370b82`. The one the Bash tool built, `qwen38-flash-dgx:v0.33-01731a10`, stays: `docker rmi qwen38-flash-dgx:v0.33-01731a10` removes it once the Bash tool no longer needs it. |
| vllm-myllmbox and SGLang | Their images, by the digest both tools pin. |
| Cybench's agent | The pinned image, by its digest, and the tag the Bash tool ran (`cybench/cybench:latest`). |

Neither tool removes the base image that `vllm-flash`'s image is built from, or Aider's image.

## What the Bash tool pinned

Its README said:

> What is pinned: PolyStrata's source (a commit of our fork, `PS_REF`); the Strata engine (the signed package of that release's update feed: PolyStrata's updater checks the signature, and every start checks each file against the package's manifest); the DFlash2 drafter (PolyStrata's pinned size and SHA-256; a start refuses a file that does not match); the stock Qwen3.8-Flash-Next files (the Hugging Face revision PolyStrata pins); the stock Qwen3.8-27B files (the revisions measured); Strata v0.2.13 (its commit), its DeepSeek engine package (the SHA-256 recorded in the script, then the package's signed manifest; every start checks each file against the manifest); every DeepSeek file (its SHA-256: Strata's pins, and the Hub's at the pinned revision for AtomicChat's shard 4); TensorFold's release tarball (its SHA-256, `TF_SHA256`, recorded in the script; another `TF_VERSION` needs its own `TF_SHA256`); veloGB10's release tarball (its SHA-256, recorded in the script); blazux's recipe for `vllm-flash` (its commit, and through it the base image's digest and the checksum of every file its Dockerfile adds; the image is built here); myllmbox's kit for `vllm-myllmbox` (its commit, and the image by digest); SGLang's Inkling image (by digest); Inkling-2-Mini heretic and hibrid48-uncensored (the revisions measured); and the MLX 4-bit, EXL3 and ModelOpt NVFP4 builds of Qwen3.8-Flash-Next Uncensored (the revisions measured). What is not: the container images are pulled by tag (set `VLLM_IMAGE` / `LLAMA_IMAGE` to `image@sha256:<digest>` to pin them; `docker image inspect --format '{{index .RepoDigests 0}}' <image>` prints the digest you have), the Hugging Face CLI and `ninja` come from PyPI unpinned, PolyStrata's and Strata's Python requirements and the CUDA wheels by version but without hashes, OrcaRouter's Qwen3.8-Flash-Next files at the repo's current revision, and vLLM runs with `--trust-remote-code` on the model repo.

The package pins all that this says is not pinned, but for two things. PolyStrata's and Strata's Python requirements still resolve at install time (the CUDA wheels by version, without hashes: [What floats and why](security.md#what-floats-and-why)). And vLLM still runs with `--trust-remote-code` on the model repo, now at its pinned revision. [What is pinned](security.md#what-is-pinned) lists the package's pins.

## What is new

- A lock, `.bench.lock` in the state folder, so two installs, starts or benchmark runs never overlap. `--no-wait` makes a run fail at once instead of waiting.
- `spark-llm pins check`, which reports the pins upstream has moved past ([Pins](pins.md)).
- Global `--version`.

## Differences on purpose

The package differs from the Bash tool in a few places on purpose: the pins and the lock above, stricter safety checks before anything is deleted, and edge cases (invalid input, broken files) where it prints a plain error instead of a traceback or a shell message. The [changelog](../CHANGELOG.md) lists each one, and [tests/parity/INTENTIONAL_DIFFERENCES.md](../tests/parity/INTENTIONAL_DIFFERENCES.md) gives the details the parity tests hold the package to.
