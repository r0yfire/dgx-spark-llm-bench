# TensorFold (`tensorfold`)

A native engine: no container. spark-llm installs its release under the state folder and starts it with the reduced environment native engines get ([Security](../security.md#credentials-in-your-shell)), with the API key file passed as `--api-key-file`.

TensorFold's native release (CUDA kernels embedded in the binary) serves Qwen3.8-27B from an MLX affine 4-bit checkpoint, drafting with DFlash2. spark-llm installs release `TF_VERSION` (`1.4.7` by default; the results used `1.3.6`) only if the tarball matches the SHA-256 pinned in the engine's file (`TF_SHA256`; the release's own `.sha256` file is not trusted, since release assets can be replaced), and passes the API key through `--api-key-file`. The native release does not accept `--prefill-fp8` yet (only TensorFold's Python engine does), which is why its prefill trails vLLM on shorter prompts.

It also serves Qwen3.8-Flash-Next (`flashnext-abl --engine tensorfold`) from an MLX affine 4-bit checkpoint with the model's MTP head, which it drafts with. One stream at the full 262,144-token window, with the 8,192-row prompt passes `--parallel 1` gets on one GPU (`TF_FLASHNEXT_CHUNK_SOLO=8192`, set so the run does not depend on that default). On this path TensorFold keeps a conversation only in its prompt cache: its Flash-Next docs say the cache "keeps and resumes a stream's state", and after a reply a background pass reads the reply in as the next turn will send it, so the next turn reads only its new message. With `--prompt-cache-gib 0` an agent's every turn reads its whole conversation again. The cache has a cost on the Spark: TensorFold reads Flash-Next's n-gram tables (29.8 GiB) from the files through the page cache, and its known-issues page measured the first token of a new 65,000-token prompt 12-19% later once 16 GiB of kept states (the default budget) compete with them. So spark-llm gives Flash-Next an 8 GiB budget: room for the state of one full 262,144-token stream (7.99 GiB on the Spark), with less taken from the tables. `TF_PROMPT_CACHE_GIB` sets another budget for any TensorFold model (`0` turns the cache off); Qwen3.8-27B otherwise keeps TensorFold's default.

## Settings and logs

Settings: `TF_VERSION` and `TF_SHA256`, `TF_PROMPT_CACHE_GIB`, `TF_EXTRA`, and `DRAFTER_27B_REPO` for Qwen3.8-27B's drafter ([Settings](../../README.md#settings)).

The server's log is `~/spark-llm/logs/tensorfold-<model>.log`.
