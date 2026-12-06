# PolyStrata, from a fork (`polystrata`)

A native engine: no container. spark-llm builds or installs it under the state folder and starts its server with the reduced environment native engines get ([Security](../security.md#credentials-in-your-shell)), with the API key in `STRATA_API_KEY`.

PolyStrata runs mixture-of-experts GGUF models on two engine programs behind one server (`serve/server.py`): `strata-poly` (CyberTiel) and the Strata project's own engine, `strata` (Qwen3.8-Flash-Next). Both are the `polystrata` engine to spark-llm: the same server, API key, PID file, `spark-llm stop` and auth check. The model picks the program.

## CyberTiel on `strata-poly`

PolyStrata runs CyberTiel with its own CUDA engine, `strata-poly`. Upstream ships no aarch64 build of it, and it did not compile on aarch64: two files included the x86-only `<immintrin.h>` for a spin-wait hint. The [`spark-aarch64` branch of our fork](https://github.com/r0yfire/PolyStrata/tree/spark-aarch64) uses PolyStrata's own portable `cpu_relax.hpp` there instead (the same instruction on x86, `yield` on Arm). spark-llm clones that branch at a pinned commit (`PS_REPO`, `PS_REF`), builds `strata-poly` for `sm_121`, exports the model's tokenizer and serves it with PolyStrata's server. `strata-poly` drafts with the GGUF's own MTP head without being asked (its log reports how many drafts were accepted), so spark-llm passes it no speculative-decoding flag, while llama.cpp gets `--spec-type draft-mtp`. With all experts resident on the Spark, PolyStrata's advantage over llama.cpp comes from its kernels, not from expert offloading.

## Qwen3.8-Flash-Next on the Strata engine

PolyStrata's own `setup.sh` installs Qwen3.8-Flash-Next together with the stock model's 84 GB download, and has no option to install only the engine and the drafter. So spark-llm runs the same steps itself, with PolyStrata's own tools, for both models:

- **The engine:** `strata update --no-control` from the checkout, into `polystrata/terminal/engine-feed` (the step `setup.sh` runs on a Spark). It installs the signed `linux-aarch64` CUDA package from the update feed of the pinned checkout's release; nothing is compiled. spark-llm also installs the cuBLAS and CUDA runtime wheels `setup.sh` installs for this engine, at its pinned versions.
- **The drafter:** `strata drafting fetch`, PolyStrata's tuned DFlash2 drafter for Qwen3.8-Flash-Next (about 0.34 GB, its size and SHA-256 pinned by PolyStrata).
- **The pack:** `tools/iq_pack.py` turns the GGUF's first shard into the pack the engine reads, in `polystrata-data/packs/<model>`. OrcaRouter's file is packed with `--compat-bf16`, as PolyStrata's `docs/ORCA.md` describes: its quantized hyper-connection, attention and PLE projections become the BF16 that PolyStrata's kernels read.
- **The run config** (`polystrata-data/strata-<model>.json`) is written at each start from one template for both models, so they differ only in their files and one engine setting: the engine arguments `setup.sh` writes on a Spark, without the MTP layer's options. OrcaRouter's PLE table is in its first shard, so that shard is both `--native` and `--ple-gguf`; for the stock files it is the second shard. Two settings make PolyStrata's server start DFlash2 with the installed drafter for either model, with its own window and confidence:
  - `model_name` is PolyStrata's name for the set (`qwen3.8-flash-next-iq3_s`, `qwen3.8-flash-next-iq3_xxs`), and the served name is an alias of it, so clients use the served name as with every engine (`/v1/models` lists both). PolyStrata decides which drafter a model gets from that name; for a name it does not know it reads the GGUF header, and its header reader stops at the list of tags at the top of OrcaRouter's file, so it would start that file with no drafter.
  - `user_args` names the drafter (`--draft-model`). Without it, a set with no drafter of its own in PolyStrata's table (`IQ3_XXS` on CUDA) would look for the stock (untuned) DFlash2 pack, which is not downloaded, and start with no drafter.
  - `env` (OrcaRouter's file only) sets `STRATA_HC_Q8=0`. That file stores its hyper-connection projections as Q8_0, so the engine switches on its Q8_0 read of them by itself. On the GB10 that read fails in the engine's first verify window (`operation not supported on global/shared address space`), and the engine exits on the first request. With the setting, the engine reads the pack's BF16 copies instead, as it does for the stock file.

`spark-llm --dry-run start flashnext` (or `flashnext-abl`) prints the run config a start would write, once the engine is installed. `PS_REFUSAL_PROJECTION=on` adds PolyStrata's experimental refusal-direction projection to the stock model (`flashnext`): a control vector shipped in the checkout, projected out of layers 4-44 (the flags `setup.sh --experimental-speed-projection on` writes). A request can switch it off with `"experimental_speed_projection": false`. Read `polystrata/terminal/data/experimental-speed-projection/README.md` before using it.

## Settings and logs

Settings: `PS_REPO` and `PS_REF` (the source, a commit of our fork), `PS_REFUSAL_PROJECTION` ([Settings](../../README.md#settings)).

The server's log is `~/spark-llm/logs/polystrata-server.log`, the engine's own `~/spark-llm/logs/polystrata-<model>.log`, and a failed `strata-poly` build's `~/spark-llm/logs/polystrata-build.log`. For Qwen3.8-Flash-Next, the server log's `[strata] drafting:` line says which drafter the engine started with.
