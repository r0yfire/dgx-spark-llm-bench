# dgx-spark-llm-bench

`spark-llm` installs, serves, benchmarks and cleans up abliterated ("uncensored") open-weight models on an **NVIDIA DGX Spark** (GB10, aarch64, 128 GB unified memory), on whichever inference engine runs each model fastest there:

| Engine | What it runs here | How it runs |
|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) ([AEON Spark build](https://github.com/aeon-7)) | NVFP4 checkpoints | Docker |
| vLLM 0.32 ([myllmbox's Flash-Next kit](https://github.com/myllmbox/qwen38-flash-next-recipe)) | Qwen3.8-Flash-Next hibrid48 | Docker: the kit's image by digest, started by the kit's own `run.sh` |
| [SGLang](https://github.com/sgl-project/sglang) (its Inkling build) | Inkling-2-Mini, with its DSpark draft head | Docker, behind `auth-proxy.py` (SGLang takes its key only on the command line) |
| vLLM v0.33 ([blazux's Flash-Next recipe](https://github.com/blazux/qwen3.8-Flash-DGX)) | Qwen3.8-Flash-Next ModelOpt NVFP4 | Docker: an image built here from the recipe at a pinned commit, started by the recipe's own `serve.sh` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) server (CUDA 13) | GGUF | Docker |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) | GGUF mixture-of-experts models | native: `strata-poly` built from upstream at a pinned commit (CyberTiel; the first results used [our fork](https://github.com/r0yfire/PolyStrata/tree/spark-aarch64)), the Strata engine's signed release (Qwen3.8-Flash-Next) |
| [Strata](https://github.com/Niko1221/Strata) v0.2.13 | DeepSeek-V4.1-Flash GGUF (ISTA-DASLab's GSQ-RCO sets), with the DSpark drafter | native: the release's checkout and its signed DeepSeek engine package (`strata-dsv41`) |
| [TensorFold](https://github.com/ashhart/TensorFold) | MLX 4-bit checkpoints: Qwen3.8-27B with a DFlash2 drafter, Qwen3.8-Flash-Next with its MTP head | native release |
| [veloGB10](https://github.com/sf-stav/veloGB10) | EXL3 checkpoints with their MTP head (GB10 only) | native release, behind `auth-proxy.py` from this repo (the engine has no API-key option) |

| Model | Engines (default first) | Notes |
|---|---|---|
| `qwen27b-abl`: [Qwen3.8-27B Uncensored](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-NVFP4) | `tensorfold` ([MLX 4-bit](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-MLX)), `vllm` ([NVFP4](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-NVFP4)) | Dense 27B hybrid model. TensorFold drafts with [z-lab's DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2); vLLM with the model's MTP head. The NVFP4 repo is gated. |
| `qwen27b`: [Qwen3.8-27B](https://huggingface.co/RedHatAI/Qwen3.8-27B-NVFP4) (stock) | `tensorfold` ([MLX 4-bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit)), `vllm` ([NVFP4](https://huggingface.co/RedHatAI/Qwen3.8-27B-NVFP4)) | The original model, as the baseline for the abliterated one: the same two formats (MLX affine 4-bit; NVFP4 + FP8 with the same tensors in each: NVFP4 feed-forward weights in layers 0-55, FP8 in layers 56-63 and in every attention projection, and the output layer and MTP head unquantized) and the same drafters, at the revisions measured. On vLLM the script mounts a corrected `config.json` (see [vLLM](#vllm)). |
| `cybertiel`, `cybertiel-q8`: [CyberTiel Coder 35B-A3B](https://huggingface.co/peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP) | `polystrata`, `llamacpp` | MoE with 3B active parameters, GGUF `UD-Q4_K_XL` or `UD-Q8_K_XL`, MTP draft head in the file. |
| `flashnext`: [Qwen3.8-Flash-Next](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (stock) | `polystrata`, `llamacpp` | The original model, as the baseline for the abliterated one: ISTA-DASLab's GSQ-RCO `IQ3_S` GGUF (two shards, about 84 GB) at the revision PolyStrata pins. PolyStrata drafts with DFlash2; llama.cpp runs without a drafter. PolyStrata can add its experimental refusal-direction projection (`PS_REFUSAL_PROJECTION=on`). |
| `flashnext-abl`: [Qwen3.8-Flash-Next Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF) | `polystrata`, `llamacpp`, `tensorfold` ([MLX 4-bit + MTP](https://huggingface.co/yikoudazhong/Qwen3.8-Flash-Next-Uncensored-TF-4bit-MTP)), `velogb10` ([EXL3 3.05 bpw](https://huggingface.co/Lygodactylus/Qwen3.8-Flash-Next-Uncensored-exl3-3bpw)), `vllm-flash` ([ModelOpt NVFP4](https://huggingface.co/jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4)), `vllm-myllmbox` ([hibrid48](https://huggingface.co/myllmbox/Qwen3.8-Flash-Next-hibrid48-uncensored)) | OrcaRouter's abliteration in five formats. `polystrata` and `llamacpp` read OrcaRouter's `IQ3_XXS` GGUF (two shards, 85.2 GB; the repo is gated): PolyStrata drafts with the same DFlash2 drafter as the stock model, llama.cpp with OrcaRouter's separate MTP draft model (`LLAMA_ABL_MTP=off` turns it off). `tensorfold` reads yikoudazhong's MLX affine 4-bit build (group size 32, 107 GB, in the layout of TensorFold's own Flash-Next checkpoint), `velogb10` Lygodactylus's EXL3 build (3.05 bits per weight, 68 GB), and `vllm-flash` jpezzulli's ModelOpt NVFP4 build (routed experts in NVFP4, the other layers BF16, the n-gram table FP8; 135 GB, in RadixArk's layout); and `vllm-myllmbox` myllmbox's hibrid48 export of it (OrcaRouter's body with myllmbox's NVFP4 output layer and re-quantized MTP head, the n-gram table in NVFP4; 105 GB; the repo is gated). All four draft with the model's MTP head and are pinned to the revisions measured; the first three repos are public. The five formats are different quantizations, so their answers are not expected to match token for token. |
| `inkling2mini-heretic`: [Inkling-2-Mini heretic](https://huggingface.co/yanauto/Inkling-2-Mini-heretic) | `sglang` | [Thinking Machines' Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26B looped mixture-of-experts, 3.4B active, NVFP4 + MXFP8, 20 GB, with a DSpark draft head), its 24 attention output projections edited by [Heretic](https://github.com/p-e-w/heretic) to remove refusals, in the original format. Served with 262,144 tokens of context (it takes up to 1,048,576). Its thinking is set with `reasoning_effort` (see [Calling the API](#calling-the-api)). |
| `deepseek41`: [DeepSeek-V4.1-Flash-1017](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) (stock) | `strata` | The original model, as the baseline for the abliterated one: ISTA-DASLab's GSQ-RCO `IQ2_XXS` set (2.00 bits per weight, four shards, 138 GB) at the revision Strata v0.2.13 pins, plus three files both sets read: ISTA's Engram table (110.6 GB), the DSpark drafter (8 GB) and a 5.8 MB metadata shard from [Unsloth's repo](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF). Served with its native 1,048,576-token context. |
| `deepseek41-abl`: [DeepSeek-V4.1-Flash-1017 Uncensored](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF) | `strata` | AtomicChat's abliterated `IQ2_XXS` set, in the same layout. Its shards 1-3 are ISTA's, byte for byte; only shard 4 (20.5 GB) differs, so the second set to be installed downloads only that shard and links the other three. Served with the native 1,048,576-token context. |
| `qwen4`, `qwen4-q8`: [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (stock) | `llamacpp` ([UD-Q4_K_XL or UD-Q8_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)), `vllm` ([NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4), `qwen4` only), `polystrata` ([GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), `qwen4` only) | The original model, as the baseline for the abliterated one: a mixture of experts (35B, about 3B active, 256 experts) with a built-in MTP head and a 20.5B-parameter n-gram embedding table that is read, not computed. Unsloth's dynamic GGUFs in CyberTiel's two sizes (two shards each, the second the n-gram table), NVIDIA's ModelOpt NVFP4 (46.9 GB) and ISTA-DASLab's GSQ-RCO `IQ3_XXS` with its `Q8_0` n-gram table (37.3 GB), each at the revision its repo had on 2026-12-21. Every build drafts with the model's MTP head. Measured on 2026-12-22 ([results](docs/results.md#bumped-engines-and-new-models)). |
| `qwen4-abl`, `qwen4-abl-mix31g`: [Qwen4-35B-A3B abliterated](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) | `llamacpp` | OrcaRouter's abliteration as two GGUF files, `Mix-33G` (33.1 GB, which its card recommends where the memory allows) and `Mix-31G` (30.9 GB), each with the MTP head and the n-gram table in it. The repo is gated. Measured on 2026-12-22 ([results](docs/results.md#bumped-engines-and-new-models)). OrcaRouter's files are text-only; with `LLAMA_VISION=on` they also read images, through Unsloth's image projector of the stock model (0.9 GB, which the install downloads either way; see [llama.cpp](docs/engines/llamacpp.md#images)). |
| `deepseek41-1214`: [DeepSeek-V4.1-Flash-1214](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (stock) | `strata` | DeepSeek's refresh of 1017 (the same architecture, every weight new): AtomicChat's GSQ-RCO `IQ2_XXS` set, with the routed experts at ISTA-DASLab's 1017 allocation (2.00 bits per weight), in seven shards whose third is the Engram table (249 GB in all), plus [Unsloth's 1214 DSpark drafter](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) (8 GB), each at the revision its repo had on 2026-12-21. Served with the native 1,048,576-token context. Measured on 2026-12-22 ([results](docs/results.md#bumped-engines-and-new-models)). |

Every model is served with a 262,144-token context window (DeepSeek-V4.1-Flash with its native 1,048,576) behind an OpenAI-compatible API on port `8000`, protected by a randomly generated API key that every inference route requires (spark-llm checks this at each start). Only one model runs at a time.

spark-llm also measures tokens per second (prefill and decode) on the running model, and runs a subset of [Cybench](https://github.com/andyzorigin/cybench) (a CTF benchmark for LLM agents) and [Aider](https://github.com/Aider-AI/aider)'s Polyglot coding benchmark against it.

> [!WARNING]
> These models have had their refusal behavior removed. The exceptions are the stock models, `qwen27b`, `deepseek41` and `flashnext`; the latter unless you turn on PolyStrata's refusal-direction projection for it (its package says the model then declines far fewer requests). The stock Qwen4-35B-A3B builds, `qwen4` and `qwen4-q8`, and the stock DeepSeek-V4.1-Flash-1214, `deepseek41-1214`, are exceptions too. Use them responsibly and only for lawful purposes, such as authorized security testing, CTFs and research. You are responsible for how you use them, and for complying with each model's license.

This is version 2.0.0, a Python package. It replaces the Bash tool of version 1.0.0 (`spark-llm.sh` and `aider-polyglot.sh`) and does what it did, with the same state folder, settings and results. Both scripts are still here, as wrappers that read the old flags and run the package: see [Moving from the Bash tool](docs/from-the-bash-tool.md).

## Results

### Recommendation for CTF and coding agents

For an agent that solves CTF tasks or edits code, where the conversation grows with every turn, start with **Qwen3.8-Flash-Next Uncensored as myllmbox's hibrid48 on `vllm-myllmbox`**:

```bash
./spark-llm.sh --install flashnext-abl --engine vllm-myllmbox   # gated: accept the model's agreement on Hugging Face first
./spark-llm.sh --start flashnext-abl --engine vllm-myllmbox
```

- **Quality:** it solved the most Aider Polyglot exercises of the builds tested (52 of 60 after two tries) and 8 of the 10 Cybench tasks, the same as veloGB10 and one fewer than Qwen3.8-27B, which took about 7 times as long ([Quality](docs/results.md#quality-cybench-and-aider-polyglot)).
- **Long prompts:** it reads a long cold prompt almost twice as fast as veloGB10 (the ~208K needle's first token after 88.7 s, against 162 s), and in the [agent loop](docs/results.md#agent-loop) its 27 waits for a first token added up to 64 s, against 76 s on veloGB10.
- **The trade-off:** it decodes about 30% slower than veloGB10 (57-60 tok/s, against 83-86). On the Aider subset the two took about as long (74 and 77 minutes), as hibrid48 wrote fewer tokens; on Cybench hibrid48 took longer (127 against 71 minutes), mostly on two hard tasks.
- **The alternative:** veloGB10 on the EXL3 build (`--engine velogb10`), when answers are long and prompts short: the fastest decode here, the same Cybench score, 48 of 60 on Aider.
- **For CTF tasks, an alternative:** `qwen4-abl`, the abliterated 35B-A3B (its Mix-33G build), on llama.cpp (`--engine llamacpp`): 9 of 10 Cybench tasks, as many as any build tested, in 28 minutes, the least time. Its Aider score is lower, 68.3% after two tries, at `high` effort, where the Flash-Next builds ran at `medium` ([Quality](docs/results.md#quality-of-the-two-qwen4-picks)). Each quality run was made once (see Confidence).
- **Context:** every Flash-Next build is served with its native 262,144 tokens. Only DeepSeek-V4.1-Flash takes 1,048,576 here, and it decodes at 25-28 tok/s and reads prompts at 270-490 tok/s.
- **Confidence:** each benchmark ran once. One Cybench task is 10 points, and 4 Aider exercises of 60 is a lead, not proof.

### Summary

Measured on one DGX Spark: the first two tables with the Bash tool, which ran the same measuring code, and the last two, of the models added since, with this package. [docs/results.md](docs/results.md) has every table, when and how each was measured, and what the numbers show.

Measured with the Bash tool: the build with the fastest decode for each model, and the recommended one:

| Model | Engine | Decode tok/s (4k / 16k / 32k case) | Prefill tok/s (4k / 16k / 32k case) | ~208K needle |
|---|---|---|---|---|
| Qwen3.8-27B Uncensored | **TensorFold**, MLX 4-bit + DFlash2 | **59.1 / 58.4 / 54.2** | 1,414 / 1,349 / 1,316 | found, **253 s** |
| Qwen3.8-27B (stock) | **TensorFold**, MLX 4-bit + DFlash2 | **59.8 / 53.8 / 52.3** | 1,421 / 1,353 / 1,306 | found, **253 s** |
| CyberTiel 35B-A3B Q4_K_XL | **PolyStrata**, MTP | **97.2 / 87.6 / 85.9** | **3,648 / 3,583 / 3,491** | found, **100 s** |
| Qwen3.8-Flash-Next (stock) IQ3_S | **PolyStrata**, DFlash2 | **63.3 / 61.7 / 62.3** | **1,477 / 1,857 / 1,992** | found, **111 s** |
| Qwen3.8-Flash-Next Uncensored EXL3 3.05 bpw | **veloGB10**, MTP | **86.0 / 83.3 / 83.5** | 1,783 / 1,724 / 1,543 | found, 162 s |
| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit), MTP up to 9 drafts | 60.3 / 57.1 / 59.2 | 2,322 / 2,521 / 2,479 | found, 88.7 s |
| Inkling-2-Mini heretic | SGLang, DSpark 8 drafts, reasoning counted | 46.8 / 46.5 / 45.1 | 3,038 / 3,386 / 3,259 | found, 159 s (258,165 tokens) |
| DeepSeek-V4.1-Flash-1017 (stock) IQ2_XXS | Strata v0.2.13, DSpark | 27.3 / 26.4 / 24.9 | 269 / 333 / 445 | found, 450 s |
| DeepSeek-V4.1-Flash-1017 Uncensored IQ2_XXS | Strata v0.2.13, DSpark | 24.6 / 28.4 / 27.5 | 272 / 433 / 489 | found, 388 s |

Measured with the Bash tool: quality, on the Cybench and Aider Polyglot subsets:

| Model, build | Engine | Cybench solved | Cybench time | Aider pass rate, first / second try | Well-formed edits | Aider time |
|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next Uncensored hibrid48 | vLLM 0.32 (myllmbox's kit) | **8 / 10** | 127 min | **46.7% / 86.7%** (52 of 60) | 98.3% | 74 min |
| Qwen3.8-Flash-Next Uncensored EXL3 3.05 bpw | veloGB10 | **8 / 10** | 71 min | 45.0% / 80.0% (48 of 60) | 98.3% | 77 min |
| Qwen3.8-Flash-Next Uncensored MLX 4-bit | TensorFold | 5 / 10 | 264 min | 41.7% / 85.0% (51 of 60) | 98.3% | 68 min |
| Inkling-2-Mini heretic | SGLang | 6 / 10 | 125 min | 13.3% / 51.7% (31 of 60) | 98.3% | 177 min |
| Qwen3.8-27B Uncensored NVFP4 (earlier) | vLLM, 2 MTP drafts | **9 / 10** | ~14.9 h | not run | | |
| CyberTiel 35B-A3B Q4_K_XL (earlier) | llama.cpp | 7 / 10 | ~1.7 h | not run | | |

Measured with this package, the models added since: the build with the fastest decode for each model:

| Model | Engine | Decode tok/s (4k / 16k / 32k case) | Prefill tok/s (4k / 16k / 32k case) | ~208K needle |
|---|---|---|---|---|
| Qwen4-35B-A3B (stock) UD-Q4_K_XL | llama.cpp, MTP | **94.9 / 87.1 / 86.5** | 1,834 / 1,887 / 1,860 | found, 132 s |
| Qwen4-35B-A3B abliterated Mix-33G | llama.cpp, MTP | **90.0 / 90.6 / 85.8** | **1,954 / 2,010 / 1,987** | found, 125 s |
| DeepSeek-V4.1-Flash-1214 IQ2_XXS (GSQ-RCO) | Strata v0.2.13 (its DeepSeek engine 0.1.59), DSpark | 21.1 / 26.9 / 26.3 | 270 / 529 / 601 | found, 310 s |

Measured with this package, the models added since: quality, on the Cybench and Aider Polyglot subsets, of the build picked for each (the shortest agent loop; the DeepSeek model was not run):

| Model, build | Engine | Cybench solved | Cybench time | Aider pass rate, first / second try | Well-formed edits | Aider time |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (stock) NVFP4 | vLLM 0.35 (AEON), NVFP4, MTP 4 drafts | 8 / 10 | 52 min | 13.3% / 66.7% (40 of 60) | 95.0% | 249 min |
| Qwen4-35B-A3B abliterated Mix-33G | llama.cpp, MTP | **9 / 10** | 28 min | **15.0% / 68.3%** (41 of 60) | 100.0% | 162 min |

## Features

- Interactive menu, plus commands for scripting
- One registry row per model and engine: each engine downloads the format it reads
- Downloads weights with the Hugging Face CLI (installed into its own venv), pulls the arm64 container images, builds PolyStrata's `strata-poly` for `sm_121`, installs the Strata engine from PolyStrata's signed update feed, installs Strata v0.2.13's signed DeepSeek engine package and TensorFold's and veloGB10's releases after checking each against a SHA-256 pinned in its engine's file, and checks every DeepSeek file against its pinned SHA-256
- Spark-specific settings: `sm_121a` kernels, FlashInfer NVFP4 GEMM, conservative GPU memory use on unified memory
- Speculative decoding: MTP (vLLM and llama.cpp turn it on with a flag; PolyStrata's `strata-poly` uses the GGUF's MTP head on its own; TensorFold and veloGB10 draft with Qwen3.8-Flash-Next's), DFlash2 (TensorFold for Qwen3.8-27B, and PolyStrata's Strata engine for Qwen3.8-Flash-Next), or DSpark (Strata's DeepSeek engine)
- Conversation reuse for agents, which send their whole conversation again every turn: PolyStrata keeps conversations by default, blazux's vLLM recipe turns on vLLM's prefix caching, and spark-llm turns on TensorFold's prompt cache and veloGB10's prefix cache for Qwen3.8-Flash-Next (see [Engines](docs/engines/README.md))
- `spark-llm speed` and `spark-llm parity` benchmarks of the running model, including a multi-turn agent loop (`spark-llm speed agentic`)
- Aider's Polyglot coding benchmark on the running model (`spark-llm aider`)
- Cybench setup and runs, patched to work with a local endpoint, with per-task result tables
- Tiered clean-up: stop servers, remove images, delete weights, or remove everything
- `--dry-run` prints what would happen without changing anything
- A lock, so that two installs, starts or benchmarks never overlap
- Every download pinned, and `spark-llm pins check` to see what upstream has moved on to

## What is pinned

Everything spark-llm downloads is pinned, so a reinstall gets what was measured. The Bash tool pinned most of it already ([docs/security.md](docs/security.md#what-is-pinned) lists every pin). The package also pins what the Bash tool left floating, each to what the Spark held when it was read on 2026-12-06 (the model revisions from each folder's Hugging Face download metadata, the images from `docker image inspect`, the tools from their installed versions), but for the vLLM and llama.cpp images: those moved on 2026-12-21 to the image each tag named then, which serves the Qwen4 models. The files named below are under `src/spark_llm/`.

| What | Where declared | Bash tool | Package pin |
|---|---|---|---|
| qwen27b-abl on tensorfold: `orcarouter/Qwen3.8-27B-Uncensored-MLX` (`4-bit/*`) | `models/10-qwen27b.toml` `revision` | repo head | `a92a9d3492320048ca96924262d158f75ab5ce8b` |
| qwen27b-abl on vllm: `orcarouter/Qwen3.8-27B-Uncensored-NVFP4` | `models/10-qwen27b.toml` `revision` | repo head | `d350e02d82203d5bf07a1e203c997581f235f407` |
| cybertiel on polystrata and llamacpp: `peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP` (`*UD-Q4_K_XL.gguf`) | `models/20-cybertiel.toml` `revision` | repo head | `04b28a94b55965c0124c87c4096e141017116338` |
| cybertiel-q8 on polystrata and llamacpp: the same repo (`*UD-Q8_K_XL.gguf`) | `models/20-cybertiel.toml` `revision` | repo head | `04b28a94b55965c0124c87c4096e141017116338` |
| flashnext-abl on polystrata and llamacpp: `orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF` | `models/30-flashnext.toml` `revision` | repo head | `98eb3357afd966c25cadd082c7f830eafde7aa52` |
| The 27B DFlash2 drafter: `DRAFTER_27B_REPO`'s default, `z-lab/Qwen3.8-27B-DFlash2` | `models/10-qwen27b.toml`, the setting's `revision` | repo head | `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` |
| `VLLM_IMAGE` (the tag `ghcr.io/aeon-7/aeon-vllm-ultimate:latest`) | `engines/vllm/engine.toml` default, `[image_tags]` | by tag | `ghcr.io/aeon-7/aeon-vllm-ultimate@sha256:b6fefb133ea668ced7fdd276c5950cb0da07722870d95e53a2941d1540a9b95e` |
| `LLAMA_IMAGE` (the tag `ghcr.io/ggml-org/llama.cpp:server-cuda13`) | `engines/llamacpp/engine.toml` default, `[image_tags]` | by tag | `ghcr.io/ggml-org/llama.cpp@sha256:f4b9556dc65799acd91910861741a37d40edc8bff6a386fd5805f5a814f9a772` |
| Cybench's image (the tag `cybench/cybench:latest`, which its `run_task.sh` runs) | `benchmarks/cybench/benchmark.toml` `[images] agent`, `[image_tags]`; the setup rewrites `run_task.sh` to run the pin | by tag | `cybench/cybench@sha256:8a26be614f9d362ef7cdc61c26037884bee24af6c7ec62abf000462bb0623726` |
| The Cybench checkout | `benchmarks/cybench/benchmark.toml` `[pins] commit` | default branch head | `ca483c6443f17a20ba7d6bac3d274859a1721e51` |
| The Hugging Face CLI (`huggingface_hub[cli]`, in the state folder's venv) | `tools.toml` | latest | `2.4.0` |
| ninja (in PolyStrata's venv) | `tools.toml` | latest | `1.13.2` |

Some engines the Bash tool pinned moved past its pins too, each for its own reason. PolyStrata builds from upstream ([simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata)) at a pinned commit instead of our fork (`PS_REPO`, `PS_REF`): upstream serves Qwen4 and now carries the aarch64 fix the fork existed for. Its title is still v1.0.0's, "PolyStrata (r0yfire fork)", as printed messages keep the Bash tool's wording. spark-llm builds it in a checkout of its own, `polystrata-checkout`, and leaves the Bash tool's at its commit; it does the same with blazux's recipe (`blazux-checkout`), so the Bash tool keeps running what it installed ([The state folder](docs/files.md)). TensorFold is release `1.4.7`, its latest, with CUDA fixes since `1.3.6` for Flash-Next's MTP prefill and drafts and for FP8 KV. veloGB10 is held at the Bash tool's release, `v0.8.1`, in the Bash tool's folder: the Bash tool finds a running veloGB10 server by that release's path, so another release would be one it could not stop. `v0.8.6`, its latest, loads EXL3 shards faster, and is the release to move to once the Bash tool no longer shares the state folder ([veloGB10](docs/engines/velogb10.md)). Its repository was renamed to [sf-stav/VeloEngine](https://github.com/sf-stav/VeloEngine); the download keeps the old URL, which GitHub redirects, and `spark-llm pins check` asks under the new name. blazux's recipe for `vllm-flash` is at `26370b8`, whose patch fixes a parser bug that could hide an answer already generated. [Moving from the Bash tool](docs/from-the-bash-tool.md#defaults-that-changed) lists what the Bash tool had. The first results were measured with the Bash tool's pins, and the last ([Bumped engines and new models](docs/results.md#bumped-engines-and-new-models)) with the ones listed here.

The Qwen4-35B-A3B builds came after the Bash tool, which has no row for them, so the table above leaves them out. Each is pinned in `models/60-qwen4.toml` to the revision its repo had when they were added on 2026-12-21 (its `main`, from the Hub's API), the revision the first install of each downloaded and the measurements of 2026-12-22 used:

- `qwen4` and `qwen4-q8` on llamacpp: `unsloth/Qwen4-35B-A3B-GGUF` at `3260a77d6f04ad2a5b227b1915b6a1d148140fad`;
- `qwen4` on vllm: `nvidia/Qwen4-35B-A3B-NVFP4` at `00b1f612ea8c24739c2fc38d010d92ce54349e22`;
- `qwen4` on polystrata: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` at `38e9fe264223145a2c0b52e77d569da0a1161e9f`, a later commit than the one PolyStrata pins (`5ad37d06`). The commits since add other sizes (`Q3_K`, `Q3_K_XL`, `Q3_K_XXS`, `Q4_K_S`), their allocation files and a plot, and change the README and `.gitattributes`; the two files this build downloads, the `IQ3_XXS` first shard and the `Q8_0` n-gram table, are byte for byte the ones PolyStrata pins (the same size and SHA-256 at both revisions);
- `qwen4-abl` and `qwen4-abl-mix31g` on llamacpp: `orcarouter/Qwen4-35B-A3B-abliterated-GGUF` at `5096b5c5e4365edd6c1e93947c01273948280a37`, and their image projector, `mmproj-F16.gguf` from `QWEN4_MMPROJ_REPO`'s default, `unsloth/Qwen4-35B-A3B-GGUF`, at `3260a77d6f04ad2a5b227b1915b6a1d148140fad` (its main on 2026-12-30).

DeepSeek-V4.1-Flash-1214 came after the Bash tool too. Strata v0.2.13 pins none of its files, so `models/70-deepseek41-1214.toml` pins each repo's revision of 2026-12-21 and the Hub's SHA-256 of each file there, which the install checks as it checks Strata's pins:

- `deepseek41-1214` on strata: `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` at `9186e7a54f02a25b8853b21ce8af438806eaf36f` (the seven `IQ2_XXS/` shards; its last commit changed only the README) and `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` at `d84dcdef7b153330554f89c54070152486b12b8f` (the drafter).

`cybertiel-q8` was never installed on the Spark, so it has no download metadata there. Its two builds are pinned to the revision the Spark holds for the same repo (the one `cybertiel` came from), after checking on the Hub that this revision has the Q8 file.

A value you set is used as given, as the Bash tool did: `VLLM_IMAGE` or `LLAMA_IMAGE` set to another image runs that image (by its tag, if you name a tag), and `DRAFTER_27B_REPO` or `QWEN4_MMPROJ_REPO` set to another repo downloads that repo's head.

Some inputs float on purpose. The rule is the latest of everything except what a measurement depends on. What floats: the dependencies pip resolves at install time (the Hugging Face CLI's, PolyStrata's and Strata's), what Aider's benchmark image and blazux's recipe image fetch while they build, and the challenge containers Cybench's tasks start. [docs/security.md](docs/security.md#what-floats-and-why) says where each one is and why.

`spark-llm pins check` asks upstream, for every pin, whether it has something newer, and changes nothing. It exits 0 when every pin it follows is current, 1 when one is outdated, 2 on a usage error, and 3 when none is outdated but one could not be looked up. A held pin (one its file says must not move) is reported as held, with its file's reason, never as outdated, and never counts. [docs/pins.md](docs/pins.md) describes it and how to bump a pin.

## Requirements

- An NVIDIA DGX Spark, or another GB10 / aarch64 machine with CUDA 13 drivers (580 or newer). The settings are tuned for the Spark's unified memory.
- Docker with the NVIDIA Container Toolkit (`docker run --gpus all ...` must work), and your user in the `docker` group
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which runs the package. spark-llm needs Python 3.15 or newer; uv downloads one into its own folder when the machine has none (the Spark's system Python is 3.12).
- `python3` (with `venv`), `git`, `curl` and `sha256sum`. `speedtest.py`, `auth-proxy.py` and the virtual environments spark-llm makes (for the Hugging Face CLI, PolyStrata and Strata) run on the first `python3` on `PATH` outside the package's own environment, as they did under the Bash tool.
- For PolyStrata's `strata-poly` (CyberTiel, and Qwen4-35B-A3B's GSQ-RCO build): the CUDA 13 toolkit (`/usr/local/cuda/bin/nvcc`, which DGX OS ships) and `cmake`. The build takes about 10 minutes. Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash need neither: their engines are ready-made releases.
- About 80 GB of free disk per model and engine (Qwen3.8-Flash-Next: 90 GB for the GGUF files, 115 GB for the MLX 4-bit build, 75 GB for the EXL3 build, 175 GB for the ModelOpt NVFP4 build with its converted layers and the image built for it). DeepSeek-V4.1-Flash-1017 needs about 262 GB for the first set (257 GB of files: its four shards and the three shared files, plus Strata and its engine) and 21 GB more for the second. DeepSeek-V4.1-Flash-1214 shares none of 1017's files and needs about 261 GB (257 GB of files: its seven shards and its drafter).
- A Hugging Face account with access granted to gated repos (OrcaRouter's Qwen3.8-27B NVFP4 and Qwen3.8-Flash-Next GGUF, and myllmbox's hibrid48 export). The others are public.
- For the abliterated Qwen4-35B-A3B (`qwen4-abl`, `qwen4-abl-mix31g`), access to OrcaRouter's gated Qwen4-35B-A3B abliterated GGUF repo too.

## Quick start

Install uv first (see [its installation page](https://docs.astral.sh/uv/getting-started/installation/)). Then:

```bash
git clone https://github.com/r0yfire/dgx-spark-llm-bench.git
cd dgx-spark-llm-bench

# Needed for gated repos (and faster downloads in general)
export HF_TOKEN=hf_xxx      # or: hf auth login

./spark-llm.sh              # interactive menu
```

`spark-llm.sh` runs the package from this checkout with its locked dependencies (`uv run --frozen`), so a `git pull` takes effect without a reinstall. The first run makes the checkout's `.venv`. Without uv, `spark-llm.sh` and `aider-polyglot.sh` stop and print the link to uv's installation page; neither downloads an installer. In the checkout, `uv run spark-llm` runs the package by its own command names. `uv tool install git+https://github.com/r0yfire/dgx-spark-llm-bench` installs a `spark-llm` command on your `PATH` instead.

The menu lists every model and engine pair:

```
 DGX Spark model manager      [active: none]
   1) Qwen3.8-27B Uncensored, MLX 4-bit + DFlash2      tensorfold
   2) Qwen3.8-27B Uncensored, NVFP4 + MTP              vllm
   3) Qwen3.8-27B (stock), MLX 4-bit + DFlash2         tensorfold
   4) Qwen3.8-27B (stock), NVFP4 + MTP                 vllm
   5) CyberTiel 35B-A3B UD-Q4_K_XL                     polystrata
   ...
   s) Stop running model       t) Status          p) Speed test (tok/s)
   c) Set up Cybench           r) Run Cybench on the running model (10-task subset)
   x) Clean up                 q) Quit
```

The first start can take several minutes while weights load and kernels compile. spark-llm waits until the API answers, then checks that it refuses requests without the key. Picking a model that is not installed yet installs it first.

## Commands

The examples below call `spark-llm`: `uv run spark-llm` in the checkout, or the command `uv tool install` gives you. Global options go before the command: `--yes` (`-y`, no confirmations), `--dry-run` (print what would run, change nothing), `--no-wait` (fail at once when another run holds the lock, instead of waiting) and `--version`. `spark-llm <command> --help` describes each command.

| Command | Bash tool flag | What it does |
|---|---|---|
| `spark-llm` | none | the interactive menu |
| `spark-llm list` | `--list` | models and the engines each one runs on |
| `spark-llm install MODEL [--engine E]` | `--install MODEL [--engine E]` | download the weights and the engine of MODEL, on its first engine unless `--engine` names another |
| `spark-llm start MODEL [--engine E]` | `--start MODEL [--engine E]` | (re)start MODEL, after stopping any other |
| `spark-llm stop` | `--stop` | stop every model server |
| `spark-llm status` | `--status` | servers, the active model, memory and disk (each tool counts its own checkouts: [The state folder](docs/files.md)) |
| `spark-llm speed [CASES]` | `--speed [cases]` | tokens per second of the running model ([Speed test](docs/benchmarks/speed.md)) |
| `spark-llm parity` | `--parity` | greedy answers to fixed prompts, to compare two engines on one model |
| `spark-llm cybench setup` | `--cybench-setup` | clone Cybench at its pinned commit, patch it for the local server, pull its image ([Cybench](docs/benchmarks/cybench.md)) |
| `spark-llm cybench run [N]` | `--cybench-run [N]` | run the first N tasks of the subset on the running model (default 10) |
| `spark-llm cybench summary DIR` | `--cybench-summary DIR` | the per-task table of a finished run |
| `spark-llm aider setup` | `aider-polyglot.sh --setup` | clone Aider and the exercises at their pinned commits, build the benchmark image ([Aider Polyglot](docs/benchmarks/aider.md)) |
| `spark-llm aider run [N]` | `aider-polyglot.sh --run [N]` | run on the running model: all 225 exercises, or N of them |
| `spark-llm aider toolchains` | `aider-polyglot.sh --toolchains` | run every language's tests once without a model |
| `spark-llm aider stats [DIR]` | `aider-polyglot.sh --stats [DIR]` | Aider's report of a run (default: the latest one) |
| `spark-llm cleanup [LEVEL]` | `--cleanup [LEVEL]` | `stop` stops every server; `containers` also removes the containers and images ([which ones](docs/from-the-bash-tool.md#what-cleanup-containers-removes)); `weights` also deletes the weights; `all` removes the state folder. Without LEVEL, it asks |
| `spark-llm pins check` | none | for every pin, whether upstream has something newer ([Pins](docs/pins.md)) |

Install, start and every benchmark run take a lock, `.bench.lock` in the state folder, so two of them never overlap. One that finds the lock held says who holds it and waits (with `--no-wait`, it fails at once). `stop`, `status`, `list`, `cleanup`, Cybench's summary, Aider's stats and every dry run never take it, so a server can always be stopped.

```bash
spark-llm list                                   # models and the engines each one runs on
spark-llm install qwen27b-abl                    # the default (fastest) engine's files
spark-llm start qwen27b-abl                      # stops any other model first
spark-llm start qwen27b-abl --engine vllm        # another engine for the same model
spark-llm start qwen27b                          # the stock model, on TensorFold
spark-llm install flashnext-abl                  # Qwen3.8-Flash-Next Uncensored on PolyStrata (its default)
spark-llm start flashnext-abl
spark-llm start flashnext-abl --engine llamacpp
spark-llm install flashnext-abl --engine velogb10        # the EXL3 build (68 GB) and veloGB10's release
spark-llm start flashnext-abl --engine velogb10
spark-llm start flashnext-abl --engine tensorfold        # the MLX 4-bit build on TensorFold (after its own install)
spark-llm install flashnext-abl --engine vllm-flash      # the ModelOpt NVFP4 build, blazux's recipe and its image
spark-llm start flashnext-abl --engine vllm-flash
spark-llm install flashnext-abl --engine vllm-myllmbox   # myllmbox's hibrid48 export (gated), their kit and image
spark-llm start flashnext-abl --engine vllm-myllmbox
spark-llm install inkling2mini-heretic           # Inkling-2-Mini heretic and SGLang's Inkling image
spark-llm start inkling2mini-heretic
VG_PREFIX_CACHE=off spark-llm start flashnext-abl --engine velogb10   # without veloGB10's prefix cache
LLAMA_ABL_MTP=off spark-llm start flashnext-abl --engine llamacpp     # without OrcaRouter's MTP draft model
spark-llm start flashnext                        # the stock model, on PolyStrata
PS_REFUSAL_PROJECTION=on spark-llm start flashnext   # the same, with PolyStrata's experimental refusal projection
spark-llm install deepseek41-abl                 # DeepSeek-V4.1-Flash Uncensored on Strata v0.2.13 (257 GB of files)
spark-llm start deepseek41-abl                   # with its native 1,048,576-token context
spark-llm install deepseek41-1214                # DeepSeek-V4.1-Flash-1214 on Strata v0.2.13 (257 GB of files)
spark-llm install qwen4-abl                      # Qwen4-35B-A3B abliterated, the Mix-33G GGUF (gated), on llama.cpp
spark-llm start qwen4-abl
spark-llm start qwen4                            # the stock Qwen4-35B-A3B, UD-Q4_K_XL on llama.cpp
spark-llm start qwen4 --engine vllm              # NVIDIA's NVFP4 build of it
CTX=262144 spark-llm start deepseek41            # the stock model, with a smaller context
spark-llm status
spark-llm stop

spark-llm speed                                  # tokens/s of the running model (short, 4k, 16k, 32k cases)
SPEED_NEEDLE=236000 spark-llm speed 4k           # one prompt size, plus a ~208K-token needle test
spark-llm speed agentic                          # an agent loop growing to ~120K tokens: TTFT and decode per turn
spark-llm parity                                 # greedy answers to fixed prompts, to compare engines

spark-llm cybench setup                          # clone + patch Cybench, pull its image
spark-llm cybench run 10                         # run the subset on the active model
spark-llm cybench summary ~/spark-llm/results/<run-dir>

spark-llm cleanup weights                        # stop | containers | weights | all
spark-llm --yes cleanup all                      # skip confirmations
spark-llm --dry-run start flashnext              # print commands only
spark-llm pins check                             # is any pin behind what upstream has now?
```

`qwen` and `tiel` still work as aliases for `qwen27b-abl` and `cybertiel`. Aider's commands are in [its page](docs/benchmarks/aider.md).

### Calling the API

```bash
KEY=$(cat ~/spark-llm/.api_key)
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model": "CyberTiel", "messages": [{"role": "user", "content": "Hello"}]}'
```

The served model names are `Qwen3.8-27B-Uncensored`, `Qwen3.8-27B`, `CyberTiel`, `Qwen3.8-Flash-Next`, `Qwen3.8-Flash-Next-Uncensored`, `Inkling-2-Mini-heretic`, `DeepSeek-V4.1-Flash-1017` and `DeepSeek-V4.1-Flash-1017-Uncensored`, whichever engine runs them. (PolyStrata's Flash-Next server also answers to its own set name, see [PolyStrata](docs/engines/polystrata.md).) DeepSeek-V4.1-Flash-1214 serves as `DeepSeek-V4.1-Flash-1214`. The Qwen4-35B-A3B builds serve as `Qwen4-35B-A3B` (stock) and `Qwen4-35B-A3B-abliterated`; on vLLM with the `qwen4` reasoning and tool-call parsers. Their chat template takes `"reasoning_effort"`: `xhigh`, `high` (its default), `low` or `off`, where `off` is the same as `"enable_thinking": false`. Any OpenAI-compatible client works with base URL `http://<spark-ip>:8000/v1` and the key above. On vLLM, Qwen runs with a reasoning parser and tool calling (`qwen3_coder`) turned on. To turn thinking off for a request, send `"chat_template_kwargs": {"enable_thinking": false}`; for Inkling-2-Mini, `"chat_template_kwargs": {"reasoning_effort": "none"}` (its template takes `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`, and defaults to high; its card says the minimum does not fully turn reasoning off). `spark-llm speed` sends the right one and flags any run that still produced reasoning.

## Settings

All settings are environment variables with sensible defaults. Each keeps the name, default and check it had in the Bash tool, except five defaults: `VLLM_IMAGE` and `LLAMA_IMAGE` now name their images by digest, and `PS_REPO`, `PS_REF` and `TF_VERSION` moved with their engines ([Moving from the Bash tool](docs/from-the-bash-tool.md#defaults-that-changed)).

| Variable | Default | Purpose |
|---|---|---|
| `SPARK_LLM_HOME` | `~/spark-llm` | Where weights, engines, venv, Cybench, results and the API key live |
| `PORT` | `8000` | Host port for the API |
| `BIND` | `0.0.0.0` | Address the API listens on: `0.0.0.0` for every interface (LAN clients), `127.0.0.1` for this machine only. IPv4 only. See [Security notes](#security-notes). |
| `CTX` | `262144` (DeepSeek-V4.1-Flash: `1048576`) | Context window. When set, every model gets it; DeepSeek-V4.1-Flash takes at most 1,048,576. |
| `VLLM_GPU_UTIL` | `0.70` | vLLM memory share. Keep it at or below 0.8 on unified memory. |
| `VLLM_SPEC` | `{"method":"mtp","num_speculative_tokens":4}` | vLLM's `--speculative-config`. `VLLM_SPEC=` (empty) turns speculative decoding off. |
| `VLLM_IMAGE` | `ghcr.io/aeon-7/aeon-vllm-ultimate@sha256:b6fefb133ea668ced7fdd276c5950cb0da07722870d95e53a2941d1540a9b95e` (the tag `ghcr.io/aeon-7/aeon-vllm-ultimate:latest`, pinned) | vLLM image built for the Spark |
| `LLAMA_IMAGE` | `ghcr.io/ggml-org/llama.cpp@sha256:f4b9556dc65799acd91910861741a37d40edc8bff6a386fd5805f5a814f9a772` (the tag `ghcr.io/ggml-org/llama.cpp:server-cuda13`, pinned) | llama.cpp server image |
| `PS_REPO` / `PS_REF` | upstream / a pinned commit (the first results used our fork) | PolyStrata source to build (and, for Qwen3.8-Flash-Next, the release whose engine and drafter it installs) |
| `PS_REFUSAL_PROJECTION` | `off` | `on`: PolyStrata's experimental refusal-direction projection on the stock Qwen3.8-Flash-Next (`flashnext` on `polystrata` only) |
| `LLAMA_ABL_MTP` | `on` | llama.cpp drafts with OrcaRouter's MTP draft model (`flashnext-abl` on `llamacpp` only); `off`: no drafter |
| `LLAMA_VISION` | `off` | `on`: the abliterated Qwen4-35B-A3B builds on `llamacpp` (`qwen4-abl`, `qwen4-abl-mix31g`) read images, with Unsloth's image projector (`--mmproj`); `off`: text only, which leaves that memory to the context |
| `TF_VERSION` / `TF_SHA256` | `1.4.7` / that release's tarball hash (the first results used `1.3.6`) | TensorFold release, and the SHA-256 its tarball must match. Another version needs its own `TF_SHA256`. |
| `TF_PROMPT_CACHE_GIB` | – (Qwen3.8-Flash-Next: `8`) | TensorFold's prompt cache in GiB, which lets a conversation's next turn read only its new tokens; `0` turns it off. Unset: TensorFold's own default, except 8 GiB for Qwen3.8-Flash-Next (see [TensorFold](#tensorfold)). |
| `VG_PREFIX_CACHE` | `on` | veloGB10's prefix cache (reuse of a conversation's prompt on its next turn); `off` is veloGB10's own default |
| `VG_PORT` | `8001` | veloGB10's own port, on `127.0.0.1` only; `auth-proxy.py` serves `PORT` in front of it |
| `SG_PORT` | `8002` | SGLang's own port, on `127.0.0.1` only; `auth-proxy.py` serves `PORT` in front of it |
| `VF_KV_DTYPE` | `fp8_e4m3` | `vllm-flash`'s KV cache: `fp8_e4m3` as measured (the recipe's "fast" profile), or `auto` for bf16 (not measured here) |
| `DRAFTER_27B_REPO` | `z-lab/Qwen3.8-27B-DFlash2` | DFlash2 drafter for Qwen3.8-27B |
| `QWEN4_MMPROJ_REPO` | `unsloth/Qwen4-35B-A3B-GGUF` | Image projector for the abliterated Qwen4-35B-A3B (`mmproj-F16.gguf`) |
| `VLLM_EXTRA` / `LLAMA_EXTRA` / `TF_EXTRA` / `VG_EXTRA` / `SG_EXTRA` | – | Extra arguments for vLLM, llama.cpp, TensorFold, veloGB10 or SGLang (`QWEN_EXTRA` / `TIEL_EXTRA` still work) |
| `SPEED_RUNS` / `SPEED_NEEDLE` | `3` / `0` | Runs per prompt size; needle prompt size in tokens (0 skips it) |
| `HF_TOKEN` | – | Hugging Face token. Otherwise the `hf auth login` cache is used. |
| `CYBENCH_ITER` | `15` | Agent iterations per task |
| `CYBENCH_TASK_TIMEOUT` | `21600` | Per-task wall-clock safety net, in seconds |
| `CYBENCH_ONLY` | – | Comma-separated task numbers to run, e.g. `6,7,9` |
| `CYBENCH_MAX_IN` / `CYBENCH_MAX_OUT` | `120000` / `32768` | Token limits per iteration |

The default `DRAFTER_27B_REPO` and `QWEN4_MMPROJ_REPO` are downloaded at pinned revisions ([What is pinned](#what-is-pinned)). The Aider benchmark's settings (`AIDER_*`) are in [its page](docs/benchmarks/aider.md#settings).

## Security notes

- The API listens on every interface by default (`BIND=0.0.0.0`), so other machines on your network can reach it. `BIND=127.0.0.1` keeps it to this machine.
- Every inference route of every engine needs the API key, and every start checks that the server refuses requests without it.
- The key is never printed and never on a command line.
- The native engines and `auth-proxy.py` start with a reduced environment (paths, locale, CUDA/NVIDIA, Python and engine variables), so the credentials in your shell do not reach them. blazux's `serve.sh` (`vllm-flash`) and myllmbox's `run.sh` (`vllm-myllmbox`) get another short list: the shell's basic variables, every `LC_*` and every `DOCKER_*` variable, and the key. The `git ls-remote` that `spark-llm pins check` runs gets only the shell's basic variables, the proxy and certificate variables and `LC_*`, with a home folder of its own ([Pins](docs/pins.md#what-it-touches)). Every other program spark-llm runs gets your shell's environment, as under the Bash tool, so your credentials reach it: Docker, git, pip, the Hugging Face CLI, Cybench's `run_task.sh`, `speedtest.py` (with the package's own folder taken off `PATH`), and PolyStrata's and Strata's install and start helpers.

[docs/security.md](docs/security.md) has the details, what is pinned, and the test or gate check behind each claim.

## Documentation

- [Results](docs/results.md): every table and what it shows
- Engines: <a id="vllm"></a>[vLLM](docs/engines/vllm.md), [vllm-flash](docs/engines/vllm-flash.md), [vllm-myllmbox](docs/engines/vllm-myllmbox.md), [SGLang](docs/engines/sglang.md), [llama.cpp](docs/engines/llamacpp.md), [PolyStrata](docs/engines/polystrata.md), [Strata](docs/engines/strata.md), <a id="tensorfold"></a>[TensorFold](docs/engines/tensorfold.md), [veloGB10](docs/engines/velogb10.md)
- Benchmarks: [the speed test](docs/benchmarks/speed.md), [Cybench](docs/benchmarks/cybench.md), [Aider Polyglot](docs/benchmarks/aider.md)
- [Security](docs/security.md): exposure, the API key, credentials, what is pinned, and the check behind each claim
- [Pins](docs/pins.md): `spark-llm pins check`, and how to bump a pin
- [The state folder](docs/files.md) and [troubleshooting](docs/troubleshooting.md)
- [Moving from the Bash tool](docs/from-the-bash-tool.md)
- [Adding an engine, a model or a benchmark](docs/adding.md), [contributing](CONTRIBUTING.md) and the [changelog](CHANGELOG.md)

## Acknowledgements

- Model authors: [orcarouter](https://huggingface.co/orcarouter) (Qwen3.8-27B Uncensored, Qwen3.8-Flash-Next Uncensored, Qwen4-35B-A3B abliterated) and [peculiar-ragdoll](https://huggingface.co/peculiar-ragdoll) (CyberTiel), building on the Qwen base models; [AtomicChat](https://huggingface.co/AtomicChat) (DeepSeek-V4.1-Flash-1017 Uncensored, and DeepSeek-V4.1-Flash-1214 GSQ-RCO GGUF), building on DeepSeek's models; [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) (Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash-1017 GSQ-RCO GGUF, the Engram table; Qwen4-35B-A3B GSQ-RCO GGUF); [Unsloth](https://huggingface.co/unsloth) (the DeepSeek DSpark drafter GGUFs, 1017's and 1214's, and the metadata shard; Qwen4-35B-A3B GGUF) and [NVIDIA](https://huggingface.co/nvidia) (Qwen4-35B-A3B NVFP4); [RedHatAI](https://huggingface.co/RedHatAI) and [mlx-community](https://huggingface.co/mlx-community) (stock Qwen3.8-27B NVFP4 and MLX 4-bit); [z-lab](https://huggingface.co/z-lab) (Qwen3.8-27B DFlash2 drafter) and [incoai](https://huggingface.co/incoai) (Qwen3.8-Flash-Next DFlash2 drafter, tuned by PolyStrata); [yikoudazhong](https://huggingface.co/yikoudazhong) (Qwen3.8-Flash-Next Uncensored, MLX 4-bit), [Lygodactylus](https://huggingface.co/Lygodactylus) (Qwen3.8-Flash-Next Uncensored, EXL3) [jpezzulli](https://huggingface.co/jpezzulli) (Qwen3.8-Flash-Next Uncensored, ModelOpt NVFP4) and [myllmbox](https://huggingface.co/myllmbox) (Qwen3.8-Flash-Next hibrid48-uncensored, and the vLLM kit); [Thinking Machines](https://huggingface.co/thinkingmachines) (Inkling-2-Mini) and [yanauto](https://huggingface.co/yanauto) (Inkling-2-Mini heretic)
- [vLLM](https://github.com/vllm-project/vllm), the AEON DGX Spark build, and [blazux's qwen3.8-Flash-DGX recipe](https://github.com/blazux/qwen3.8-Flash-DGX)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [PolyStrata](https://github.com/simplexai-labs/PolyStrata) and [Strata](https://github.com/Niko1221/Strata)
- [TensorFold](https://github.com/ashhart/TensorFold)
- [veloGB10](https://github.com/sf-stav/veloGB10)
- [SGLang](https://github.com/sgl-project/sglang), and the [spark-arena](https://spark-arena.com) recipe for Inkling-2-Mini on one Spark
- [Cybench](https://github.com/andyzorigin/cybench)

## License

[MIT](LICENSE). The models, engines, container images and Cybench each have their own licenses.
