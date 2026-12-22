# The state folder

Everything spark-llm downloads, writes and runs from lives in one folder, `SPARK_LLM_HOME` (default `~/spark-llm`). It is the folder the Bash tool used, with the same names and formats, so the weights are not downloaded again, results written by either tool read the same, and a server either tool started can be reported and stopped by the other. Two checkouts spark-llm keeps in places of its own, because it pins them at newer commits than the Bash tool and building over the Bash tool's would change what the Bash tool runs: PolyStrata's (`polystrata-checkout/`) and blazux's recipe (`blazux-checkout/`). It never writes the Bash tool's (`polystrata/`, `blazux/`). veloGB10 stays at the Bash tool's release, in its folder ([veloGB10](engines/velogb10.md)).

Each tool's `status` measures its own checkouts only: spark-llm's lists `polystrata-checkout/` and `blazux-checkout/` and leaves out the Bash tool's `polystrata/` (2.7 GB on the Spark) and `blazux/`, and the Bash tool's `--status` does the reverse. Before it asks, `cleanup` lists the state folder's size and the size of everything in it, whichever tool wrote it.

```
~/spark-llm/
├── .api_key            # random bearer key (mode 600)
├── .active             # which model and engine are running, and the address it listens on
├── .active.json        # the running engine's configuration (recorded in spark-llm speed results)
├── models/             # downloaded weights, one folder per model and format (DeepSeek: deepseek41/<set>/ with its pack, and shared/; 1214's in deepseek41-1214/ the same way)
├── polystrata/         # the Bash tool's PolyStrata checkout, at its commit: spark-llm never writes it
├── polystrata-checkout/ # spark-llm's PolyStrata checkout, its strata-poly build and the Strata engine (terminal/engine-feed)
├── polystrata-data/    # packs, run configs and the DFlash2 drafter (dflash2/), for both tools
├── strata-dsv41/       # Strata v0.2.13 checkout, its DeepSeek engine package (engine-dsv41/) and run configs
├── tensorfold/         # TensorFold release
├── velogb10/           # veloGB10 release, the Bash tool's, for both tools (the tarball and velogb10/gb10_inference)
├── blazux/             # the Bash tool's checkout of blazux's recipe, at its commit: spark-llm never writes it
├── blazux-checkout/    # spark-llm's checkout of blazux's qwen3.8-Flash-DGX recipe (vllm-flash), at its pinned commit
├── blazux-hf/          # the Hugging Face cache layout its serve.sh reads, with the fp8 side layers, for both tools
├── myllmbox/           # myllmbox's kit (recipe/, at its pinned commit), the recipe copy spark-llm writes, models/ (links), cache/
├── vllm-auth/          # the key-checking middleware mounted into the vLLM container
├── vllm-config/        # corrected config.json copies mounted over a checkpoint's own, where one is needed
├── venv/               # Hugging Face CLI
├── speed/              # speed and parity results (JSON)
├── logs/               # native engines' server logs (veloGB10: velogb10-<model>.log and velogb10-proxy.log)
├── cybench/            # patched Cybench checkout (.env holds the key, mode 600)
├── aider-bench/        # pinned Aider checkout and the Polyglot exercises (spark-llm aider)
└── results/            # per-run Cybench logs and tasks.tsv; Aider Polyglot runs (aider-<model>-<engine>-<timestamp>/)
```

Beside these:

- `.bench.lock`: the lock install, start and every benchmark run take, so two of them never overlap (new in 2.0.0: see [Commands](../README.md#commands)).
- `.spark-llm-verified` files, beside the large files they vouch for: a SHA-256 check already done, remembered by the file's size and modification time, so later installs and starts do not hash the file again.
- `.spark-llm-pack` stamps in PolyStrata's and Strata's packs, which record what each pack was made from, so a pack made from other files is made again.
