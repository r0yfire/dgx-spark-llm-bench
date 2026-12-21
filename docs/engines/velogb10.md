# veloGB10 (`velogb10`)

A native engine: no container. spark-llm installs its release under the state folder and starts it, and its key proxy, with the reduced environment native engines get ([Security](../security.md#credentials-in-your-shell)).

[veloGB10](https://github.com/sf-stav/veloGB10) is an inference engine written for the GB10 only. Its repository is now [sf-stav/VeloEngine](https://github.com/sf-stav/VeloEngine). spark-llm installs its release (`v0.8.6`; the results used `v0.8.1`) after checking the tarball against the SHA-256 pinned in the engine's file, and serves Qwen3.8-Flash-Next from Lygodactylus's EXL3 build (`flashnext-abl --engine velogb10`) with the flags of veloGB10's documented one-GB10 command: one lane (`--max-batch 1`), the full 262,144-token window (the most it serves; `CTX` above that is refused), MTP drafting with the model's head (`--mtp auto`), and the n-gram table in RAM when it fits after loading (`--ple-ram auto`; on the Spark it does, 18.5 GiB). No thinking override: the chat template decides, and a request can turn thinking off as with every engine. veloGB10 does not refuse a context it cannot fit: it serves a shorter one. After each start spark-llm compares the context the server reports with `CTX` and warns when it is shorter.

The release's binary is `velogb10/gb10_inference` under the state folder, a path that names no version, so spark-llm counts it as the pinned release only with that release's tarball beside it: an install over an older release (the Bash tool's `v0.8.1`) fetches the pinned one and unpacks it over the old binary.

veloGB10 has no API-key option, so it listens on `127.0.0.1:8001` only (`VG_PORT`), and `auth-proxy.py` from this repo (Python standard library only) serves `BIND:PORT`: it requires the bearer key on every route except `GET /health`, compares it in constant time, does not pass it on to the engine, and relays streamed answers piece by piece so time-to-first-token and decode timing are the engine's. spark-llm starts, checks and stops the two together; if either exits during start-up, it stops the other. veloGB10 refuses to start when any `GB10_*` variable is set; the reduced environment native engines get (see [Security notes](../security.md#credentials-in-your-shell)) contains none.

veloGB10's prefix cache is off by default. Its help says it gives "~3x faster follow-up turns on multi-turn/agent traffic", and that it is not bit-exact: a turn read from the cache can word an answer differently from a cold read, while greedy MTP stays lossless. spark-llm turns it on (`VG_PREFIX_CACHE=off` restores the default), with veloGB10's defaults for the rest: up to 4 GiB of intermediate prefill checkpoints (bit-identical to a fresh read), and a prefix pool of up to 32 GiB that keeps a conversation's state when another one takes the lane, without ever taking free memory below 20 GiB.

## Settings and logs

Settings: `VG_PREFIX_CACHE`, `VG_PORT` and `VG_EXTRA` ([Settings](../../README.md#settings)).

The engine's log is `~/spark-llm/logs/velogb10-<model>.log`, its key proxy's `~/spark-llm/logs/velogb10-proxy.log`.
