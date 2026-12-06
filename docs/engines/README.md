# Engines

One page per engine, in the order `spark-llm status`, `stop` and `cleanup` go through them. Each engine is a folder under `src/spark_llm/engines/` (its `engine.toml` and `engine.py`); [Adding an engine](../adding.md#an-engine) says what goes in one.

| `--engine` | Runs | Requires the API key through |
|---|---|---|
| [`polystrata`](polystrata.md) | natively | its own server's key option (`STRATA_API_KEY`) |
| [`strata`](strata.md) | natively | its own server's key option (`STRATA_API_KEY`) |
| [`tensorfold`](tensorfold.md) | natively | its own key option (`--api-key-file`) |
| [`velogb10`](velogb10.md) | natively, on `127.0.0.1` | `auth-proxy.py` in front of it (veloGB10 has no key option) |
| [`vllm`](vllm.md) | in Docker | vLLM's own check and spark-llm's key middleware |
| [`vllm-flash`](vllm-flash.md) | in Docker, started by blazux's `serve.sh` | vLLM's own check and spark-llm's key middleware |
| [`vllm-myllmbox`](vllm-myllmbox.md) | in Docker, started by myllmbox's `run.sh` | vLLM's own check and spark-llm's key middleware |
| [`sglang`](sglang.md) | in Docker, on `127.0.0.1` | `auth-proxy.py` in front of it (SGLang takes its key only on the command line) |
| [`llamacpp`](llamacpp.md) | in Docker | its own key option (`--api-key-file`) |

Every start checks that the server refuses requests without the key, and stops it otherwise ([Security](../security.md#the-api-key)).
