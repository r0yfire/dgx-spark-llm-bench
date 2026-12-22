# SGLang for Inkling-2-Mini (`sglang`)

`inkling2mini-heretic` runs on SGLang's Inkling build (`lmsysorg/sglang:inkling-2-mini`, pinned by digest) with the flags of a [spark-arena](https://spark-arena.com) recipe measured on one Spark, with the model path, the served name and the port changed and one flag left out: DSpark drafting (8 draft tokens, block verification), FA4 attention, 91% of the memory for SGLang, Inkling's reasoning and tool-call parsers, and 262,144 tokens of context (`CTX` up to the model's 1,048,576). The recipe's `--enable-unified-memory` is left out because with it this image stops at start-up: its unified memory pool maps the full-attention KV slots through a table, and the DSpark draft head's verify step needs them unmapped. Without it, SGLang's standard pool holds 1,670,400 tokens. (The other way to start it, `SGLANG_RAGGED_VERIFY_MODE=compact`, was measured elsewhere on a GB10 at about half the decode speed.) SGLang's radix cache, which lets a conversation's next turn reuse its cached prefix, is on by default. SGLang takes its API key only as a command-line argument, which would put the key in the process list, so the container listens on `127.0.0.1:8002` only (`SG_PORT`) and `auth-proxy.py` serves `BIND:PORT` in front of it, as for veloGB10.

## Settings and logs

Settings: `SG_PORT` and `SG_EXTRA` ([Settings](../../README.md#settings)).

The server's log is `docker logs llm-<model>`, its key proxy's `~/spark-llm/logs/sglang-proxy.log`. A container that exits during the start is removed.
