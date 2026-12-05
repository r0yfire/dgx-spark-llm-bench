# Intentional differences

Where the package does not do what the Bash oracle does, on purpose. Generated from `differences.toml`, the
file the parity comparator reads (`compare.py`); `test_harness.py` checks that this page matches it. Each
entry says what the comparator tolerates for it, and on which side.

## clock-not-date

`started` in .active.json (and the timestamped names of speed and Cybench results) come from the package's clock, where the oracle runs `date +%Y-%m-%dT%H:%M:%S%z` (and `date +%Y%m%d-%H%M%S`). The world's `date` answers and the package's clock give the same instant, which both sides' normalization masks as {TS}; only the oracle makes the `date` query.

Tolerated, on the bash side: `records {"argv0": "date", "kind": "exec"}`.

## http-client-no-proxy

The package's HTTP client (urllib, no proxy handler) never uses a proxy for its requests to the model server, where the oracle's curl honors http_proxy, all_proxy and ALL_PROXY for its local probes, and would send the API key through that proxy. The curl stub records the proxy curl would use; the package's requests have none.

Tolerated, on the bash side: `record_fields {"field": "proxy", "kind": "http"}`.

## scrub-env-invalid-name

An inherited variable whose name is not a valid shell identifier (for example `a.b=1`) survives the oracle's scrub_env (compgen -e does not list it, and unset would refuse it), so a native server the oracle starts gets it; the package's Environment.scrubbed keeps only the allow-list, so its servers do not.

Tolerated, on the bash side: `env_names {"kind": "launch", "pattern": "^(?![A-Za-z_][A-Za-z0-9_]*$)"}`.

## two-invalid-settings-order

With two invalid engine settings at once, the package reports the first in registry order (the engines' order, then each engine's declared settings), the oracle the first in check_options' own order. Nothing is tolerated: every parity variant sets at most one invalid value (test_no_variant_sets_two_invalid_engine_values).

Tolerated: nothing (the cases avoid it).

## bench-lock

The package takes a lock, {BASE}/.bench.lock (flock), for install, start and every benchmark, so two runs never overlap; the oracle has none. The lock file the package creates is not compared.

Tolerated, on the package side: `tree "{BASE}/.bench.lock"`.

## oracle-mktemp-leak

aider-polyglot.sh's --run makes its model settings in a temporary file (`tmp=$(mktemp)`, line 223) and then checks the settings (model_settings); when it refuses one (AIDER_THINKING, AIDER_EFFORT, AIDER_MAX_TOKENS, or a model it has no sampling for) it dies and leaves that file in TMPDIR. The package does not leave it. Tolerated: only that file, on the oracle's side: an added `tmp.` plus mktemp's ten random characters directly in the run's TMPDIR.

Tolerated, on the bash side: `tree "{SIDE}/tmp/tmp.??????????"`.

## lock-held-env

While the package holds the benchmark lock (install, start), every program it runs with the run's own environment also gets SPARK_LLM_LOCK_HELD=<its pid> (BenchLock.held_env), so a spark-llm run started under it does not wait for its own lock; the oracle has no lock. Native servers and recipe scripts get their allow-listed environments exactly as before. Tolerated: that one variable's name, on the package's program runs only.

Tolerated, on the package side: `env_names {"kind": "exec", "pattern": "^SPARK_LLM_LOCK_HELD$"}`.

## empty-key-file-mode

When the key file exists but is empty, the oracle's ensure_key writes the new key into it with a redirection (`( umask 077; python3 -c ... > "$KEYFILE" )`), which keeps the file's own mode (a 644 file stays readable by everyone, with the key in it); the package's ApiKey.ensure writes it with mode 600, as every new key file gets. Nothing is tolerated: no scenario holds an empty key file (each that has one holds a key, or none).

Tolerated: nothing (the cases avoid it).

## need-docker-user-unset

With USER unset and a Docker that does not answer, the oracle stops at `USER: unbound variable` (set -u, in need_docker's message; bash's own status, 127), where the package prints `error: cannot talk to Docker (is in the docker group?)` with status 1. Nothing is tolerated: every case runs with USER set (harness.case_env).

Tolerated: nothing (the cases avoid it).
