# Changelog

## 2.0.0 (unreleased)

The Bash tool became `spark-llm`, a Python package. It does what `spark-llm.sh` and `aider-polyglot.sh` did, on the same state folder, with the same settings, messages, file formats and results, and the parity tests hold it to that: the package and the Bash tool run the same cases, and their traces must match. Each difference below is on purpose, and each names its entry in [tests/parity/INTENTIONAL_DIFFERENCES.md][differences], which says exactly what differs and what the tests tolerate.

### Added

- The `spark-llm` command: `list`, `install`, `start`, `stop`, `status`, `speed`, `parity`, `cybench setup|run|summary`, `aider setup|run|toolchains|stats`, `cleanup` and `pins check`, with the global options `--yes`, `--dry-run`, `--no-wait` and `--version`. With no command, it opens the interactive menu.
- A lock, `.bench.lock` in the state folder, taken by install, start and every benchmark run, so two of them never overlap; a run that finds it held names the holder and waits, or with `--no-wait` fails at once ([bench-lock][bench-lock]). While a run holds the lock, the programs it runs with its own environment get `SPARK_LLM_LOCK_HELD`, so a `spark-llm` they start does not wait for its own lock; native servers and recipe scripts, which get environments of their own, do not ([lock-held-env][lock-held-env]).
- `spark-llm pins check`, which reports for every pin whether upstream has something newer ([docs/pins.md](docs/pins.md)).
- Documentation split by topic under `docs/`, a contribution guide, and this changelog.
- Unit, integration and parity tests, and the gate that runs them before every commit (`tools/gate.sh`).
- Qwen4-35B-A3B, stock and abliterated, as six builds after the Bash tool's: the stock model as `qwen4` (Unsloth's UD-Q4_K_XL GGUF on llama.cpp, NVIDIA's NVFP4 on vLLM, and ISTA-DASLab's GSQ-RCO IQ3_XXS on PolyStrata's `strata-poly`) and `qwen4-q8` (UD-Q8_K_XL), and OrcaRouter's abliterated GGUF as `qwen4-abl` (Mix-33G) and `qwen4-abl-mix31g` (Mix-31G), each pinned to the revision its repo had on 2026-12-21 and measured on 2026-12-22 ([Results](docs/results.md#bumped-engines-and-new-models); [builds-added-since-v1][builds-added-since-v1]). For the GSQ-RCO build, a PolyStrata build can name its n-gram table with the option `ple_table`, which `strata-poly` reads with `--ple-gguf` in place of the split's last shard, and, as PolyStrata's own Qwen4 install does, its architecture (`arch`) and the expert profile its pack starts with (`expert_profile`). A vLLM build can give its container variables of its own (`container_env`), which the NVFP4 build uses as AEON's Qwen4 recipe does, with vLLM's disk offload of the n-gram table; and `VLLM_SPEC=dflash` on a vLLM build with no DFlash2 drafter is refused before anything runs ([vLLM](docs/engines/vllm.md)).
- Images for the abliterated Qwen4-35B-A3B: with `LLAMA_VISION=on` (off by default), `qwen4-abl` and `qwen4-abl-mix31g` on llama.cpp are given Unsloth's image projector of the stock model (`--mmproj`, with at least 1024 tokens an image), since OrcaRouter's files are text-only. The install downloads the one file, pinned through the new setting `QWEN4_MMPROJ_REPO`, whatever `LLAMA_VISION` says. A llama.cpp build can name a projector with the options `mmproj` and `mmproj_repo`, and its flags with `mmproj_args`, and an install's extra download can name single files of a repo ([llama.cpp](docs/engines/llamacpp.md#images)).
- DeepSeek-V4.1-Flash-1214, DeepSeek's refresh of 1017, as `deepseek41-1214`: AtomicChat's GSQ-RCO IQ2_XXS set and Unsloth's 1214 DSpark drafter on Strata v0.2.13, pinned to the revisions of 2026-12-21 and measured on 2026-12-22 ([Results](docs/results.md#deepseek-v41-flash-1214); [builds-added-since-v1][builds-added-since-v1]). Strata pins none of its files, and its set's layout is not 1017's (seven shards, the Engram table among them), so a Strata build may now leave out `engram` and `engram_meta`, and its pack then reads all its shards from their own folder; any pinned file above the Hugging Face library's 50 GB limit is downloaded with `curl`, as 1017's Engram is; and a file linked from another set's folder is linked from the link's own folder, so a shard in a subfolder (1214's `IQ2_XXS/`) gets a link that leads to it, where the Bash tool's rule would make one that leads nowhere, and a link to a file at a set's top is made as the Bash tool made it ([Strata](docs/engines/strata.md#deepseek-v41-flash-1214)).
- Measurements made with the package on 2026-12-22, in a new section of `docs/results.md` that leaves every old row as it was ([Results](docs/results.md#bumped-engines-and-new-models)): single prompts and the agent loop for all 19 builds, the six Qwen4-35B-A3B builds, DeepSeek-V4.1-Flash-1214 and the 12 builds on bumped engines (8 of the 12 within 10% of their published rows in every cell of the single prompts); Qwen4's drafting on vLLM (4 drafts, the default, decodes fastest in the 4k and 16k cases); and Cybench and Aider for one build of each Qwen4 model (abliterated on llama.cpp: 9 of 10 Cybench tasks in 28 minutes, 68.3% on Aider after two tries; stock on vLLM: 8 of 10 in 52 minutes, 66.7%). The README's summary gains two tables of them, and `tools/readme_numbers/` checks each of their rows cell by cell against the page, the new recommendation bullet's numbers against one row, and the published side of the page's two comparisons with the published rows against those rows, with the old results pinned as before. `cybertiel-q8` was never installed, so it has no row. TensorFold 1.4.7's disk spill of conversation states, and Aider's `exhausted_context_windows` and `user_asks` counters, are explained in [TensorFold](docs/engines/tensorfold.md) and [Aider Polyglot](docs/benchmarks/aider.md#reading-the-stats).

### Changed

- `docs/results.md` says that Inkling-2-Mini heretic hit the output limit while thinking on one Aider exercise, where it said it ran out of context: the run's record shows one reply cut off at 32,768 tokens with its input at about 1,800 tokens of 262,144, which Aider counts as an exhausted context window. No score changes.
- `spark-llm.sh` and `aider-polyglot.sh` are now wrappers. They read the old flags as before and run the package's command for them, from the checkout with its locked dependencies (`uv run --frozen`). They need [uv](https://docs.astral.sh/uv/getting-started/installation/), and print that link without it. `spark-llm.sh -h` prints the wrapper's own help, which maps each flag to its command ([wrapper-help][wrapper-help]).
- `speedtest.py`, `auth-proxy.py` and `aider-subset-60.txt` moved into the package (`src/spark_llm/`), unchanged. `speedtest.py`, the key proxy and the virtual environments spark-llm makes run on the first `python3` in an absolute folder of `PATH` outside the package's own environment; the Bash tool took the first `python3` on `PATH`, which under `uv run` is the package's ([python3-outside-package-bin][python3-outside-package-bin]).
- Everything that floated is pinned to what the Spark held: eight model builds at their Hugging Face revisions ([pinned-model-revisions][pinned-model-revisions]), the 27B DFlash2 drafter ([pinned-drafter-revision][pinned-drafter-revision]), the Cybench image by digest, and the `VLLM_IMAGE` and `LLAMA_IMAGE` images by digest too, to what their tags named on 2026-12-21 (below), each of which cleanup removes by digest and tag ([pinned-images][pinned-images]), the Hugging Face CLI and ninja by version ([pinned-tools][pinned-tools]), and the Cybench checkout by commit ([cybench-pinned-clone][cybench-pinned-clone]). The [README](README.md#what-is-pinned) has the values.
- Aider honors the global `--dry-run` ([aider-dry-run][aider-dry-run]). An unknown or missing Aider action is a usage error, status 2, where the Bash tool printed its header and exited 1; a message that named `aider-polyglot.sh` names it by its absolute path, or, without a checkout, the package's own command ([aider-script-name][aider-script-name]). A model without Aider settings is told to add them to its model file ([aider-model-settings-message][aider-model-settings-message]).
- A Cybench run ends by naming the command that summarizes it: the checkout's `spark-llm.sh` by its absolute path, or `spark-llm cybench summary` without a checkout ([cybench-summary-command][cybench-summary-command]).
- Ctrl-C during a Cybench task stops that task at once, removes its containers and ends the run, where the Bash tool waited for the task to end and went on ([cybench-interrupt][cybench-interrupt]). Ctrl-C during an action the menu runs ends the menu ([menu-interrupt][menu-interrupt]). A menu number with a leading zero is read as decimal ([menu-number-leading-zero][menu-number-leading-zero]).
- Time stamps come from the package's clock instead of `date` ([clock-not-date][clock-not-date]).
- Engines move past the Bash tool's pins, each for its own reason ([bumped-engines][bumped-engines]): PolyStrata builds from upstream (simplexai-labs) at a pinned commit instead of our fork, since upstream serves Qwen4 and now builds on aarch64 itself (the printed title stays v1.0.0's "r0yfire fork"); TensorFold 1.4.7 instead of 1.3.6, its latest release, with CUDA fixes for Flash-Next and FP8 KV; and blazux's recipe at `26370b8` instead of `01731a1`, for its fix of a parser bug that could hide an answer already generated. veloGB10 stays at the Bash tool's v0.8.1, in the Bash tool's folder, because the Bash tool finds its server by that release's path; v0.8.6, its latest, follows once the Bash tool no longer shares the state folder. `spark-llm pins check` looks it up under its repository's new name, sf-stav/VeloEngine. The vLLM and llama.cpp images move to what their tags named on 2026-12-21, which serve Qwen4 ([pinned-images][pinned-images]). The first results were measured with the Bash tool's pins, and the last ones with the package's. What spark-llm builds at another commit than the Bash tool goes into a place of its own, so the Bash tool keeps running what it installed: PolyStrata's checkout into `polystrata-checkout/` ([polystrata-checkout][polystrata-checkout]) and blazux's recipe into `blazux-checkout/` ([vllm-flash-recipe-checkout][vllm-flash-recipe-checkout]).

### Security and safety

- spark-llm's requests to the model server use no proxy, where the Bash tool's `curl` honored `http_proxy`, `all_proxy` and `ALL_PROXY` and would have sent the key through a proxy ([http-client-no-proxy][http-client-no-proxy]).
- A native server's environment drops a variable whose name is not a shell name ([scrub-env-invalid-name][scrub-env-invalid-name]).
- An empty key file gets its new key with mode `600` ([empty-key-file-mode][empty-key-file-mode]), a key file that is not UTF-8 text is refused with one line naming the file by a start (a dry start too, before it stops or launches anything), the check of a vLLM build's `container_env` values, the check that no key reaches `.active.json` and a Cybench run, where the Bash tool read its bytes; Aider's run still reads the bytes, and the speed script, the Bash tool's own, still ends in Python's `UnicodeDecodeError` ([key-file-not-utf8][key-file-not-utf8]), and Cybench's `.env`, which holds the key, is always written with mode `600` ([cybench-env-file-mode][cybench-env-file-mode]).
- `.active.json` is not written when a field of the run config would hold the key: the start ends with an error, the server left running ([active-json-key-check][active-json-key-check]).
- `cleanup all` also refuses a state folder that resolves to the root folder, the home folder, the current folder or one of their parents ([cleanup-all-resolved-guard][cleanup-all-resolved-guard]), and `cleanup weights` and `all` refuse to delete through a link that makes a folder they remove the root folder, the home folder or one of its parents, or the state folder or one of its parents ([cleanup-linked-folder][cleanup-linked-folder]).
- After a failed `run.sh`, `vllm-myllmbox` removes the kit's container only when it carries spark-llm's label, so a container you started by hand is left alone ([myllmbox-container-label][myllmbox-container-label]).
- An `*_EXTRA` word with a wildcard and a bash character class (`[[:digit:]]*`) or a backslash, which bash would glob in a way the package cannot, is refused before anything is stopped or written ([extra-word-class-or-backslash][extra-word-class-or-backslash]).

### Edge cases worded differently

These differ only on unusual input: a missing or broken file, an unset variable, a state folder spelled an unusual way. Mostly, the package prints one plain error where the Bash tool printed a traceback or a shell error, with the same exit status and after the same steps. None of them changes what a normal run does:

- an unset `USER` with Docker down ([need-docker-user-unset][need-docker-user-unset]), an unset `HOME` ([cleanup-all-home-unset][cleanup-all-home-unset]), a `CTX` too large for bash ([ctx-overflow-test-message][ctx-overflow-test-message]), and two invalid settings at once ([two-invalid-settings-order][two-invalid-settings-order]);
- a state folder given with a trailing slash ([home-trailing-slash][home-trailing-slash]), as a relative path ([relative-home][relative-home]), or spelled another way when finding a running server ([home-spelling-markers][home-spelling-markers]), and a state folder whose path holds a Unicode space ([space-class-locale][space-class-locale]);
- a file that cannot be made, written or read ([file-error-message][file-error-message], [active-file-is-a-folder][active-file-is-a-folder], [fp8-index-unreadable][fp8-index-unreadable], [config-fix-unreadable][config-fix-unreadable], [myllmbox-recipe-unreadable][myllmbox-recipe-unreadable], [printed-json-value-edges][printed-json-value-edges]);
- a program or folder that is missing ([missing-program-message][missing-program-message], [launch-folder-cd-message][launch-folder-cd-message]);
- the speed test's, Cybench's and Aider's own edge cases ([speed-edges][speed-edges], [cybench-edges][cybench-edges], [aider-edges][aider-edges]), and the temporary file the Bash tool's Aider run left behind when it refused its settings ([oracle-mktemp-leak][oracle-mktemp-leak]).

## 1.0.0

The Bash tool: `spark-llm.sh`, `aider-polyglot.sh`, `speedtest.py` and `auth-proxy.py`, as of commit `4c52fb6` on `main`. The [results](docs/results.md) were measured with it, but for the [last section](docs/results.md#bumped-engines-and-new-models), which the package measured, and `tests/oracle/` holds its scripts byte for byte.

[differences]: tests/parity/INTENTIONAL_DIFFERENCES.md
[clock-not-date]: tests/parity/INTENTIONAL_DIFFERENCES.md#clock-not-date
[http-client-no-proxy]: tests/parity/INTENTIONAL_DIFFERENCES.md#http-client-no-proxy
[scrub-env-invalid-name]: tests/parity/INTENTIONAL_DIFFERENCES.md#scrub-env-invalid-name
[two-invalid-settings-order]: tests/parity/INTENTIONAL_DIFFERENCES.md#two-invalid-settings-order
[bench-lock]: tests/parity/INTENTIONAL_DIFFERENCES.md#bench-lock
[oracle-mktemp-leak]: tests/parity/INTENTIONAL_DIFFERENCES.md#oracle-mktemp-leak
[lock-held-env]: tests/parity/INTENTIONAL_DIFFERENCES.md#lock-held-env
[empty-key-file-mode]: tests/parity/INTENTIONAL_DIFFERENCES.md#empty-key-file-mode
[key-file-not-utf8]: tests/parity/INTENTIONAL_DIFFERENCES.md#key-file-not-utf8
[need-docker-user-unset]: tests/parity/INTENTIONAL_DIFFERENCES.md#need-docker-user-unset
[home-trailing-slash]: tests/parity/INTENTIONAL_DIFFERENCES.md#home-trailing-slash
[ctx-overflow-test-message]: tests/parity/INTENTIONAL_DIFFERENCES.md#ctx-overflow-test-message
[cleanup-all-home-unset]: tests/parity/INTENTIONAL_DIFFERENCES.md#cleanup-all-home-unset
[extra-word-class-or-backslash]: tests/parity/INTENTIONAL_DIFFERENCES.md#extra-word-class-or-backslash
[active-file-is-a-folder]: tests/parity/INTENTIONAL_DIFFERENCES.md#active-file-is-a-folder
[cleanup-all-resolved-guard]: tests/parity/INTENTIONAL_DIFFERENCES.md#cleanup-all-resolved-guard
[cleanup-linked-folder]: tests/parity/INTENTIONAL_DIFFERENCES.md#cleanup-linked-folder
[relative-home]: tests/parity/INTENTIONAL_DIFFERENCES.md#relative-home
[file-error-message]: tests/parity/INTENTIONAL_DIFFERENCES.md#file-error-message
[fp8-index-unreadable]: tests/parity/INTENTIONAL_DIFFERENCES.md#fp8-index-unreadable
[config-fix-unreadable]: tests/parity/INTENTIONAL_DIFFERENCES.md#config-fix-unreadable
[space-class-locale]: tests/parity/INTENTIONAL_DIFFERENCES.md#space-class-locale
[myllmbox-recipe-unreadable]: tests/parity/INTENTIONAL_DIFFERENCES.md#myllmbox-recipe-unreadable
[home-spelling-markers]: tests/parity/INTENTIONAL_DIFFERENCES.md#home-spelling-markers
[missing-program-message]: tests/parity/INTENTIONAL_DIFFERENCES.md#missing-program-message
[myllmbox-container-label]: tests/parity/INTENTIONAL_DIFFERENCES.md#myllmbox-container-label
[python3-outside-package-bin]: tests/parity/INTENTIONAL_DIFFERENCES.md#python3-outside-package-bin
[active-json-key-check]: tests/parity/INTENTIONAL_DIFFERENCES.md#active-json-key-check
[printed-json-value-edges]: tests/parity/INTENTIONAL_DIFFERENCES.md#printed-json-value-edges
[launch-folder-cd-message]: tests/parity/INTENTIONAL_DIFFERENCES.md#launch-folder-cd-message
[speed-edges]: tests/parity/INTENTIONAL_DIFFERENCES.md#speed-edges
[cybench-pinned-clone]: tests/parity/INTENTIONAL_DIFFERENCES.md#cybench-pinned-clone
[cybench-env-file-mode]: tests/parity/INTENTIONAL_DIFFERENCES.md#cybench-env-file-mode
[cybench-summary-command]: tests/parity/INTENTIONAL_DIFFERENCES.md#cybench-summary-command
[cybench-edges]: tests/parity/INTENTIONAL_DIFFERENCES.md#cybench-edges
[cybench-interrupt]: tests/parity/INTENTIONAL_DIFFERENCES.md#cybench-interrupt
[aider-script-name]: tests/parity/INTENTIONAL_DIFFERENCES.md#aider-script-name
[aider-model-settings-message]: tests/parity/INTENTIONAL_DIFFERENCES.md#aider-model-settings-message
[aider-edges]: tests/parity/INTENTIONAL_DIFFERENCES.md#aider-edges
[aider-dry-run]: tests/parity/INTENTIONAL_DIFFERENCES.md#aider-dry-run
[pinned-model-revisions]: tests/parity/INTENTIONAL_DIFFERENCES.md#pinned-model-revisions
[pinned-drafter-revision]: tests/parity/INTENTIONAL_DIFFERENCES.md#pinned-drafter-revision
[pinned-images]: tests/parity/INTENTIONAL_DIFFERENCES.md#pinned-images
[pinned-tools]: tests/parity/INTENTIONAL_DIFFERENCES.md#pinned-tools
[menu-number-leading-zero]: tests/parity/INTENTIONAL_DIFFERENCES.md#menu-number-leading-zero
[bumped-engines]: tests/parity/INTENTIONAL_DIFFERENCES.md#bumped-engines
[builds-added-since-v1]: tests/parity/INTENTIONAL_DIFFERENCES.md#builds-added-since-v1
[polystrata-checkout]: tests/parity/INTENTIONAL_DIFFERENCES.md#polystrata-checkout
[vllm-flash-recipe-checkout]: tests/parity/INTENTIONAL_DIFFERENCES.md#vllm-flash-recipe-checkout
[menu-interrupt]: tests/parity/INTENTIONAL_DIFFERENCES.md#menu-interrupt
[wrapper-help]: tests/parity/INTENTIONAL_DIFFERENCES.md#wrapper-help
