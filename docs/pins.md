# Pins

Every download spark-llm makes is pinned in the model, engine and benchmark files under `src/spark_llm/` and in `src/spark_llm/tools.toml`: a Hugging Face revision, an image digest, a commit, a release with its SHA-256, or a version. [What is pinned](security.md#what-is-pinned) lists them. A pin changes only by an edit; `spark-llm pins check` says which ones upstream has moved past.

## `spark-llm pins check`

```bash
spark-llm pins check
spark-llm pins check --help
```

For every pin, it asks upstream what the pin follows holds now, and prints one line per pin, then one line of counts per kind:

| Kind | What it follows | Asked of |
|---|---|---|
| `hf` | a model repo's `main` branch | the Hugging Face revision API |
| `image` | the tag the digest was read from | the image registry (a manifest `HEAD`, behind the registry's anonymous pull token) |
| `git` | the branch head, or the tag a release commit was made from | `git ls-remote` |
| `release` | the latest release | GitHub's latest release |
| `pypi` | the latest version | PyPI's JSON |

Each pin is one of:

- `current`: upstream has the pinned value.
- `outdated`: upstream has another commit or digest, or a higher version. The line shows it.
- `held`: its file says it must not move, with the reason (a `[tracks]` entry `held: <reason>`). The line shows what upstream has and the reason. For example, the DeepSeek revisions move only with Strata's release, and the stock Qwen3.8-Flash-Next revision only with `PS_REF`.
- `unknown`: the lookup failed (offline, a timeout), a gated repo needs `HF_TOKEN`, or the repository moved: the server answered with a redirect, which the check does not follow (move the pin to the new name or, where the downloads keep the old URL, name the new one in the engine's `renamed_to`, as veloGB10's file does). The line says why. GitHub redirects a moved repository's release lookup (`tests/unit/test_pins_check.py::test_a_release_repo_that_moved_is_unknown_and_its_redirect_is_not_followed`, and `::test_a_release_is_looked_up_under_its_repos_new_name_while_the_download_keeps_the_old_url`); `git ls-remote` runs with `-c http.followRedirects=false`, so a git server's redirect is refused too (`::test_a_git_repo_that_moved_is_unknown_and_its_redirect_is_not_followed`, and with the real git `tests/integration/test_pins_lookup.py::test_pins_check_follows_no_git_redirect_and_names_the_move`). GitHub's git service answers a renamed repository's old URL itself, without a redirect, so a git pin on GitHub keeps reading the same repository under its old name, and its rename shows only on GitHub.

A line looks like this (from a run on 2026-12-06):

```
outdated  hf       qwen27b-abl:vllm: orcarouter/Qwen3.8-27B-Uncensored-NVFP4 (main) at d350e02d82203d5bf07a1e203c997581f235f407, upstream has 94643e8c46f43f41f79b1422f15e66dc8ecd1855
hf: 26 pins, 11 current, 6 outdated, 9 held, 0 unknown
```

### Exit status

| Status | When |
|---|---|
| 0 | no pin it follows is outdated, and every one was looked up |
| 1 | a pin it follows is outdated (or another error stopped the run) |
| 2 | a usage error |
| 3 | no pin it follows is outdated, but one could not be looked up |

A held pin never counts, whether it is held or unknown. Checked by `tests/unit/test_pins_check.py::test_the_exit_status_is_outdated_then_unknown_then_0`, `::test_a_held_pin_never_counts_in_the_exit_status`, `::test_pins_check_exits_3_when_every_lookup_fails` and `::test_the_help_names_each_exit_status`.

### What it touches

- It only reads. It needs no GPU, no Docker and no state folder. Like every command that reads the settings (all but `list`), it needs `HOME` or `SPARK_LLM_HOME` to be set, but it never reads, makes or locks the state folder (`tests/unit/test_pins_check.py::test_pins_check_needs_no_state`). Under `--dry-run` it looks up the same (`::test_pins_check_under_dry_run_looks_up_the_same`).
- Its HTTP lookups use no proxy and read none from the environment (`tests/integration/test_adapters/test_http_no_proxy.py`: with every proxy variable naming a loopback listener, http and https requests still go straight to their server, and the listener sees no connection). Behind a network that needs a proxy, those lookups are unknown, while the `git` lookups, which do get the proxy variables (below), still work: the check then exits 3, or 1 when a pin it could look up is outdated.
- Every request names the program, `User-Agent: spark-llm/2.0.0`, and nothing about you (`tests/integration/test_adapters/test_http.py::test_http_names_the_program_it_is`).
- `HF_TOKEN`, when set, is sent with the Hugging Face lookups only, to `huggingface.co` only, and never shown (`tests/unit/test_pins_check.py::test_the_token_goes_to_hugging_face_only_and_is_never_shown`). It is needed only for a gated repo; without it, a gated repo is unknown (`::test_gated_repo_unknown_without_token`).
- `git ls-remote` runs in an empty temporary folder of its own, which is also its `HOME`, so it reads no git configuration (yours, the system's, or a repository's above the folder), no `.netrc`, never prompts, and follows no redirect. It does get the environment's proxy variables (`http_proxy`, `https_proxy`, `all_proxy`, `no_proxy` and their upper-case forms) and certificate variables. Checked by `tests/unit/test_pins_check.py::test_git_runs_in_a_temporary_folder_of_its_own_outside_any_repository` and `::test_git_reads_no_netrc_its_home_is_its_own_folder`, and with the real git by `tests/integration/test_pins_lookup.py::test_pins_check_reads_no_repositorys_config` and `::test_pins_check_sends_no_netrc_login`.
- Each source is asked once, however many pins share it (`tests/unit/test_pins_check.py::test_each_source_is_asked_once`).

## Bumping a pin

1. Edit the pin where it is declared: a build's `revision` in its model file, an image digest or a commit in an engine's or benchmark's file, a version in `tools.toml`.
2. Update the docs that write the value by hand: the README's [What is pinned](../README.md#what-is-pinned) table and, for `VLLM_IMAGE` or `LLAMA_IMAGE`, its [Settings](../README.md#settings) default; Cybench's commit and image in [its page](benchmarks/cybench.md#pins); Aider's two commits (their first seven characters) in [its page](benchmarks/aider.md); the image tag vllm-flash builds from blazux's commit in [its page](engines/vllm-flash.md). `tests/unit/test_docs_pins.py` fails until each of these is the declaration's value, and on any full commit hash or image digest in README.md or docs/ that no declaration holds.
3. The test does not check the versions written in the Bash tool's README text, which `tools/readme_numbers/` keeps as they were: TensorFold's `1.3.6` (the `TF_VERSION` row in Settings), veloGB10's `v0.8.1`, Strata's `v0.2.13`, and the image versions in the engine pages (`vllm/vllm-openai:v0.33.0`, myllmbox's v5.4, SGLang's `inkling-2-mini`). Find them with `grep -rn` and write the new value beside the old one, saying which one the results used. A changed Settings row also needs an entry in `CHANGED_ROWS` in `tools/readme_numbers/pinned.py`, with the reason, and the old row kept, as `VLLM_IMAGE`'s is in [Moving from the Bash tool](from-the-bash-tool.md#defaults-that-changed).
4. For a pin in the README's table, update its value in `tests/unit/test_pins.py` (`SPARK_REVISIONS`, `SPARK_DRAFTER`, `SPARK_IMAGES` or `SPARK_TOOLS`, which `test_what_floated_is_pinned_to_what_the_spark_holds` checks).
5. For an image pin, read the new image's ID on the Spark (`docker image inspect -f '{{.Id}}' <the new reference>`) into `PINNED_IMAGE_IDS` in `tests/parity/world.py`. `tests/unit/test_pins.py` fails until they agree.
6. A pin the Bash tool holds too (most of them) then differs from the one in `tests/oracle/`, and the parity tier reports the difference until it is listed in `tests/parity/differences.toml` ([tests/parity/README.md](../tests/parity/README.md#adding-to-it)): a `bump` pin with the Bash tool's exact value, as `bumped-engines` lists them. The unit tests then run the Bash tool at the new value (`tests/unit/oracle_shell.py`).
7. Install and start the builds that use it on the Spark, and run the gate.

A pin that changes what a build serves changes what is measured, so its results are new results: say so beside them.
