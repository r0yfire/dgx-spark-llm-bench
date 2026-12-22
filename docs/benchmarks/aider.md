# Aider Polyglot (`spark-llm aider`)

`spark-llm aider` runs [Aider](https://github.com/Aider-AI/aider)'s Polyglot benchmark against the model spark-llm is serving: 225 Exercism exercises in C++, Go, Java, JavaScript, Python and Rust. The model edits each exercise's files from its instructions; the tests run, and on a failure it sees their output and gets a second try. That edit-test loop is closer to agentic coding than a single-answer benchmark, and the scores (`pass_rate_1`, `pass_rate_2`, the share of well-formed edits) are on the same scale as [Aider's leaderboard](https://aider.chat/docs/leaderboards/).

```bash
spark-llm aider setup        # Aider and the exercises at their pinned commits, and the benchmark image (10-20 min)
spark-llm aider toolchains   # every language's tests once, no model: checks the image on this aarch64 machine
spark-llm aider run          # all 225 exercises on the running model; run it again to continue an interrupted run
spark-llm aider run 20       # 20 exercises, chosen at random by Aider
AIDER_KEYWORDS=python/exercises/practice/bowling spark-llm aider run   # chosen exercises
AIDER_SUBSET=aider-subset-60.txt AIDER_EFFORT=medium spark-llm aider run   # the fixed 60-exercise comparison set
spark-llm aider stats        # Aider's report of the latest run
```

`aider-polyglot.sh --setup`, `--toolchains`, `--run [N]` and `--stats [DIR]` run the same commands. Setup, the toolchain check and runs take the [lock](../../README.md#commands); the stats never do.

- Pinned: Aider at `5dc9490` (its `main`, which holds the benchmark harness) and the exercises at `7e0611e`. The image is built from that checkout's `benchmark/Dockerfile`, as Aider's benchmark README describes, and the run uses the pinned checkout unmodified.
- The model is reached as `openai/<served name>` through `OPENAI_API_BASE` at the host's LAN address, as Aider documents for OpenAI-compatible servers. The key goes into the container as an environment variable copied from spark-llm's own environment, never on a command line.
- Each model uses its recommended sampling, the same as for Cybench (temperature 0.6; for Qwen3.8 `top_p` 0.95 and `top_k` 20), with thinking on, up to 32,768 output tokens and a one-hour request timeout. `AIDER_THINKING=off` and `AIDER_MAX_TOKENS` change that. With thinking on, Qwen3.8-Flash-Next wrote about 25,000 tokens for each first answer in a three-exercise trial on PolyStrata (about 10 minutes per exercise), so all 225 exercises would take well over a day per model; a subset (`AIDER_SUBSET`, `spark-llm aider run N`, `AIDER_KEYWORDS`, `AIDER_LANGUAGES`) or a lower effort is the practical choice for comparing several models. With `AIDER_EFFORT=medium`, the 60-exercise subset took 68-77 minutes on each Flash-Next build measured ([Quality](../results.md#quality-cybench-and-aider-polyglot)).
- `AIDER_EFFORT` sets the reasoning effort through the chat template (`chat_template_kwargs.reasoning_effort`); unset, each template uses its own default. Qwen3.8 (27B and Flash-Next) takes `low`, `medium` or `xhigh` (default `xhigh`): `xhigh` and `low` add one sentence to the system prompt asking for careful or brief thinking, and `medium` adds none. Inkling 2 Mini's template has the same setting with the same names (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number from 0 to 0.99; default 0.9, `high`; `medium` is 0.7), which it writes into the prompt as a thinking effort level, so `AIDER_EFFORT=medium` means each template's own medium. Inkling has no switch to turn thinking off: `AIDER_THINKING=off` sends its lowest effort, `none`, which its card says still reasons a little. Inkling's sampling is its `generation_config.json` (temperature 1.0), as its card and vLLM recipe give no other advice.
- Qwen4-35B-A3B (`qwen4`, `qwen4-q8`, `qwen4-abl`, `qwen4-abl-mix31g`) takes `low`, `high` or `xhigh` (default `high`), and `off`, which is thinking off (`AIDER_THINKING=off`). It has no `medium`, so `AIDER_EFFORT=medium`, which the Flash-Next runs used, is refused for it. Its benchmark runs here use `AIDER_EFFORT=high`, the middle of its three levels as `medium` is of Qwen3.8's, and also its template's default; set it anyway, so the run's settings record it. Its sampling is its card's for thinking: temperature 1.0, `top_p` 0.95 and `top_k` 20.
- `aider-subset-60.txt` is the fixed set used to compare models: 10 exercises per language, 60 in all. For each language it takes a seeded sample of the sorted exercise names (Python's `random.Random("aider-subset-60/<language>").sample(names, 10)`, which gives the same list on every Python 3 version), at the pinned commit. The file is `src/spark_llm/benchmarks/aider/aider-subset-60.txt`, and its header has the command that regenerates it. Before a run, spark-llm checks that every line names exactly one exercise, since Aider selects exercises by substring.
- Edit format `diff`: both Qwen3 entries on Aider's leaderboard used it, Aider's own settings give it to its large Qwen models, and most leaderboard entries use it. `whole` would make the model rewrite entire files and spend far more time decoding.
- One exercise at a time (`AIDER_THREADS=1`), since the engines here serve one stream at a time, with two tries each (`AIDER_TRIES`).
- Results go to `$SPARK_LLM_HOME/results/aider-<model>-<engine>-<timestamp>/`: Aider's per-exercise logs and chat histories under `polyglot/`, the model settings used, `run.json` (the run's settings and the server's configuration), `stats.txt` and the total time over all sessions. `spark-llm aider run` continues the latest unfinished run of the same model, engine and settings (effort, thinking, subset and so on), and Aider skips exercises that already have a result; `AIDER_NEW=1` starts a new one.
- The tests run model-written code, so everything runs inside Aider's container with its 12 GB memory cap, as upstream requires.

## Settings

| Variable | Default | Purpose |
|---|---|---|
| `AIDER_SUBSET` | none | a file listing the exercises to run, one path per line (`#` comments allowed): as given, else beside `aider-polyglot.sh`, else, by its bare name, the package's (`aider-subset-60.txt`) |
| `AIDER_KEYWORDS` | none | only exercises whose path holds one of these (comma-separated) |
| `AIDER_LANGUAGES` | none | only these languages (comma-separated) |
| `AIDER_TRIES` | `2` | tries per exercise, as on the leaderboard |
| `AIDER_THREADS` | `1` | exercises in parallel (the engines here serve one stream at a time) |
| `AIDER_EDIT_FORMAT` | `diff` | the edit format |
| `AIDER_NEW` | `0` | `1` starts a new run even when an unfinished one exists |
| `AIDER_THINKING` | `on` | `on` or `off` |
| `AIDER_EFFORT` | none | the reasoning effort, through the chat template (unset: the template's own default) |
| `AIDER_MAX_TOKENS` | `32768` | the output limit of each reply |

## Reading the stats

`spark-llm aider stats` prints Aider's own `stats.txt`. Two of its counters are easy to misread:

- `exhausted_context_windows` counts replies Aider got no answer from because a token limit was hit: a context overflow, or a reply cut off at the output limit (`AIDER_MAX_TOKENS`, 32,768 tokens by default). Aider shows the same "has hit a token limit!" message and "Input tokens: ~N of 0" for both ("of 0": it has no limits on file for these models). In the runs here every one counted was the second kind, a reply cut off at 32,768 tokens: all but one were still thinking, and the one that was not, a Qwen4 reply, was a few dozen tokens into its edit. In the two Qwen4 runs the longest prompt was about 26,000 tokens, and the one of the Inkling-2-Mini heretic run (java/ocr-numbers) had an input of about 1,800 tokens, against a context of 262,144. Such a reply ends the try with no edit, and Aider then offers a link ("Open URL for more info?").
- `user_asks` counts Aider's own questions to the user, which the benchmark answers "yes" at once: "Attempt to fix lint errors?" after an edit (Aider's built-in linter flags some valid C++ and the model is asked to fix it, whichever model it is), and "Open URL for more info?" after a cut-off reply. It does not count the model's questions to the user, which show only as a failed first try.

Neither counter is a score: a cut-off reply counts as one failed try, and the lint and link prompts are answered and written to the exercise's chat history (`.aider.chat.history.md`).

## Pins

Aider and the exercises are pinned by commit (`aider_ref` and `polyglot_ref` in `src/spark_llm/benchmarks/aider/benchmark.toml`). The benchmark image is tagged `spark-llm-aider-benchmark:<the first 12 characters of aider_ref>`, so a new commit builds a new image; the setup skips the build while Docker holds that tag. What the Dockerfile at that commit fetches while it builds (its base image, the language toolchains, the packages it installs) is not pinned ([what floats](../security.md#what-floats-and-why)).
