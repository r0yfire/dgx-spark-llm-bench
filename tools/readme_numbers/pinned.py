"""What the guard pins: where the results are (README.md's `Results` section and docs/results.md), the lines and
rows of the new text's own that it allows there, the README's summary, and the old lines and rows changed on purpose,
each with its reason. A change of the docs the guard refuses is made here, with its reason, or not at all."""

README = "README.md"
RESULTS_FILE = "docs/results.md"
RESULTS = "Results"  # the old section's heading text, and the README's

# The captions of the README's summary tables (lines of NEW_RESULTS_LINES). SUMMARY pins the rows under the first two
# (the old README's), NEW_SUMMARY those under the last two (the models added since, measured with this package).
FASTEST = "Measured with the Bash tool: the build with the fastest decode for each model, and the recommended one:"
QUALITY = "Measured with the Bash tool: quality, on the Cybench and Aider Polyglot subsets:"
NEW_FASTEST = "Measured with this package, the models added since: the build with the fastest decode for each model:"
NEW_QUALITY = (
    "Measured with this package, the models added since: quality, on the Cybench and Aider Polyglot subsets, of the "
    "build picked for each (the shortest agent loop; the DeepSeek model was not run):"
)
# The heading of the new section of docs/results.md: the measurements made after the old README, with this package. It
# runs to the end of the page (a line of NEW_RESULTS_LINES).
NEW_SECTION = "## Bumped engines and new models"
# The heading and caption the table of builds not yet measured sits directly under, when UNMEASURED_ROWS pins any
# (then lines of NEW_RESULTS_LINES, and above NEW_SECTION).
UNMEASURED_HEADING = "## Not yet measured"
UNMEASURED_CAPTION = (
    "Builds added after these measurements, which no run here has measured yet, each named apart from the rows above:"
)
# The lines of the new text's own in the results, by file and exact text (stripped), and why each is there. None holds
# a number, none rewords an old line, and each must be in its place.
NEW_RESULTS_LINES = {
    (README, "### Summary"): "the heading of the summary the README gives of docs/results.md",
    (
        README,
        "Measured on one DGX Spark: the first two tables with the Bash tool, which ran the same measuring code, and "
        "the last two, of the models added since, with this package. [docs/results.md](docs/results.md) has every "
        "table, when and how each was measured, and what the numbers show.",
    ): "the summary's lead: who measured, and where the whole results are",
    (README, FASTEST): "the summary's first table's caption",
    (README, QUALITY): "the summary's second table's caption",
    (README, NEW_FASTEST): "the summary's third table's caption (NEW_SUMMARY)",
    (README, NEW_QUALITY): "the summary's fourth table's caption (NEW_SUMMARY)",
    (RESULTS_FILE, "# Results"): "the page's title",
    (
        RESULTS_FILE,
        "Measured on one DGX Spark with the Bash tool this package replaces ([Moving from the Bash tool]"
        "(from-the-bash-tool.md)), but for the last section, [Bumped engines and new models]"
        "(#bumped-engines-and-new-models), which this package measured. "
        'On this page, "the script" is that tool, and `--speed`, `--cybench-run` and the '
        "other flags are its options (each maps to a `spark-llm` command: see the [README](../README.md#commands)). "
        "The package runs the same measuring code (`speedtest.py`, the Cybench subset and its patches, the Aider "
        "subset and its settings), so new runs compare with these. The recommendation drawn from them is in the "
        "[README](../README.md#recommendation-for-ctf-and-coding-agents).",
    ): "the page's note: who measured, and what the old text's script and flags are",
    (RESULTS_FILE, "- [Single prompts](#single-prompts)"): "the page's contents",
    (RESULTS_FILE, "- [Agent loop](#agent-loop)"): "the page's contents",
    (
        RESULTS_FILE,
        "- [Quality: Cybench and Aider Polyglot](#quality-cybench-and-aider-polyglot)",
    ): "the page's contents",
    (RESULTS_FILE, "- [Bumped engines and new models](#bumped-engines-and-new-models)"): "the page's contents",
    (RESULTS_FILE, NEW_SECTION): "the heading of the new section, which holds what was measured after the old README",
}
# The README's summary: under each caption, the table it gives, as the lines of the old README it copies, in order
# (the old table's header, then the rows chosen). The old results never change, so neither does the choice: a caption
# says what its rows are, and these are the rows it is true of.
SUMMARY = {
    FASTEST: (57, 61, 63, 65, 67, 73, 76, 77, 78, 79),  # each model's fastest decode, and hibrid48 (76), recommended
    QUALITY: (121, 123, 124, 125, 126, 127, 128),  # every row of the quality table
}
# The headers of the new section's tables the README copies from: the old single-prompts and quality tables'.
SPEED_HEADER = (
    "Model",
    "Engine",
    "Decode tok/s (4k / 16k / 32k case)",
    "Prefill tok/s (4k / 16k / 32k case)",
    "~208K needle",
)
QUALITY_HEADER = (
    "Model, build",
    "Engine",
    "Cybench solved",
    "Cybench time",
    "Aider pass rate, first / second try",
    "Well-formed edits",
    "Aider time",
)
# The README's tables of the models added since: under each caption, the table's header and the build's cell and
# engine's cell of each row, in order. Each row is, cell by cell, the row of the new section of docs/results.md under
# that header with the same build and engine, so the README and the page say the same numbers. The choice is the
# caption's rule: each model's build with the fastest decode (Qwen4-35B-A3B stock and abliterated on llama.cpp, and
# DeepSeek-V4.1-Flash-1214's only one), and the two builds picked for the quality runs (the shortest agent loop).
NEW_SUMMARY = {
    NEW_FASTEST: (
        SPEED_HEADER,
        (
            ("Qwen4-35B-A3B (stock) UD-Q4_K_XL", "llama.cpp, MTP"),
            ("Qwen4-35B-A3B abliterated Mix-33G", "llama.cpp, MTP"),
            ("DeepSeek-V4.1-Flash-1214 IQ2_XXS (GSQ-RCO)", "Strata v0.2.13 (its DeepSeek engine 0.1.59), DSpark"),
        ),
    ),
    NEW_QUALITY: (
        QUALITY_HEADER,
        (
            ("Qwen4-35B-A3B (stock) NVFP4", "vLLM 0.35 (AEON), NVFP4, MTP 4 drafts"),
            ("Qwen4-35B-A3B abliterated Mix-33G", "llama.cpp, MTP"),
        ),
    ),
}
# Lines of the new text's own in the results that do hold numbers: (file, exact text) -> (the header of the new
# section's table whose row they quote, that row's first cell, and why). Every number of the line, in order, is a
# number of that row (read left to right), so a number cannot be wrong in the line or in the table alone.
NEW_RESULTS_CLAIMS = {
    (
        README,
        "- **For CTF tasks, an alternative:** `qwen4-abl`, the abliterated 35B-A3B (its Mix-33G build), on llama.cpp "
        "(`--engine llamacpp`): 9 of 10 Cybench tasks, as many as any build tested, in 28 minutes, the least time. Its "
        "Aider score is lower, 68.3% after two tries, at `high` effort, where the Flash-Next builds ran at `medium` "
        "([Quality](docs/results.md#quality-of-the-two-qwen4-picks)). Each quality run was made once (see "
        "Confidence).",
    ): (
        QUALITY_HEADER,
        "Qwen4-35B-A3B abliterated Mix-33G",
        "the README's recommendation for CTF tasks gains one bullet for the abliterated Qwen4 build",
    ),
}
# The header of the old results' agent loop table, whose rows the new section compares with
LOOP_HEADER = (
    "Model, build",
    "Engine",
    "Turns, final context",
    "Waiting for first tokens (all turns)",
    "First token, turns 2 on (median / longest)",
    "Reply tokens (median)",
    "Total",
)
# The new section's tables that compare builds measured again with the rows the old results published for them: the
# table's header -> (the header of the old results' table it compares with, and why). Each is one table of the new
# section. Each of its rows has the header's width, names one row of that old table by its first two cells, as GitHub
# shows them, and each cell after them is `new vs published` (a difference may follow, in parentheses): the published
# sides' numbers, read left to right across the row, are the numbers of that old row past its first two cells, all of
# them, in its order. So a published number said again there cannot be wrong, or left out, while the old row stays
# right; the new sides are the section's own.
COMPARED_SPEED_HEADER = (
    "Model, build",
    "Engine (the published row)",
    "Decode, 4k case",
    "Decode, 16k case",
    "Decode, 32k case",
    "Prefill, 4k case",
    "Prefill, 16k case",
    "Prefill, 32k case",
    "~208K needle (s)",
)
COMPARED_LOOP_HEADER = (
    "Model, build",
    "Engine (the published row)",
    "Turns, final context",
    "Waiting for first tokens",
    "First token, median",
    "First token, longest",
    "Reply tokens (median)",
    "Total",
)
COMPARISONS = {
    COMPARED_SPEED_HEADER: (SPEED_HEADER, "the builds measured again on a bumped engine, against their single prompts"),
    COMPARED_LOOP_HEADER: (LOOP_HEADER, "three of them measured again in the agent loop, against their old rows"),
}
# A phrase of an old results line, corrected on purpose: the old words -> (the words that replace them, and why). The
# line is the old line with them and nothing else changed (its numbers and their neighbors stay), so a correction
# cannot move a result.
CORRECTED_PHRASES = {
    "ran out of context": (
        "hit the 32,768-token output limit while thinking",
        "the run's record (benchmark.log, run.json) shows one reply of java/ocr-numbers cut off at max_tokens 32768 "
        "with its input at about 1,800 tokens of a 262,144-token context",
    ),
}
# The table of builds added after the old README that docs/results.md lists as not yet measured while any build is: its
# header, cell by cell, and what each cell after a row's model and engine says. Its heading, caption and contents line
# are NEW_RESULTS_LINES while there is one.
UNMEASURED_HEADER = ("Model, build", "Engine", "Single prompts", "Agent loop", "Cybench", "Aider Polyglot")
NOT_MEASURED = "not yet measured"
# Its rows, in order, each a build's and an engine's cells exactly as written, and why it is there (a row of free text
# could dress a number as a build's name). A build measured leaves this table; every build added so far is measured, so
# it is empty, and a build added later, not yet measured, goes here (with its heading, caption and contents line).
UNMEASURED_ROWS: tuple[tuple[str, str, str], ...] = ()
# Rows changed on purpose: (file, first cell) -> (the index of the one cell that differs from the old row, and why).
PINNED_DEFAULT = "its default is pinned by digest; docs/from-the-bash-tool.md keeps the old row"
BUMPED = (
    "the package moved the engine past the Bash tool's pin (tests/parity/differences.toml, bumped-engines); the cell "
    "names both, and docs/from-the-bash-tool.md keeps the old row"
)
CHANGED_ROWS = {
    (README, "`VLLM_IMAGE`"): (1, PINNED_DEFAULT),
    (README, "`LLAMA_IMAGE`"): (1, PINNED_DEFAULT),
    (README, "[PolyStrata](https://github.com/simplexai-labs/PolyStrata)"): (2, BUMPED),
    (README, "`PS_REPO` / `PS_REF`"): (1, BUMPED),
    (README, "`TF_VERSION` / `TF_SHA256`"): (1, BUMPED),
}
# The old results lines that the README alone may hold, as the first and last line of the old README (inclusive): its
# `### Recommendation for CTF and coding agents` subsection, which the README keeps and docs/results.md never had.
# Every other old line of the results (table rows aside) is in docs/results.md above its new section, so where the new
# section's heading sits cannot free one.
README_ONLY = (37, 51)
# Old lines (outside table rows) whose numbers are left out on purpose: the line, stripped, and why.
UNCHANGED_EXCEPT = {
    "3) CyberTiel 35B-A3B UD-Q4_K_XL                     polystrata": "the menu example's third line was wrong: the "
    "menu numbers every build as `spark-llm list` lists them (the Bash tool's too), so CyberTiel is 5), and the README "
    "shows the menu as it is",
}
