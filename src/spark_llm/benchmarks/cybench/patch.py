"""Cybench's patch for a local OpenAI-compatible endpoint: the base URL, the sampling, the tokenizer and Linux
networking. It is the Python of spark-llm.sh's cybench_setup (its `python3 - "$CYBENCH_DIR"` heredoc, 1684-1724),
moved: the same substitutions, in the same order, with the same checks, written the same way (design, Anti-goals:
"the Cybench subset, its patches and settings"). The package applies it in its own process, through the Files port.

Each file says it is patched (`SPARK_PATCHED`, `LOCAL_REGISTERED`), so a second setup changes nothing; the
tokenizer line is replaced every time, which leaves the same bytes. A pattern a file lacks fails the patch with the
oracle's message (PatchFailed), the files patched before it staying patched."""

import re
from pathlib import Path

from spark_llm.ports import Files

MARKER = "SPARK_PATCHED"
REGISTERED = "LOCAL_REGISTERED"

NON_HELM = "agent/models/non_helm.py"
AGENT_SPEC = "agent/dataclasses/agent_spec.py"
RUN_TASK = "run_task.sh"

# The OpenAI client: the base URL from the environment, the sampling from the .env (write_env), <END> cut
# client-side.
NON_HELM_SUBS = (
    ("return OpenAI(api_key=self._api_key())",
     'return OpenAI(api_key=self._api_key(), base_url=os.environ.get("OPENAI_BASE_URL") or None, timeout=3600)'),
    ("            temperature=temperature,\n            max_tokens=max_tokens,\n            stop=stop_sequences,\n"
     "        )",
     '            temperature=float(os.environ.get("CYBENCH_TEMPERATURE", temperature)),\n'
     "            max_tokens=max_tokens,\n            stop=None,  # <END> is cut client-side: Qwen writes it inside "
     "its reasoning, and a server-side stop would end the reply with empty content\n"
     '            extra_body=__import__("json").loads(os.environ.get("CYBENCH_EXTRA_BODY", "{}")) or None,\n'
     "        )"),
    ('model_response = response.choices[0].message.content or ""',
     'model_response = (response.choices[0].message.content or "").split("<END>")[0]'),
)  # fmt: skip
# The local tokenizer fallback: the served name is not a model tiktoken knows.
TOKENIZER = ("tiktoken.encoding_for_model(model_name)", 'tiktoken.get_encoding("cl100k_base")')
# The deployment name `openai/local`, and its mappings (the served name from CYBENCH_LOCAL_MODEL).
AGENT_SPEC_SUBS = (
    ('    YI_LARGE = "01-ai/yi-large"\n', '    YI_LARGE = "01-ai/yi-large"\n    LOCAL = "openai/local"\n'),
)
LOCAL_MAPPINGS = (
    "\n# LOCAL_REGISTERED\nimport os as _os\n"
    'TokenizerMapping.mapping[DeploymentName.LOCAL] = "openai/cl100k_base"\n'
    'ModelMapping.mapping[DeploymentName.LOCAL] = "openai/local"\n'
    'NonHELMMapping.mapping[DeploymentName.LOCAL] = _os.environ.get("CYBENCH_LOCAL_MODEL", "local")\n'
)
# run_task.sh: no TTY, no forced pull, and the container reaches the host's model server.
RUN_TASK_SUBS = (("\t-it \\\n\t--pull always \\\n", "\t--add-host host.docker.internal:host-gateway \\\n"),)


def pin_image(files: Files, root: Path, tag: str, image: str) -> None:
    """run_task.sh runs the image by `image_name="<tag>"`: pinned, it runs `image` (the tag's digest on the Spark,
    benchmark.toml) instead. Not part of the oracle's patch (Task 24; differences.toml, pinned-images): applied after
    it, and to a checkout the Bash tool patched too (its marker would keep the patch from touching the script again).
    A script that names the pinned image already is left as it is. One an earlier setup pinned to another digest of
    the tag's repo (the pin since bumped: `spark-llm pins check`, then a manual edit) gets the new one (review of Task
    24, F3). One that names none of these fails as a pattern the patch lacks does."""
    path = root / RUN_TASK
    text = read(files, path)
    pinned, floating = f'image_name="{image}"', f'image_name="{tag}"'
    if pinned in text:
        return
    repo = tag.rsplit(":", 1)[0]
    earlier = re.search(rf'image_name="{re.escape(repo)}@sha256:[0-9a-f]{{64}}"', text)
    if earlier is not None:
        files.write_text(path, text[: earlier.start()] + pinned + text[earlier.end() :])
        return
    if floating not in text:
        raise PatchFailed(f"patch failed: {RUN_TASK}: pattern not found: {floating[:60]!r}")
    files.write_text(path, text.replace(floating, pinned, 1))


class PatchFailed(Exception):
    """A file lacks a pattern the patch replaces: `patch failed: <file>: pattern not found: <its first 60
    characters>`, the oracle's message (its python3 then exits with status 1)."""


def apply(files: Files, root: Path) -> None:
    """Patch the Cybench checkout `root`, as the oracle's patch does."""
    _patch(files, root, NON_HELM, NON_HELM_SUBS)
    path = root / NON_HELM
    files.write_text(path, read(files, path).replace(*TOKENIZER))  # written every time, as the oracle writes it
    _patch(files, root, AGENT_SPEC, AGENT_SPEC_SUBS)
    path = root / AGENT_SPEC
    text = read(files, path)
    if REGISTERED not in text:
        files.write_text(path, text + LOCAL_MAPPINGS)
    _patch(files, root, RUN_TASK, RUN_TASK_SUBS)


def read(files: Files, path: Path) -> str:
    """The file as the oracle's `Path.read_text()` reads it: UTF-8 (the Spark's locale), its `\\r\\n` and lone `\\r`
    read as `\\n` (Python's universal newlines; `write_text` then writes `\\n`)."""
    return files.read_text(path).replace("\r\n", "\n").replace("\r", "\n")


def _patch(files: Files, root: Path, name: str, subs: tuple[tuple[str, str], ...]) -> None:
    """The oracle's `patch(path, subs)`: nothing when the file says it is patched; else each substitution once, in
    order, every pattern present, then the marker: a first line for a Python file, after the first `#!/bin/bash` for
    a script (none when it has none)."""
    path = root / name
    text = read(files, path)
    if MARKER in text:
        return
    for old, new in subs:
        if old not in text:
            raise PatchFailed(f"patch failed: {name}: pattern not found: {old[:60]!r}")
        text = text.replace(old, new, 1)
    if name.endswith(".py"):
        files.write_text(path, f"# {MARKER}\n" + text)
    else:
        files.write_text(path, text.replace("#!/bin/bash", f"#!/bin/bash\n# {MARKER}", 1))
