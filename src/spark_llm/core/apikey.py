"""The API key: made once (mode 600) in the state folder's `.api_key`, and read from there. It never goes on a command
line: servers get it from that file or from their environment, and the package's requests send it as a header."""

import contextlib
import re
import secrets

from spark_llm.core.context import Ctx
from spark_llm.errors import SparkLlmError
from spark_llm.ports import has_content

PREFIX = "sk-local-"
MODE = 0o600
# Bash's [[:space:]] in the C and UTF-8 locales: what api_key cuts the key at.
_WHITE_SPACE = re.compile(r"[ \t\n\v\f\r]")


class ApiKey:
    """The oracle's ensure_key and api_key (spark-llm.sh 203-208), and the key as a server's environment variable."""

    def __init__(self, ctx: Ctx) -> None:
        self._ctx = ctx

    def ensure(self) -> None:
        """Make the key file when it is missing or empty: `sk-local-` and 32 random hex digits, then a newline, in a
        file of mode 600 (`( umask 077; python3 -c ... > "$KEYFILE" )`). A file that holds anything is never touched.
        Under --dry-run a start never gets here, so getting here is a bug: SparkLlmError (`internal: ...`)."""
        if self._ctx.settings.dry_run:
            raise SparkLlmError("internal: ensure_key under --dry-run")
        files, key_file = self._ctx.files, self._ctx.paths.key_file
        files.mkdir(self._ctx.paths.home)
        if has_content(files, key_file):  # [ -s "$KEYFILE" ] (a folder too: it is left alone)
            return
        files.write_text(key_file, f"{PREFIX}{secrets.token_hex(16)}\n", mode=MODE)

    def read(self) -> str:
        """The key (api_key): made first when there is none, then the file's text up to its first white space."""
        self.ensure()
        return self._key_text()

    def _key_text(self) -> str:
        """The key file's text up to its first white space (api_key's cut). A file that is not UTF-8 text is refused in
        one line that names the file, never its bytes: bash reads any bytes, the package reads the key as text."""
        key_file = self._ctx.paths.key_file
        try:
            text = self._ctx.files.read_text(key_file)
        except UnicodeDecodeError:
            raise SparkLlmError(f"the API key file {key_file} is not UTF-8 text") from None
        return _WHITE_SPACE.split(text, maxsplit=1)[0]

    def check(self) -> None:
        """Refuse, in one line, a key file that is not UTF-8 text (as `_key_text` does), before a start stops or
        launches anything, in a dry run too: the start's later reads of the key (the launch's environment, the
        readiness check, the state check) would refuse it only once the old server is stopped and the new one is up.
        The file is only read: a missing or empty one is made by the start later; one that cannot be read (a folder
        at the name, no permission) is left to those later reads, as before."""
        files, key_file = self._ctx.files, self._ctx.paths.key_file
        if files.is_file(key_file):
            with contextlib.suppress(OSError):
                self._key_text()

    def existing(self) -> str | None:
        """The key when the key file holds one, else None: read, never made, in a dry run too (container_env checks its
        values against it before anything runs; a key made later is random, so no value written before holds it)."""
        files, key_file = self._ctx.files, self._ctx.paths.key_file
        if not files.is_file(key_file) or not has_content(files, key_file):
            return None
        return self._key_text() or None

    def env(self, name: str) -> dict[str, str]:
        """`{name: key}` for a server's environment; `{}` under --dry-run, where the key is never read (a launch
        reused as the dry-run preview shows the command without it, as vllm_start and vf_start do)."""
        if self._ctx.settings.dry_run:
            return {}
        return {name: self.read()}
