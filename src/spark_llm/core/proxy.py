"""The key proxy: auth-proxy.py in front of a server that has no usable key option of its own (veloGB10 has none;
SGLang takes its key only on its command line). The server listens on 127.0.0.1 at its own port, and the proxy
serves BIND:PORT, reads the key from the key file (never from an argv) and answers 401 without it on every route but
GET /health. It is a native process of its own, started and stopped as spark-llm.sh does (kp_start, native_stop)."""

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

from spark_llm.core.allowlists import native_env
from spark_llm.core.context import Ctx
from spark_llm.core.engine import Identity
from spark_llm.core.pythons import system_path
from spark_llm.core.serving import show_log_tail
from spark_llm.errors import EngineExited, SparkLlmError
from spark_llm.ports import has_content

# The package's byte copy of the oracle's auth-proxy.py. It keeps its name: the marker below is a piece of its
# command line, and both tools find each other's proxies by it.
SCRIPT = Path(__file__).parent / "data" / "auth-proxy.py"


class KeyProxySidecar:
    """One engine's key proxy: its PID file `pid_name` in the state folder, its log `log_name` in logs/, and the
    server it guards on 127.0.0.1:`upstream_port` (the text of VG_PORT or SG_PORT, used as given, as the oracle
    passes "$3"). The engine ties the two together: either one gone, both stopped (spark-llm.sh 1432-1444)."""

    MARKER: ClassVar[str] = "auth-proxy.py --listen"  # VG_PROXY_MARK
    LOG_TAIL: ClassVar[int] = 20  # tail -20 of its log when it is gone

    def __init__(self, ctx: Ctx, *, pid_name: str, log_name: str, upstream_port: int | str) -> None:
        self._ctx = ctx
        self.pid_file = ctx.paths.home / pid_name
        self.log = ctx.paths.logs / log_name
        self._upstream_port = str(upstream_port)

    def script(self) -> Path:
        """auth-proxy.py, the file the proxy runs (spark-llm.sh vg_proxy)."""
        return SCRIPT

    def missing(self) -> list[str]:
        """missing_for's item for the proxy (velogb10 1335, sglang 1352: the same line): `auth-proxy.py (beside this
        script: <path>)` unless the script is there with something in it (`[ -s ]`)."""
        script = self.script()
        return [] if has_content(self._ctx.files, script) else [f"auth-proxy.py (beside this script: {script})"]

    def identity(self, label: str) -> Identity:
        """The proxy as a native process of its engine: its PID file, the marker its command line holds
        (VG_PROXY_MARK) and `label`, the name native_stop and native_status say (`veloGB10's key proxy`)."""
        return Identity(self.pid_file, self.MARKER, label)

    def sha256(self) -> str:
        """The SHA-256 of the script, as the run config records it (proxy_sha256)."""
        return hashlib.sha256(self._ctx.files.read_bytes(SCRIPT)).hexdigest()

    def start(self) -> None:
        """kp_start: `python3 -I -u <script> --listen BIND:PORT --upstream http://127.0.0.1:<port> --key-file
        <key file>`, detached, in the native servers' environment (scrub_env). Its python3 is the Bash script's: the
        first on PATH outside the package's own environment (core.pythons), so PATH here leaves that folder out. -I
        keeps the caller's PYTHON* variables and the current folder out of it, -u keeps its log unbuffered."""
        settings, path = self._ctx.settings, system_path(self._ctx)
        argv = [
            "python3", "-I", "-u", str(SCRIPT),
            "--listen", f"{settings.bind}:{settings.port}",
            "--upstream", f"http://127.0.0.1:{self._upstream_port}",
            "--key-file", str(self._ctx.paths.key_file),
        ]  # fmt: skip
        env = native_env(settings.env, **({} if path is None else {"PATH": path}))
        self._ctx.procs.launch(argv, cwd=None, env=env, pid_file=self.pid_file, log=self.log)

    def alive(self) -> bool:
        """native_alive: the PID file names a running process whose command line holds the marker."""
        return self._ctx.procs.pid_of(self.pid_file, self.MARKER) is not None

    def stop(self, label: str) -> None:
        """native_stop, its messages naming `label` (`veloGB10's key proxy`, `SGLang's key proxy`)."""
        self._ctx.procs.stop(self.pid_file, label, self.MARKER)

    def check_alive(self, cleanup: Callable[[], None]) -> None:
        """wait_ready's check of the proxy (spark-llm.sh 1434, 1443-1444): it runs, else EngineExited(`auth-proxy.py
        exited`), whose tail is the last 20 lines of its log and whose `cleanup` is the engine's: either half gone,
        both are stopped (engine map S1, S2). It shows and stops nothing itself."""
        if not self.alive():
            raise EngineExited("auth-proxy.py exited", lambda: self.show_log_tail(self.LOG_TAIL), cleanup)

    def show_log_tail(self, lines: int) -> None:
        """`tail -<lines>` of the proxy's log, printed by tail itself (serving.show_log_tail): what the oracle shows
        when the proxy is gone (spark-llm.sh 1434, 1444)."""
        show_log_tail(self._ctx, self.log, lines)

    def ensure_port_free(self, port: int | str, what: str) -> None:
        """port_free_or_die: wait up to 10 s for `port` (`what` it is) to be free before a start; else fail."""
        waited = 0
        while self._ctx.procs.port_listening(str(port)):
            if waited >= 10:
                raise SparkLlmError(f"port {port} ({what}) is in use by another program (ss -ltnp)")
            self._ctx.clock.sleep(1)
            waited += 1
