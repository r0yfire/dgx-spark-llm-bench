"""The real adapters against local stand-ins: a temporary file tree, dummy processes, a local HTTP server, and bash
itself where the oracle's own mechanism is the reference.

Tests that need Linux (/proc, setsid, pgrep, ss) skip elsewhere. Every dummy process carries a fresh uuid marker in its
argv; afterwards the processes holding that marker, found by reading /proc, are killed, and nothing else is signaled.
"""

import os
import shutil
import sys
import time
from collections.abc import Callable

import pytest

from spark_llm.environment import Environment
from tests.unit.test_allowlists import ORACLE_SCRIPT

LINUX = pytest.mark.skipif(sys.platform != "linux", reason="needs Linux: /proc, setsid, pgrep and ss")
PYTHON = sys.executable
BASH = shutil.which("bash") or "/bin/bash"
ORACLE_DIR = ORACLE_SCRIPT.parent  # tests/oracle/: the oracle's scripts (a folder any subprocess may run in)
PATH_ONLY = Environment({"PATH": os.environ["PATH"]})


def wait_for(condition: Callable[[], bool], seconds: float = 10.0) -> bool:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True
