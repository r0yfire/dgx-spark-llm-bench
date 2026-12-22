"""The `tool` fixture: the tool's package, loaded in this process."""

from types import ModuleType

import pytest

from tests.unit.test_readme_numbers.helpers import load_tool


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    return load_tool()
