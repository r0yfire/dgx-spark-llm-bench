"""Shared pytest setup: tests marked `spark` run only when SPARK_LLM_SPARK_TESTS=1."""

import os

import pytest

pytest_plugins = ["pytester"]

SPARK_TESTS_ENV = "SPARK_LLM_SPARK_TESTS"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get(SPARK_TESTS_ENV) == "1":
        return
    skip = pytest.mark.skip(reason=f"needs the real Spark; set {SPARK_TESTS_ENV}=1 to run")
    for item in items:
        if item.get_closest_marker("spark") is not None:
            item.add_marker(skip)
