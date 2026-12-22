"""The Spark tier's fixtures and order. tests/conftest.py marks every test here `spark` and skips it unless
SPARK_LLM_SPARK_TESTS=1; pyproject's addopts deselects the marker, so `pytest -m spark tests/spark` selects them.

One session (`spark`) for the whole run: it refuses to begin while anything is serving, takes the baseline, watches
every command line for the key, and stops what it started when the run ends. The tests run build by build (each
build's install, start, status, exposure, key checks and stop together, in registry order), then one loopback start per
key mechanism, then the checks over the whole run (session.order_key)."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.spark import session
from tests.spark.session import Served, SettingError, Spark, Target

SETTINGS = session.tier_settings()
TARGETS = session.targets(SETTINGS.builds)
HERE = Path(__file__).parent


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Put this tier's tests in session.order_key's order, in the places they already hold among all items."""
    here = [index for index, item in enumerate(items) if item.path.is_relative_to(HERE)]
    index_of = session.builds_index(TARGETS)

    def key(item: pytest.Item) -> tuple[int, int, int]:
        callspec = getattr(item, "callspec", None)
        target = callspec.params.get("target") if callspec is not None else None
        if callspec is not None and "mechanism" in callspec.params:
            build: int | None = session.MECHANISMS.index(callspec.params["mechanism"])
        else:
            build = index_of[target.id] if isinstance(target, Target) else None
        try:
            return session.order_key(getattr(item, "originalname", item.name), build)
        except SettingError as error:
            raise pytest.UsageError(str(error)) from None

    ordered = sorted((items[index] for index in here), key=key)
    for index, item in zip(here, ordered, strict=True):
        items[index] = item


@pytest.fixture(scope="session")
def spark() -> Iterator[Spark]:
    tier = Spark(SETTINGS)
    try:
        tier.begin()
    except SettingError as error:
        pytest.fail(session.reported(error), pytrace=False)
    try:
        yield tier
    finally:
        tier.end()


@pytest.fixture
def served(spark: Spark, target: Target) -> Served:
    """`target` serving (started once, for all of its tests); a failed start fails each test that needs it."""
    served = spark.serve(target)
    if not served.up:
        pytest.fail(f"the start of {target.id} failed:\n{served.start}", pytrace=False)
    return served
