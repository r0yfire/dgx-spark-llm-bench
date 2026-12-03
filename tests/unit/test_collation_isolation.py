"""No test leaves the process collation changed: cli.main sets LC_COLLATE from the environment, and glob_sort_key (so
every Files.glob and iterdir) sorts by it. The two tests run in this order; the second starts where the session did."""

import locale

import pytest

SESSION_COLLATION = locale.setlocale(locale.LC_COLLATE)  # read at collection, before any test runs


def test_a_test_changes_the_collation() -> None:
    for name in ("en_US.UTF-8", "en_US.utf8", "C.UTF-8"):
        try:
            changed = locale.setlocale(locale.LC_COLLATE, name)
        except locale.Error:
            continue
        if changed != SESSION_COLLATION:
            return
    pytest.skip("no collation other than the session's is installed here")


def test_the_next_test_starts_with_the_session_collation() -> None:
    assert locale.setlocale(locale.LC_COLLATE) == SESSION_COLLATION
