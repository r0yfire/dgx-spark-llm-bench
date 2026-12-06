"""The Spark tier: tests that need the real DGX Spark (design, Verification on the Spark), skipped unless
SPARK_LLM_SPARK_TESTS=1. They start and stop every build on the machine, so they run only with the owner's OK and with
nothing serving; the gate never selects them (pyproject's addopts leaves out the `spark` marker)."""
