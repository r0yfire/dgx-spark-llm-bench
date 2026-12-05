"""The Strata engine (spark-llm.sh ST_* 80-86, st_shared to st_start 545-776, ST_MARK 784, missing_for 1322-1327,
the CTX check 1524-1527, wait_ready 1430, stop_all 1475, write_active 1585-1588, status 1635 and 1641; engine map 1.2),
driven with the builds the real model files declare and checked against the oracle's own functions on the same tree.

Split by concern: test_install.py (the disk need, missing files, the install with its pinned files, the engine
package and the pack), test_start.py (the CTX check, the dry run, the run config written at every start, the launch
and a whole start), test_state.py (liveness, stop, status, the run configuration and the declarations); helpers.py
holds the machine and the oracle's stand-ins they share.
"""
