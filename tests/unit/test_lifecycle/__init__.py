"""The Lifecycle: the shared start, install, stop, status and cleanup flows, in the oracle's order (spark-llm.sh
install_model 285-305, start_model 1521-1566, stop_all 1469-1483, status 1629-1645, cleanup 1827-1854).

The order tests run the oracle's own flow in bash with every step it calls replaced by one that records its name, and
the package's flow with spy engines and the shared steps replaced the same way: the two lists of steps must be the
same, for every build of the oracle and in both modes.

Split by concern: test_start.py, test_install.py, test_stop.py, test_status.py and test_cleanup.py; helpers.py holds
the recorders, the spy engines and the machines they share, conftest.py the `steps` fixture.
"""
