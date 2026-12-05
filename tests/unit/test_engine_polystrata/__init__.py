"""The PolyStrata engine (spark-llm.sh polystrata: PS_* 55-70, ps_kind 311, ps_install 313-333, ps_build_poly 335-351,
first_gguf to missing_shards 354-362, ps_py to ps_projection 365-379, ps_strata_install 381-413, ps_set_name and
ps_engine_env 416-421, ps_strata_json 436-479, ps_engine_version 481-488, ps_strata_config, ps_config and
ps_poly_config 490-522, ps_start 524-542, PS_MARK 784, missing_for 1310-1321, check_options 1359-1363, wait_ready 1429,
stop_all 1474, write_active 1580-1584, status 1635; engine map 1.1), driven with the builds the real model files
declare and checked against the oracle's own functions on the same tree.

Split by concern: test_install.py (missing files, the install of both programs, the pack stamp), test_start.py (the
settings check, the dry run, the run configs, the launch and a whole start), test_state.py (liveness, stop, status,
the run configuration and the declarations); helpers.py holds the machine and the oracle's stand-ins they share.
"""
