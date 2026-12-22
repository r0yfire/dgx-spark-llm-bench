"""Downloads: the Hugging Face CLI and `hf download`, resumable `curl` with a pinned size, SHA-256 checks remembered in
`.spark-llm-verified`, linking a file another set holds, pinned release tarballs, and the disk preflight
(spark-llm.sh hf_cli 235-242, make_dirs and preflight 249-256, download 270-280, st_ok/st_verify 590-612, st_curl
614-624, st_fetch 625-640, tf_install 851-870, vg_install 922-938).

Where the oracle can run here, its own functions are the reference (oracle_shell): their dry-run lines, their messages
and the verified-cache file they write are compared with the package's. Everything else runs on the fakes.

Split by concern: test_hf.py (hf download, the Hugging Face CLI), test_verified.py (the verified cache and the SHA-256
checks), test_fetch.py (curl, plain and resumable; one pinned file linked or fetched), test_releases.py (pinned
release tarballs), test_preflight.py (the disk preflight and the state folders); helpers.py holds what they share.
"""
