"""tools/readme_numbers/: the results of the README at the commit tests/oracle/ORACLE_COMMIT names (the Bash tool's
last README, with the owner's measured results) are in the checkout's README and docs/results.md line for line, in
their order, their tables whole in docs/results.md and the README's summary the rows the tool pins under each caption;
every table row of it is a row of the README or docs/, cell by cell, and no row elsewhere that names what an old row
names differs from it; and every sentence of it that holds numbers is on one line with each number's neighbors. Prose
may point a link inside the repository elsewhere once its text moves; a row keeps its links as they were.

Split by what the tool checks, as tools/readme_numbers/ is: test_cli.py runs it as a program on small checkouts (rows
and numbers elsewhere, the old README at ORACLE_COMMIT); test_old_results.py, test_new_section.py and test_elsewhere.py
call its checks in this process on small old READMEs; test_real_docs.py runs it on the real README and docs/ and on
copies of them edited as the reviews' probes edit them. helpers.py holds what they share, conftest.py the `tool`
fixture."""
