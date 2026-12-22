"""`python -I tools/readme_numbers [--repo PATH] [--old FILE]`: run the guard (cli.main) and exit with its status."""

import os
import sys

if not __package__:
    # Run as a folder, Python puts the folder first on sys.path, even under -I. Take it off before anything is imported
    # from a path (os and sys are loaded already), so no file here can stand in for a standard module; then load the
    # folder as the package readme_numbers, whose modules import one another by relative imports.
    FOLDER = os.path.dirname(os.path.realpath(__file__))
    if sys.path and os.path.realpath(sys.path[0]) == FOLDER:
        del sys.path[0]
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "readme_numbers", os.path.join(FOLDER, "__init__.py"), submodule_search_locations=[FOLDER]
    )
    assert spec is not None and spec.loader is not None
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    sys.exit(package.main())

from .cli import main  # python -m readme_numbers, with tools/ on sys.path

sys.exit(main())
