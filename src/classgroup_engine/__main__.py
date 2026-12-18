"""Module entrypoint for `python -m classgroup_engine`."""

import sys

from classgroup_engine.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
