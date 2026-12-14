"""Module entrypoint for `python3 -m adstratica_copilot`."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
