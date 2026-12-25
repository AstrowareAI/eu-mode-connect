"""Runs the EU Mode hook straight from a copy of this repository (the Claude Code plugin uses it): no install needed, Python 3.10 or later."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from astroware_eu_mode.hooks import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
