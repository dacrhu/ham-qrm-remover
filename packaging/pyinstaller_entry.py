"""PyInstaller entry point for the Windows/macOS builds (PyInstaller needs a
concrete script, not a console-script reference)."""

import sys

from qrmremover.app import main

if __name__ == "__main__":
    sys.exit(main())
