#!/usr/bin/env python3
"""Ollamaps V3 compatibility entrypoint (supports `python app.py --gui` and all V2 CLI commands)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ollamaps_v3.main import main  # noqa: E402

if __name__ == "__main__":
    main()
