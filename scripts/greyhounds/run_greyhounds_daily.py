"""Launcher do pipeline diario de greyhounds. Delega para src.greyhounds.run_daily.main()."""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.append(str(project_root))

from src.greyhounds.run_daily import main

if __name__ == "__main__":
    main()
