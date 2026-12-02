"""Pytest configuration ensuring src/ and search_audit/ are importable in a fresh clone."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
AUDIT_DIR = ROOT / "search_audit"

for p in (str(SRC_DIR), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
