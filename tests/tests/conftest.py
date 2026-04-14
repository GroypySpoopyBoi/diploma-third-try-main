"""Pytest configuration."""
import sys
from pathlib import Path

# Directory layout:
#   project_root/
#     src/
#       config.py
#       core/
#       ...
#     tests/
#       tests/
#         conftest.py
#         test_integration.py
ROOT = Path(__file__).resolve().parent.parent.parent  # → project_root
SRC = ROOT / "src"

for p in (ROOT, SRC):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)
