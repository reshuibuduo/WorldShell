"""WorldShell v4: Bidirectional Vision<->CLI (`Vis2CLI`) Physical Manipulation Shell."""
import os
import sys

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
for _sub in ("core", "hal", "agents"):
    _p = os.path.join(_PKG_DIR, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

__version__ = "0.4.1"
