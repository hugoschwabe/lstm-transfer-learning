"""Path bootstrap: import this FIRST in every script/experiment.

Makes `doppler` (read-only library from ../doppler_test) and `curves`
(this lab) importable regardless of CWD.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_DOPPLER = _ROOT.parent / "doppler_test"

for p in (_ROOT, _DOPPLER):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
