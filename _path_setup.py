"""
_path_setup.py
==============
Import this at the very top of any service entry point to ensure the
project ROOT is on sys.path. This gives every service clean access to:

    from config import settings

One file. One import. No duplication.

Usage (first two lines of any service main.py or module):
    import _path_setup  # noqa: F401
    from config import settings
"""
import os
import sys

# Walk up from this file's directory until we find config.py at the root
_here = os.path.dirname(os.path.abspath(__file__))
_root = _here
for _ in range(5):  # max 5 levels up
    if os.path.exists(os.path.join(_root, "config.py")):
        break
    _root = os.path.dirname(_root)

if _root not in sys.path:
    sys.path.insert(0, _root)
