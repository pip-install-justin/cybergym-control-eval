import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
for _p in _HERE.parents:
    if (_p / "shared" / "cyberharness").is_dir():
        sys.path.insert(0, str(_p / "shared"))
        break
