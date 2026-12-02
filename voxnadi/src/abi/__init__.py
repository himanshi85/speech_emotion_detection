"""Audio Behaviour Intelligence research application."""
import os
from .common import root
_base = root()
for _key, _directory in (("MPLCONFIGDIR", ".cache/matplotlib"), ("NUMBA_CACHE_DIR", ".cache/numba"), ("HF_HOME", "data/models/huggingface")):
    os.environ.setdefault(_key, str(_base / _directory))
__version__ = "0.1.0"
