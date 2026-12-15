"""Import quack.cache using the submitter's path, then undo the bootstrap environment.

The forkserver is shared by unrelated pools. Their children must be able to
start ordinary Python subprocesses with the original import environment.
"""

import json
import os
from pathlib import Path

if saved := os.environ.pop("_QUACK_SIDECAR_PATHS", None):
    paths = json.loads(saved)
    for key in ("PYTHONPATH", "PYTHONSAFEPATH"):
        if paths[key] is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = paths[key]

if ready := os.environ.pop("_QUACK_PRELOAD_READY", None):
    try:
        Path(ready).touch()
    except FileNotFoundError:
        pass  # The parent can exit during preload without ever submitting.
