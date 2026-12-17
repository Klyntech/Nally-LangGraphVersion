"""Single source of truth for the sandbox workspace (used by all file/shell tools).

Fixes two flaws in the old per-module constants:
- file_io and shell each resolved WORKSPACE at import time; if the env changed
  (or tools were used from a different cwd), they could silently disagree.
- file_io's ``startswith`` check let a sibling like ``workspace_evil/`` pass
  as "inside" ``workspace/`` (prefix bug). ``is_relative_to`` is exact.
"""

from __future__ import annotations

import os
from pathlib import Path


def get_workspace() -> Path:
    """Resolved workspace root (created on demand). Read at call time."""
    ws = Path(os.getenv("WORKSPACE_DIR", "./workspace")).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def safe_path(path: str) -> Path:
    """Resolve ``path`` inside the workspace or raise ValueError."""
    ws = get_workspace()
    target = (ws / (path or ".")).resolve()
    if not target.is_relative_to(ws):
        raise ValueError("Path escapes the allowed workspace.")
    return target
