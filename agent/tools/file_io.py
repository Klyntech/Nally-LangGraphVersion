"""file_io tool – read / write / list files (sandboxed)."""

import os
from pathlib import Path
from typing import Literal, Optional

from langchain_core.tools import tool

from config import ALLOWED_FILE_EXTENSIONS, MAX_FILE_SIZE_MB

# Workspace root (relative to project)
WORKSPACE = Path(os.getenv("WORKSPACE_DIR", "./workspace")).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)


def _safe_path(path: str) -> Path:
    """Resolve path and ensure it stays inside the workspace."""
    target = (WORKSPACE / path).resolve()
    if not str(target).startswith(str(WORKSPACE)):
        raise ValueError("Path escapes the allowed workspace.")
    return target


@tool
def file_io(
    action: Literal["read", "write", "list", "delete"],
    path: str = ".",
    content: Optional[str] = None,
) -> str:
    """
    Perform file operations inside a sandboxed workspace.

    Actions:
    - read: Read a text file
    - write: Write / overwrite a text file (provide content)
    - list: List files and directories at the given path
    - delete: Delete a file

    Args:
        action: One of "read", "write", "list", "delete"
        path: Relative path inside the workspace (default: ".")
        content: Content to write (required for "write")
    """
    try:
        target = _safe_path(path)

        if action == "list":
            if not target.exists():
                return f"Path does not exist: {path}"
            if target.is_file():
                return f"{path} is a file"
            items = sorted(target.iterdir())
            lines = []
            for item in items:
                kind = "DIR " if item.is_dir() else "FILE"
                lines.append(f"{kind}  {item.name}")
            return "\n".join(lines) or "(empty directory)"

        if action == "read":
            if not target.exists():
                return f"File not found: {path}"
            if not target.is_file():
                return f"Not a file: {path}"
            size_mb = target.stat().st_size / (1024 * 1024)
            if size_mb > MAX_FILE_SIZE_MB:
                return f"File too large ({size_mb:.1f} MB > {MAX_FILE_SIZE_MB} MB)"
            return target.read_text(encoding="utf-8", errors="replace")

        if action == "write":
            if content is None:
                return "Error: 'content' is required for write action"
            suffix = target.suffix.lower()
            if suffix and suffix not in ALLOWED_FILE_EXTENSIONS:
                return f"Extension '{suffix}' not allowed. Allowed: {sorted(ALLOWED_FILE_EXTENSIONS)}"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"Successfully wrote {len(content)} characters to {path}"

        if action == "delete":
            if not target.exists():
                return f"File not found: {path}"
            if target.is_dir():
                return "Cannot delete directories with this tool"
            target.unlink()
            return f"Deleted {path}"

        return f"Unknown action: {action}"

    except Exception as e:
        return f"file_io error: {type(e).__name__}: {e}"
