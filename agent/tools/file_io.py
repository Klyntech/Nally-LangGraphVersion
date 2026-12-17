"""file_io tool – read / write / list / delete files (sandboxed)."""

from typing import Literal, Optional

from langchain_core.tools import tool

from agent.workspace import safe_path
from config import ALLOWED_FILE_EXTENSIONS, MAX_FILE_SIZE_MB


@tool
def file_io(
    action: Literal["read", "write", "list", "delete"],
    path: str = ".",
    content: Optional[str] = None,
) -> str:
    """
    Read, write, list, or delete text files in the project workspace.

    Use when the task is about file *contents* themselves: creating or editing
    source files (code, HTML/CSS/JS, config, docs), reading a file to inspect
    it, listing what exists, or removing one file.
    Do NOT use to run programs (installs, builds, tests) — that is `shell`.
    Do NOT use for anything outside the workspace — paths are relative to it.

    Args:
        action: "read" | "write" | "list" | "delete"
        path: Relative path inside the workspace (default ".")
        content: Full file content (required for "write"; replaces the file)
    """
    try:
        target = safe_path(path)

        if action == "list":
            if not target.exists():
                return f"Path does not exist: {path}"
            if target.is_file():
                return f"{path} is a file"
            lines = []
            for item in sorted(target.iterdir()):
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
            # Extensionless files (Dockerfile, Makefile, ...) are allowed;
            # a *present* suffix must be on the allowlist.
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
