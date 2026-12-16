"""shell tool — run bounded shell commands for builds and checks."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from langchain_core.tools import tool

WORKSPACE = Path(os.getenv("WORKSPACE_DIR", "./workspace")).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)

_BLOCK = (
    "rm -rf /", "mkfs", "dd if=", ":(){", "shutdown", "reboot",
    "sudo ", "chmod 777 /", "> /dev/",
)


@tool
def shell(command: str, timeout_sec: int = 60) -> str:
    """
    Run a shell command inside the project workspace (cwd = workspace/).

    Use for: npm/pip install, build, run tests, checking versions.
    Prefer file_io for pure file read/write. Do not use for interactive programs.

    Args:
        command: Shell command string
        timeout_sec: Max seconds (default 60, max 180)
    """
    cmd = (command or "").strip()
    if not cmd:
        return "Error: empty command"
    low = cmd.lower()
    for b in _BLOCK:
        if b in low:
            return f"Blocked dangerous pattern: {b!r}"

    timeout_sec = max(1, min(int(timeout_sec), 180))
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env={**os.environ, "PWD": str(WORKSPACE)},
        )
        out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        out = out.strip() or "(no output)"
        if len(out) > 12000:
            out = out[:12000] + "\n...[truncated]"
        return f"exit={proc.returncode}\n{out}"
    except subprocess.TimeoutExpired:
        return f"Error: command timed out after {timeout_sec}s"
    except Exception as e:
        return f"shell error: {type(e).__name__}: {e}"
