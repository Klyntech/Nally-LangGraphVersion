"""shell tool — run bounded shell commands for builds and checks.

Flaws killed vs the previous version:
- Secrets leaked into the sandbox: the child env inherited every *_API_KEY /
  *_TOKEN the process had. Stripped now (the model must never be able to
  `echo $WEKOYA_API_KEY`).
- Windows: commands ran under cmd.exe, where `ls`/`pwd` don't exist — the
  model kept emitting Unix commands and failing. On win32 we run PowerShell,
  which understands both the Unix-style aliases and native cmdlets.
"""

from __future__ import annotations

import os
import subprocess

from langchain_core.tools import tool

from agent.workspace import get_workspace

_BLOCK = (
    "rm -rf /", "rm -rf .", "mkfs", "dd if=", ":(){", "shutdown", "reboot",
    "sudo ", "chmod 777 /", "> /dev/", "diskpart", "format c:",
    "remove-item -recurse -force", "rd /s /q c:",
)

_SECRET_MARKERS = ("API_KEY", "APIKEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")


def _safe_env() -> dict[str, str]:
    env = {}
    for k, v in os.environ.items():
        if any(m in k.upper() for m in _SECRET_MARKERS):
            continue
        env[k] = v
    env["PWD"] = str(get_workspace())
    return env


@tool
def shell(command: str, timeout_sec: int = 60) -> str:
    """
    Run a shell command in the workspace and return its output + exit code.

    Use when something must be *executed*: install dependencies, run a build
    or test suite, start/check a server process briefly, inspect tool
    versions, or generate/move files with a program.
    Do NOT use for reading or writing file contents yourself — that is
    `file_io` (faster, exact, and sandboxed). Long-running/interactive
    programs are not supported; keep commands self-terminating.

    Args:
        command: Command string, executed with the workspace as cwd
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
        if os.name == "nt":
            argv = ["powershell", "-NoProfile", "-Command", cmd]
        else:
            argv = cmd  # /bin/sh via shell=True on POSIX
        proc = subprocess.run(
            argv,
            shell=(os.name != "nt"),
            cwd=str(get_workspace()),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=_safe_env(),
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
