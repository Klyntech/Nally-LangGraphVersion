"""Offline unit tests for tools (temp workspace, no network/LLM)."""

import os
import tempfile

os.environ["WORKSPACE_DIR"] = tempfile.mkdtemp(prefix="nally_test_ws_")

from agent.tools import file_io, scaffold, shell  # noqa: E402
from agent.workspace import get_workspace  # noqa: E402


def test_file_write_read_list():
    assert "Successfully wrote" in file_io.invoke(
        {"action": "write", "path": "x/y.txt", "content": "abc"})
    assert file_io.invoke({"action": "read", "path": "x/y.txt"}) == "abc"
    assert "y.txt" in file_io.invoke({"action": "list", "path": "x"})


def test_traversal_blocked():
    out = file_io.invoke({"action": "read", "path": "../secret.txt"})
    assert "escapes" in out


def test_sibling_prefix_blocked():
    ws = get_workspace()
    out = file_io.invoke({"action": "read", "path": f"../{ws.name}_evil/x.txt"})
    assert "escapes" in out


def test_html_allowed():
    out = file_io.invoke({"action": "write", "path": "p/index.html", "content": "<h1/>"})
    assert "Successfully" in out


def test_shell_echo_and_block():
    assert "probe-ok" in shell.invoke({"command": "echo probe-ok"})
    assert "Blocked" in shell.invoke({"command": "rm -rf /"})


def test_shell_strips_secrets(monkeypatch):
    monkeypatch.setenv("UNIT_FAKE_API_KEY", "must-not-leak-9f3")
    out = shell.invoke({"command": "echo V=$env:UNIT_FAKE_API_KEY"})
    assert "must-not-leak-9f3" not in out


def test_scaffold():
    lst = scaffold.invoke({"action": "list"})
    assert "landing" in lst and "flask_app" in lst
    out = scaffold.invoke({"action": "apply", "template": "landing", "dest": "unit-landing"})
    assert "Scaffolded" in out
    assert (get_workspace() / "unit-landing/index.html").exists()
    again = scaffold.invoke({"action": "apply", "template": "landing", "dest": "unit-landing"})
    assert "identical, skipped" in again
    # Different content at a target path -> collision refusal.
    file_io.invoke({"action": "write", "path": "unit-landing/index.html", "content": "customised"})
    clash = scaffold.invoke({"action": "apply", "template": "landing", "dest": "unit-landing"})
    assert "refusing to overwrite" in clash
    # A dest with only .git/ inside (executor ran `git init` first) must scaffold fine.
    (get_workspace() / "git-first/.git").mkdir(parents=True, exist_ok=True)
    ok = scaffold.invoke({"action": "apply", "template": "landing", "dest": "git-first"})
    assert "Scaffolded" in ok and (get_workspace() / "git-first/index.html").exists()
