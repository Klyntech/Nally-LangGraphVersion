"""Nally eval harness — offline tool checks + live routing/latency cases.

Usage:
    python -m evals.run_eval              # offline only (no network/API cost)
    python -m evals.run_eval --live       # live LLM cases (tracker, trace, latency)
    python -m evals.run_eval --live --only build_site,web_search

Live grading (BFCL/Phoenix style, simplified to our 6 tools):
- routing accuracy: first tool used == expected first tool (1.0/0.0 per case)
- no-tool cases: pass only if NO tool was called
- file checks: expected workspace files must exist (and contain markers)
- latency: wall clock per case + node trace; reports mean/p50/p95

Results (live) are written to evals/results/results-<timestamp>.json.
Offline mode needs no .env and touches only a temp workspace.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

# Offline checks must not touch the real workspace or hit DB-backed tools.
_TMP_WS = tempfile.mkdtemp(prefix="nally_eval_ws_")
os.environ.setdefault("WORKSPACE_DIR", _TMP_WS)


def _ws() -> Path:
    from agent.workspace import get_workspace

    return get_workspace()


# --------------------------------------------------------------------- offline
def run_offline() -> list[dict]:
    from agent.tools import file_io, scaffold, shell

    checks: list[tuple[str, bool, str]] = []

    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        checks.append((name, ok, detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    def write_read():
        out = file_io.invoke({"action": "write", "path": "a/b.txt", "content": "hello-eval"})
        back = file_io.invoke({"action": "read", "path": "a/b.txt"})
        return ("Successfully" in out and back == "hello-eval"), f"write={out[:40]!r} read={back[:40]!r}"

    def traversal():
        out = file_io.invoke({"action": "read", "path": "../outside.txt"})
        return ("escapes" in out), out[:80]

    def sibling_prefix():
        ws = _ws()
        out = file_io.invoke({"action": "read", "path": f"../{ws.name}_evil/x.txt"})
        return ("escapes" in out), out[:80]

    def html_write():
        out = file_io.invoke({"action": "write", "path": "site/index.html", "content": "<h1>x</h1>"})
        return ("Successfully" in out), out[:80]

    def shell_echo():
        out = shell.invoke({"command": "echo eval-ok"})
        return ("eval-ok" in out and "exit=0" in out), out.replace("\n", " ")[:100]

    def shell_secret_stripped():
        os.environ["EVAL_FAKE_API_KEY"] = "should-not-leak"
        try:
            out = shell.invoke({"command": "echo VAL=$env:EVAL_FAKE_API_KEY"})
            return ("should-not-leak" not in out), out.replace("\n", " ")[:100]
        finally:
            os.environ.pop("EVAL_FAKE_API_KEY", None)

    def shell_blocked():
        out = shell.invoke({"command": "rm -rf /"})
        return ("Blocked" in out), out[:80]

    def scaffold_list_apply():
        lst = scaffold.invoke({"action": "list"})
        out = scaffold.invoke({"action": "apply", "template": "landing", "dest": "eval-landing"})
        ok = ("landing" in lst and "Scaffolded" in out and (_ws() / "eval-landing/index.html").exists())
        return ok, f"{lst[:40]}... / {out[:60]}"

    def scaffold_no_overwrite():
        file_io.invoke({"action": "write", "path": "eval-landing/index.html", "content": "customised"})
        out = scaffold.invoke({"action": "apply", "template": "landing", "dest": "eval-landing"})
        return ("refusing to overwrite" in out), out[:120]

    for name, fn in [
        ("file_io write+read", write_read),
        ("file_io traversal blocked", traversal),
        ("file_io sibling-prefix blocked", sibling_prefix),
        ("file_io html allowed", html_write),
        ("shell echo", shell_echo),
        ("shell strips secrets from env", shell_secret_stripped),
        ("shell blocks rm -rf /", shell_blocked),
        ("scaffold list+apply landing", scaffold_list_apply),
        ("scaffold refuses overwrite", scaffold_no_overwrite),
    ]:
        check(name, fn)

    return [{"name": n, "pass": ok, "detail": d} for n, ok, d in checks]


# ------------------------------------------------------------------------ live
LIVE_CASES = [
    {
        "id": "qa_no_tool",
        "prompt": "What is 17 + 25? Answer with just the number.",
        "expect_first_tool": None,
    },
    {
        "id": "file_write",
        "prompt": "Create a file called eval-note.txt in the workspace containing exactly: eval-ok-123",
        "expect_first_tool": "file_io",
        "expect_files": {"eval-note.txt": "eval-ok-123"},
    },
    {
        "id": "shell_echo",
        "prompt": "Run the command `echo eval-shell-ok` and tell me exactly what it output.",
        "expect_first_tool": "shell",
    },
    {
        "id": "scaffold_landing",
        "prompt": "Start a new landing page website from a starter template in a folder called eval-landing-live.",
        "expect_first_tool": "scaffold",
        "expect_files": {"eval-landing-live/index.html": "<"},
    },
    {
        "id": "web_search",
        "prompt": "Search the web and tell me the current latest stable release version of Python.",
        "expect_first_tool": "web",
        # Routing alone must not PASS a case where the user got no answer
        # (e.g. the web service is down) — see budget-forced-final text.
        "forbid_final": [
            "could not complete this", "kept failing", "budget exhausted",
            "i could not", "couldn't search", "search request failed",
            "can't verify", "cannot verify", "no access to current",
        ],
    },
    {
        "id": "build_site",
        "prompt": (
            "Build a small landing page website for a bakery called Crumb & Co in a folder "
            "bakery-eval, with a hero heading, a short menu list, and a contact section. "
            "Verify the files were created."
        ),
        "expect_first_tool": None,  # multi-step: graded on files + planned path, first tool free
        "expect_planned": True,
        "expect_files": {"bakery-eval/index.html": "Crumb"},
    },
]


def _tools_used(result) -> list[str]:
    names: list[str] = []
    for m in result.get("messages") or []:
        for c in getattr(m, "tool_calls", None) or []:
            if isinstance(c, dict) and c.get("name"):
                names.append(c["name"])
    for entry in result.get("trace") or []:  # executor steps record tools in trace
        if "tools=[" in entry:
            inner = entry.split("tools=[", 1)[1].split("]", 1)[0]
            names.extend(t for t in inner.split(",") if t and t != "-")
    return names


def run_live(only: set[str] | None) -> dict:
    from langgraph.checkpoint.memory import MemorySaver

    from agent.graph import build_agent_graph
    from config import get_settings

    graph = build_agent_graph(checkpointer=MemorySaver())
    s = get_settings()
    cases = [c for c in LIVE_CASES if not only or c["id"] in only]
    results = []
    for case in cases:
        t0 = time.perf_counter()
        entry = {"id": case["id"], "prompt": case["prompt"], "status": "error", "error": ""}
        try:
            result = graph.invoke(
                {"messages": [{"role": "user", "content": case["prompt"]}]},
                config={
                    "configurable": {"thread_id": f"eval-{case['id']}"},
                    "recursion_limit": s.agent_recursion_limit,
                },
            )
            elapsed = time.perf_counter() - t0
            tools = _tools_used(result)
            entry.update(
                status="ran",
                latency_s=round(elapsed, 2),
                tools_used=tools,
                planned=bool(result.get("planned")),
                trace=result.get("trace") or [],
                final=str(result["messages"][-1].content)[:500],
            )
            # grading
            exp_first = case.get("expect_first_tool")
            if "expect_first_tool" in case and exp_first is None and not case.get("expect_planned"):
                routing_ok = not tools
            elif exp_first:
                routing_ok = bool(tools) and tools[0] == exp_first
            else:
                routing_ok = True  # free-form first tool (planned build)
            files_ok = True
            for rel, marker in (case.get("expect_files") or {}).items():
                p = _ws() / rel
                if not p.exists() or marker not in p.read_text(errors="replace"):
                    files_ok = False
            planned_ok = (entry["planned"] is True) if case.get("expect_planned") else True
            final_low = entry.get("final", "").lower()
            final_ok = not any(m in final_low for m in case.get("forbid_final") or [])
            entry["routing_ok"] = routing_ok
            entry["files_ok"] = files_ok
            entry["planned_ok"] = planned_ok
            entry["final_ok"] = final_ok
            entry["pass"] = bool(routing_ok and files_ok and planned_ok and final_ok)
        except Exception as e:
            entry["latency_s"] = round(time.perf_counter() - t0, 2)
            entry["error"] = f"{type(e).__name__}: {e}"
        results.append(entry)
        flag = "PASS" if entry.get("pass") else ("ERR " if entry["status"] == "error" else "FAIL")
        print(
            f"{flag}  {entry['id']:<18} {entry.get('latency_s', 0):>6.2f}s "
            f"tools={entry.get('tools_used')} planned={entry.get('planned')} {entry.get('error', '')[:120]}"
        )

    ran = [r for r in results if r["status"] == "ran"]
    lats = sorted(r["latency_s"] for r in ran)
    def pct(q):
        return round(lats[min(len(lats) - 1, int(q * len(lats)))], 2) if lats else None

    graded = [r for r in ran if "routing_ok" in r]
    summary = {
        "provider": s.llm_provider,
        "model": s.active_model(),
        "light_model": s.light_model(),
        "cases": len(results),
        "ran": len(ran),
        "passed": sum(1 for r in results if r.get("pass")),
        "routing_accuracy": round(
            sum(1 for r in graded if r["routing_ok"]) / len(graded), 3
        ) if graded else None,
        "latency_mean_s": round(statistics.mean(lats), 2) if lats else None,
        "latency_p50_s": pct(0.5),
        "latency_p95_s": pct(0.95),
    }
    print("\nSUMMARY", json.dumps(summary, indent=2))
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"results-{stamp}.json"
    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print("wrote", out_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Nally eval harness")
    parser.add_argument("--live", action="store_true", help="Run live LLM cases (costs API calls)")
    parser.add_argument("--only", default="", help="Comma-separated live case ids")
    args = parser.parse_args()

    print(f"workspace: {_ws()}")
    offline = run_offline()
    offline_ok = all(c["pass"] for c in offline)
    print(f"offline: {sum(c['pass'] for c in offline)}/{len(offline)} passed")

    rc = 0 if offline_ok else 1
    if args.live:
        only = {x.strip() for x in args.only.split(",") if x.strip()} or None
        summary = run_live(only)
        if summary["passed"] < summary["cases"]:
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
