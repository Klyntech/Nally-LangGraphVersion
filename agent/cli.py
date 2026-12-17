"""Local CLI for Nally: run one task and see the trace + latency.

Usage: python -m agent.cli "build a tiny landing page for a bakery"
"""

from __future__ import annotations

import argparse
import logging

from agent.graph import get_agent, invoke_agent


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description="Run the Nally agent on one task")
    parser.add_argument("task", help="Task for the agent")
    parser.add_argument("--thread", default="cli", help="Thread id (memory/checkpoint key)")
    args = parser.parse_args()

    result, elapsed = invoke_agent(get_agent(), args.task, thread_id=args.thread)
    print(result["messages"][-1].content)
    print(f"\n--- {elapsed:.2f}s total ---")
    for entry in result.get("trace") or []:
        print(" ", entry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
