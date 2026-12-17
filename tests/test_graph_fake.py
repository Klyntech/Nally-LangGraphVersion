"""Offline graph tests with a scripted fake LLM (no network)."""

import os
import tempfile

os.environ["WORKSPACE_DIR"] = tempfile.mkdtemp(prefix="nally_graph_ws_")

from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402

from agent.graph import build_agent_graph, invoke_agent  # noqa: E402
from agent.planning import Plan, Replan  # noqa: E402
from agent.workspace import get_workspace  # noqa: E402


class FakeStructured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, messages):
        if self.schema is Plan:
            text = str(messages[-1].content).lower() if messages else ""
            if "build a" in text:
                return Plan(needs_plan=True, steps=["Write index.html", "List files to verify"])
            return Plan(needs_plan=False, steps=[])
        return Replan(done=True, steps=[])


class FakeLLM:
    def __init__(self, script):
        self.script = list(script)

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        return FakeStructured(schema)

    def invoke(self, messages):
        if self.script:
            return self.script.pop(0)
        return AIMessage(content="done")


def ai(content="", tool=None):
    if tool:
        return AIMessage(
            content=content,
            tool_calls=[{"name": tool[0], "args": tool[1], "id": f"c-{tool[0]}", "type": "tool_call"}],
        )
    return AIMessage(content=content)


def test_direct_path():
    fake = FakeLLM([
        ai(tool=("file_io", {"action": "write", "path": "hello.txt", "content": "hi"})),
        ai(content="Wrote hello.txt"),
    ])
    g = build_agent_graph(checkpointer=MemorySaver(), llm=fake, planner_llm=fake)
    res, _ = invoke_agent(g, "Write hello.txt saying hi", thread_id="t-direct")
    assert res["messages"][-1].content == "Wrote hello.txt"
    assert (get_workspace() / "hello.txt").exists()
    assert any(t.startswith("planner:direct") for t in res["trace"])


def test_direct_budget_forces_final_answer():
    """Regression (live web_search spin): endless tool calls must end with a
    forced final answer at the direct_tool_rounds budget, not recursion."""
    from config import get_settings

    budget = get_settings().direct_tool_rounds
    # Distinct AIMessage instances (add_messages dedupes by message id).
    # The (budget+1)-th scripted reply is the plain forced-final answer;
    # asserting its exact text catches silent-fallback bugs (e.g. a
    # NameError swallowed by the budget branch's except).
    fake = FakeLLM(
        [ai(tool=("file_io", {"action": "list", "path": "."})) for _ in range(budget)]
        + [ai(content="forced summary")]
        + [ai(tool=("file_io", {"action": "list", "path": "."})) for _ in range(3)]
    )
    g = build_agent_graph(checkpointer=MemorySaver(), llm=fake, planner_llm=fake)
    res, _ = invoke_agent(g, "List files repeatedly please", thread_id="t-budget")
    assert any(t.startswith("agent:budget-forced-final") for t in res["trace"])
    assert res["messages"][-1].content == "forced summary"


def test_planned_path():
    fake = FakeLLM([
        ai(tool=("file_io", {"action": "write", "path": "site/index.html", "content": "<h1>x</h1>"})),
        ai(content="Wrote site/index.html"),
        ai(tool=("file_io", {"action": "list", "path": "site"})),
        ai(content="Verified index.html exists"),
        ai(content="Built site/index.html and verified it."),
    ])
    g = build_agent_graph(checkpointer=MemorySaver(), llm=fake, planner_llm=fake)
    res, _ = invoke_agent(g, "Please build a tiny site", thread_id="t-planned")
    assert res["messages"][-1].content.startswith("Built site")
    assert len(res.get("past_steps") or []) == 2
    assert (get_workspace() / "site/index.html").exists()
    assert any(t.startswith("replanner:continue:no-llm") for t in res["trace"])
    assert any(t.startswith("replanner:done") for t in res["trace"])
