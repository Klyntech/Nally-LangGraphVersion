"""LangGraph agent graph — plan-and-execute with a direct ReAct fast path.

Shape (adopted from LangGraph plan-and-execute, adapted for latency):

    START -> planner
               |- simple  -> agent <-> tools      (classic ReAct, no extra calls)
               '- planned -> executor -> replanner
                               ^            |
                               +----more----+
                               replanner -> finalizer -> END

Precise reasons for the adaptations:
- Planner/replanner run on the LIGHT model (structured calls measured
  ~0.6s vs ~1.4s+ on the main model; plan quality was equal).
- Replanner is deterministic on the happy path (steps remain + last step
  succeeded -> continue; all steps done -> finish). The LLM replanner is
  only consulted after a FAILED step, where adapting the plan matters.
  This removes one LLM call per step vs the canonical tutorial graph.
- Executor gets the original request + full plan + prior results each
  step, so step text paraphrasing can never lose URLs/paths/identifiers.
- Budgets everywhere: max_plan_steps, max_replans, executor_tool_rounds,
  and the invoke-side recursion_limit (config.agent_recursion_limit).
- Every node appends a ``trace`` entry (name, tools used, latency ms) —
  this is the latency instrumentation the eval harness reports on.
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from psycopg_pool import ConnectionPool

from agent.planning import Plan, Replan, clean_steps, last_human_text, structured_invoke, timed
from agent.prompts import EXECUTOR_SYSTEM_PROMPT, FINALIZER_PROMPT, PLANNER_PROMPT, REPLANNER_PROMPT, SYSTEM_PROMPT
from agent.providers import create_chat_model, create_light_model
from agent.state import AgentState
from agent.tools import TOOLS
from config import get_settings

logger = logging.getLogger(__name__)

TOOLS_BY_NAME = {t.name: t for t in TOOLS}
FAILED_PREFIX = "FAILED:"


def build_agent_graph(checkpointer=None, *, llm=None, planner_llm=None):
    s = get_settings()
    if llm is None:
        llm = create_chat_model(temperature=0.2)
        planner_llm = planner_llm or create_light_model()
    else:
        planner_llm = planner_llm or llm
    llm_with_tools = llm.bind_tools(TOOLS)

    # ---------------------------------------------------------------- nodes
    def planner_node(state: AgentState):
        t0 = time.perf_counter()
        request = last_human_text(state)
        plan = structured_invoke(
            planner_llm,
            Plan,
            [SystemMessage(content=PLANNER_PROMPT), HumanMessage(content=request)],
            fallback=Plan(needs_plan=False, steps=[]),
        )
        steps = clean_steps(plan.steps, s.max_plan_steps)
        planned = bool(plan.needs_plan and steps)
        trace = [timed(f"planner:{'planned' if planned else 'direct'}:{len(steps)}steps", t0)]
        return {
            "plan": steps,
            "current_step": 0,
            "past_steps": [],
            "replans": 0,
            "planned": planned,
            "finished": False,
            "trace": trace,
        }

    def agent_node(state: AgentState):
        """Direct ReAct path for simple tasks."""
        t0 = time.perf_counter()
        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        response = llm_with_tools.invoke(messages)
        calls = getattr(response, "tool_calls", None) or []
        names = ",".join(c.get("name", "?") for c in calls) if isinstance(calls, list) else "?"
        trace = list(state.get("trace") or []) + [timed(f"agent:tools=[{names}]", t0)]
        return {"messages": [response], "trace": trace}

    def executor_node(state: AgentState):
        """Execute ONE plan step in a bounded internal tool loop."""
        t0 = time.perf_counter()
        plan_steps = list(state.get("plan") or [])
        idx = int(state.get("current_step") or 0)
        past = list(state.get("past_steps") or [])
        if idx >= len(plan_steps):
            return {"finished": True, "trace": list(state.get("trace") or []) + [timed("executor:no-steps-left", t0)]}
        step = plan_steps[idx]
        request = last_human_text(state)
        plan_view = "\n".join(
            f"{i + 1}. {'> ' if i == idx else '  '}{p}" for i, p in enumerate(plan_steps)
        )
        past_view = (
            "\n".join(f"- ({p}) -> {r[:400]}" for p, r in past) if past else "(none yet)"
        )
        messages = [
            SystemMessage(content=EXECUTOR_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Original request: {request}\n\nPlan:\n{plan_view}\n\n"
                    f"Previous step results:\n{past_view}\n\n"
                    f"NOW execute step {idx + 1} of {len(plan_steps)}: {step}"
                )
            ),
        ]
        tools_used: list[str] = []
        last_tool_outputs: list[str] = []
        result_text = ""
        failed = False
        for round_no in range(s.executor_tool_rounds + 1):
            response = llm_with_tools.invoke(messages)
            messages.append(response)
            calls = getattr(response, "tool_calls", None) or []
            if not calls:
                result_text = str(response.content or "").strip()
                break
            if round_no == s.executor_tool_rounds:
                result_text = str(response.content or "").strip()
                break
            for call in calls:
                name = call.get("name", "?")
                args = call.get("args") or {}
                tools_used.append(name)
                tool = TOOLS_BY_NAME.get(name)
                if tool is None:
                    out = f"unknown tool: {name}"
                else:
                    try:
                        out = str(tool.invoke(args))
                    except Exception as e:  # tool errors are data, not crashes
                        out = f"tool error: {type(e).__name__}: {e}"
                if out.startswith(("tool error", "unknown tool", "Error", "error:")):
                    failed = True
                last_tool_outputs.append(out)
                messages.append(ToolMessage(content=out[:4000], tool_call_id=call.get("id") or name))
        if not result_text:
            result_text = (
                "Tools ran successfully; outputs: " + " | ".join(last_tool_outputs[-3:])
                if last_tool_outputs and not failed
                else FAILED_PREFIX + " step produced no result. Tool outputs: " + " | ".join(last_tool_outputs[-3:])
            )
            if last_tool_outputs and failed:
                failed = True
        if failed and not result_text.startswith(FAILED_PREFIX):
            result_text = FAILED_PREFIX + " " + result_text
        trace = list(state.get("trace") or []) + [
            timed(f"executor:step{idx + 1}:tools=[{','.join(tools_used) or '-'}]", t0)
        ]
        return {
            "past_steps": past + [(step, result_text)],
            "current_step": idx + 1,
            "trace": trace,
        }

    def replanner_node(state: AgentState):
        """Adaptive only when needed; deterministic otherwise (latency)."""
        t0 = time.perf_counter()
        plan_steps = list(state.get("plan") or [])
        past = list(state.get("past_steps") or [])
        idx = int(state.get("current_step") or 0)
        replans = int(state.get("replans") or 0)
        trace = list(state.get("trace") or [])
        last_failed = bool(past and past[-1][1].startswith(FAILED_PREFIX))
        remaining = plan_steps[idx:]

        if replans >= s.max_replans:
            trace.append(timed("replanner:budget-exhausted->finalize", t0))
            return {"finished": True, "trace": trace}
        if not last_failed:
            finished = idx >= len(plan_steps)
            trace.append(timed(f"replanner:{'done' if finished else 'continue'}:no-llm", t0))
            return {"finished": finished, "trace": trace}

        # A step failed: ask the (light) replanner to adapt.
        request = last_human_text(state)
        past_view = "\n".join(f"- ({p}) -> {r[:500]}" for p, r in past)
        decision = structured_invoke(
            planner_llm,
            Replan,
            [
                SystemMessage(content=REPLANNER_PROMPT),
                HumanMessage(
                    content=(
                        f"Request: {request}\n\nOriginal plan:\n"
                        + "\n".join(f"{i + 1}. {p}" for i, p in enumerate(plan_steps))
                        + f"\n\nCompleted steps:\n{past_view}\n\nRemaining steps:\n"
                        + ("\n".join(remaining) or "(none)")
                    )
                ),
            ],
            fallback=Replan(done=True, steps=[]),
        )
        if decision.done or not clean_steps(decision.steps, s.max_plan_steps):
            trace.append(timed("replanner:llm->done", t0))
            return {"finished": True, "replans": replans + 1, "trace": trace}
        new_steps = clean_steps(decision.steps, s.max_plan_steps)
        new_plan = plan_steps[:idx] + new_steps
        trace.append(timed(f"replanner:llm->replan:{len(new_steps)}steps", t0))
        return {"plan": new_plan, "replans": replans + 1, "finished": False, "trace": trace}

    def finalizer_node(state: AgentState):
        t0 = time.perf_counter()
        past = list(state.get("past_steps") or [])
        request = last_human_text(state)
        results = "\n".join(f"Step {i + 1} ({p}): {r}" for i, (p, r) in enumerate(past)) or "(no steps ran)"
        try:
            resp = llm.invoke(
                [
                    SystemMessage(content=FINALIZER_PROMPT),
                    HumanMessage(content=f"Request: {request}\n\nStep results:\n{results}"),
                ]
            )
            text = str(resp.content or "").strip()
        except Exception:
            text = ""
        if not text:  # deterministic fallback: never swallow results
            lines = "\n".join(f"- {p}: {r[:300]}" for p, r in past) or "- (nothing completed)"
            text = f"Completed task: {request}\n\n{lines}"
        trace = list(state.get("trace") or []) + [timed("finalizer", t0)]
        return {"messages": [AIMessage(content=text)], "trace": trace}

    # ---------------------------------------------------------------- edges
    tool_node = ToolNode(TOOLS)

    def route_after_planner(state: AgentState):
        return "executor" if state.get("planned") and state.get("plan") else "agent"

    def route_after_replanner(state: AgentState):
        if state.get("finished") or int(state.get("current_step") or 0) >= len(state.get("plan") or []):
            return "finalizer"
        return "executor"

    graph = StateGraph(AgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)
    graph.add_node("finalizer", finalizer_node)
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", route_after_planner, {"executor": "executor", "agent": "agent"})
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges(
        "replanner", route_after_replanner, {"executor": "executor", "finalizer": "finalizer"}
    )
    graph.add_edge("finalizer", END)
    return graph.compile(checkpointer=checkpointer)


def invoke_agent(graph, text: str, thread_id: str = "default"):
    """Single invoke entrypoint: recursion budget + latency measurement."""
    s = get_settings()
    t0 = time.perf_counter()
    result = graph.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread_id}, "recursion_limit": s.agent_recursion_limit},
    )
    elapsed = time.perf_counter() - t0
    logger.info("agent invoke %.2fs thread=%s trace=%s", elapsed, thread_id, result.get("trace"))
    return result, elapsed


@lru_cache(maxsize=1)
def get_agent():
    s = get_settings()
    if not s.postgres_url:
        logger.warning("No NEON_DATABASE_URL/DATABASE_URL — using ephemeral MemorySaver (dev/eval only)")
        return build_agent_graph(checkpointer=MemorySaver())
    pool = ConnectionPool(
        conninfo=s.postgres_url,
        max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    )
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()
    return build_agent_graph(checkpointer=checkpointer)
