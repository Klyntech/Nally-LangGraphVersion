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

import json
import logging
import time
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from psycopg_pool import ConnectionPool

from agent.decisions import needs_plan as jev_needs_plan
from agent.planning import Plan, Replan, clean_steps, last_human_text, structured_invoke, timed
from agent.prompts import EXECUTOR_SYSTEM_PROMPT, FINALIZER_PROMPT, PLANNER_PROMPT, REPLANNER_PROMPT, SYSTEM_PROMPT
from agent.providers import create_chat_model, create_light_model
from agent.state import AgentState
from agent.tools import TOOLS
from config import get_settings

logger = logging.getLogger(__name__)

TOOLS_BY_NAME = {t.name: t for t in TOOLS}
FAILED_PREFIX = "FAILED:"

_TOOL_NAMES = ", ".join(sorted(TOOLS_BY_NAME))
# A tool *output* starting like one of these is a failure the model must not
# be allowed to paper over (web_search live flaw: error strings caused a
# 25-recursion spin because none of them matched the old detector).
_FAIL_MARKERS = (
    "tool error", "unknown tool", "request failed", "unauthorized",
    "blocked dangerous", "http 4", "http 5", "file not found", "error:",
)


def _looks_failed(output: str) -> bool:
    head = (output or "")[:300].lower()
    return head.startswith(FAILED_PREFIX.lower()) or any(m in head for m in _FAIL_MARKERS)


def _trailing_failures(messages) -> int:
    """Consecutive failed tool outputs at the tail of the conversation.

    Circuit breaker: two in a row (e.g. a down web service) means further
    identical-law calls will not help — stop early and answer honestly,
    instead of burning the whole round budget at ~70s per call.
    """
    n = 0
    for m in reversed(messages):
        if isinstance(m, ToolMessage):
            if _looks_failed(str(m.content or "")):
                n += 1
                continue
            break
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            continue
        break
    return n


def _invoke_guarded(llm_with_tools, messages):
    """Invoke, recovering ONCE from a hallucinated-tool rejection.

    Measured live: gpt-oss-120b invented `container.exec`; Groq answered
    400 'tool call validation failed' and the whole run died. On a tool
    rejection we tell the model which tools exist and retry once.
    Returns (response, None) or (None, error_text) after the retry.
    """
    try:
        return llm_with_tools.invoke(messages), None
    except Exception as e:
        if "tool" not in str(e).lower():
            raise
        correction = HumanMessage(
            content=(
                f"Your last tool call was REJECTED by the provider: {e}\n"
                f"Call ONLY these existing tools: {_TOOL_NAMES}. "
                "Retry correctly, or answer without tools if none fit."
            )
        )
        try:
            return llm_with_tools.invoke(list(messages) + [correction]), None
        except Exception as e2:
            return None, f"{type(e2).__name__}: {e2}"


def _file_snapshots_from_text(text: str, *, limit: int = 3, max_chars: int = 900) -> list[str]:
    """Pull short file contents for paths mentioned in step results."""
    import re
    from agent.workspace import get_workspace, safe_path

    paths: list[str] = []
    for m in re.finditer(
        r"(?:Successfully wrote \d+ characters to |Scaffolded '[^']+' into '|created )([\w./-]+\.(?:html|css|js|py|md|txt|json))",
        text or "",
        flags=re.I,
    ):
        paths.append(m.group(1).strip().strip("`'\" "))
    for m in re.finditer(r"\b([\w-]+(?:/[\w.-]+)+\.(?:html|css|js|py|md))\b", text or ""):
        paths.append(m.group(1))
    seen: set[str] = set()
    out: list[str] = []
    ws = get_workspace()
    for rel in paths:
        if rel in seen:
            continue
        seen.add(rel)
        try:
            target = safe_path(rel)
            if target.is_file():
                body = target.read_text(encoding="utf-8", errors="replace")
                out.append(f"--- {rel} ---\n{body[:max_chars]}")
        except Exception:
            continue
        if len(out) >= limit:
            break
    if not out and ("html" in (text or "").lower() or "scaffold" in (text or "").lower()):
        try:
            htmls = sorted(ws.rglob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True)
            for hp in htmls[:limit]:
                rel = str(hp.relative_to(ws))
                body = hp.read_text(encoding="utf-8", errors="replace")
                out.append(f"--- {rel} ---\n{body[:max_chars]}")
        except Exception:
            pass
    return out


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
        """Route with Jev (decision model), then optionally draft steps with light LLM.

        Why Jev: regex / keyword gates miss typos and paraphrases ("buld a
        site", "make me a page"). Jev scores intent as probabilities and is
        cheaper + faster than a chat planner for the yes/no. Steps still
        come from the light chat model only when Jev says multi-step.
        """
        t0 = time.perf_counter()
        request = last_human_text(state)
        want_plan, conf, kind = jev_needs_plan(request)
        steps: list[str] = []
        if want_plan:
            # Builds: skip the slow light-LLM plan draft — one scaffold+customize step.
            # Measured: 4-step HTML/CSS/responsive/copy plans burned ~80s of rewrites.
            if kind in ("build", "music", "quant"):
                steps = clean_steps(
                    [
                        f"Scaffold (if applicable) and implement the requested deliverable "
                        f"end-to-end in one go: {request}"
                    ],
                    s.max_plan_steps,
                )
            else:
                plan = structured_invoke(
                    planner_llm,
                    Plan,
                    [
                        SystemMessage(content=PLANNER_PROMPT),
                        HumanMessage(
                            content=(
                                f"The routing model marked this as multi-step "
                                f"(kind={kind}, conf={conf:.2f}). "
                                f"Write 1-2 concrete outcome steps for:\n{request}"
                            )
                        ),
                    ],
                    fallback=Plan(needs_plan=True, steps=["Complete the user's request end-to-end"]),
                )
                steps = clean_steps(plan.steps or ["Complete the user's request end-to-end"], s.max_plan_steps)
        planned = bool(want_plan and steps)
        trace = [
            timed(
                f"planner:{'planned' if planned else 'direct'}:"
                f"jev={kind}@{conf:.2f}:{len(steps)}steps",
                t0,
            )
        ]
        return {
            "plan": steps,
            "current_step": 0,
            "past_steps": [],
            "replans": 0,
            "planned": planned,
            "finished": False,
            "tool_rounds": 0,
            "trace": trace,
        }

    def agent_node(state: AgentState):
        """Direct ReAct path for simple tasks, with a hard tool-round budget.

        Live flaw killed: a failing web tool made the model retry until the
        graph recursion limit (302s, GraphRecursionError, no answer). After
        `direct_tool_rounds` tool rounds we force a tool-less final answer
        summarising what the tools returned — the user always gets a reply.
        """
        t0 = time.perf_counter()
        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        rounds = int(state.get("tool_rounds") or 0)
        trace = list(state.get("trace") or [])
        if rounds >= s.direct_tool_rounds or _trailing_failures(messages) >= 2:
            # Clean tool-less context: replaying raw tool-call history to a
            # tool-less completion makes some gateways return empty/error
            # (measured live: 0ms empty -> hardcoded fallback).
            tool_notes = [
                f"- {m.content}"[:500] for m in messages if isinstance(m, ToolMessage)
            ][-6:]
            clean = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Original task: {last_human_text(state)}\n\n"
                        f"Tool results so far:\n" + ("\n".join(tool_notes) or "(none)")
                        + "\n\nTool budget exhausted. Answer now without calling "
                        "tools: summarise what you found, and state clearly "
                        "anything that failed or remains unknown."
                    )
                ),
            ]
            try:
                response = llm.invoke(clean)
                text = str(response.content or "").strip()
            except Exception as e:
                logger.warning("budget-final invoke failed: %s: %s", type(e).__name__, e)
                text = ""
            if not text:
                text = "I could not complete this: the tools kept failing or returning nothing useful within the retry budget. Please try rephrasing the task."
            trace.append(timed("agent:budget-forced-final", t0))
            return {"messages": [AIMessage(content=text)], "trace": trace}
        response, err = _invoke_guarded(llm_with_tools, messages)
        if response is None:
            trace.append(timed("agent:tool-guard-failed", t0))
            return {
                "messages": [AIMessage(content=f"I hit a provider/tool error and could not continue: {err}")],
                "trace": trace,
            }
        calls = getattr(response, "tool_calls", None) or []
        names = ",".join(c.get("name", "?") for c in calls) if isinstance(calls, list) else "?"
        trace.append(timed(f"agent:tools=[{names}]", t0))
        return {
            "messages": [response],
            "trace": trace,
            "tool_rounds": rounds + (1 if calls else 0),
        }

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
        consec_fails = 0
        seen_calls: set[str] = set()  # exact-duplicate guard (verify-loop killer)
        successful_writes = 0
        scaffold_ok = False
        branding_nudged = False
        branding_writes = 0  # file_io writes after scaffold
        for round_no in range(s.executor_tool_rounds + 1):
            response, guard_err = _invoke_guarded(llm_with_tools, messages)
            if response is None:
                result_text = f"{FAILED_PREFIX} model/tool error: {guard_err}"
                failed = True
                break
            messages.append(response)
            calls = getattr(response, "tool_calls", None) or []
            if not calls:
                raw = response.content
                if isinstance(raw, list):
                    # Wekoya sometimes returns structured content blocks
                    texts = []
                    for part in raw:
                        if isinstance(part, dict) and part.get("type") == "text":
                            texts.append(str(part.get("text") or ""))
                        elif isinstance(part, str):
                            texts.append(part)
                    result_text = "\n".join(t for t in texts if t).strip()
                else:
                    result_text = str(raw or "").strip()
                # Content that is only function-call dumps is not a useful step report
                if (
                    not result_text
                    or result_text.startswith("[{")
                    or "'type': 'function_call'" in result_text
                    or '"type": "function_call"' in result_text
                ):
                    if last_tool_outputs:
                        result_text = "Tool outputs: " + " | ".join(last_tool_outputs[-5:])
                    else:
                        result_text = FAILED_PREFIX + " model returned no usable step report"
                        failed = True
                break
            if round_no == s.executor_tool_rounds:
                # Still calling tools at the round cap = step never converged.
                # Mark FAILED so the replanner adapts NOW instead of blindly
                # continuing (measured live: narrated 'progress' + no-llm
                # continue burned 5 more steps and ~300s).
                result_text = (
                    f"{FAILED_PREFIX} step did not converge within "
                    f"{s.executor_tool_rounds} tool rounds. Last tool outputs: "
                    + " | ".join(last_tool_outputs[-3:])
                )
                failed = True
                break
            round_failed = False
            dup_name = None
            for call in calls:
                name = call.get("name", "?")
                args = call.get("args") or {}
                call_key = name + "|" + json.dumps(args, sort_keys=True, default=str)
                if call_key in seen_calls:
                    dup_name = name
                    break
                seen_calls.add(call_key)
                tools_used.append(name)
                tool = TOOLS_BY_NAME.get(name)
                if tool is None:
                    out = f"unknown tool: {name}"
                else:
                    try:
                        out = str(tool.invoke(args))
                    except Exception as e:  # tool errors are data, not crashes
                        out = f"tool error: {type(e).__name__}: {e}"
                if _looks_failed(out):
                    round_failed = True
                else:
                    if name == "scaffold" and "Scaffolded" in out:
                        scaffold_ok = True
                    if name == "file_io" and (
                        "Successfully wrote" in out or "wrote" in out.lower()
                    ):
                        successful_writes += 1
                        if scaffold_ok:
                            branding_writes += 1
                last_tool_outputs.append(out)
                messages.append(ToolMessage(content=out[:4000], tool_call_id=call.get("id") or name))
            if dup_name:
                # Exact repeat of an earlier call in this step: the first
                # call already produced its effect; looping further only
                # burns latency (measured: 241s scaffold case). Stop here
                # and report the outputs we already have.
                raw = response.content
                if isinstance(raw, list):
                    texts = [
                        str(part.get("text") or "")
                        for part in raw
                        if isinstance(part, dict) and part.get("type") == "text"
                    ]
                    result_text = "\n".join(t for t in texts if t).strip()
                else:
                    result_text = str(raw or "").strip()
                if (
                    not result_text
                    or result_text.startswith("[{")
                    or "'type': 'function_call'" in result_text
                ):
                    result_text = ""
                result_text = result_text or (
                    f"Step actions completed; stopped before repeating identical "
                    f"{dup_name} call. Tool outputs: " + " | ".join(last_tool_outputs[-3:])
                )
                break
            # Soft gap fix: after scaffold, force ONE branding pass (html/css),
            # then stop — richer pages without multi-minute rewrite loops.
            if not round_failed and scaffold_ok and branding_writes >= 2:
                result_text = (
                    "Scaffold + branding complete (html/css customized). "
                    + " | ".join(last_tool_outputs[-5:])
                )
                break
            if not round_failed and scaffold_ok and branding_writes >= 1 and branding_nudged:
                # One branding round already happened (even a single multi-write).
                result_text = (
                    "Scaffold + branding complete. "
                    + " | ".join(last_tool_outputs[-5:])
                )
                break
            if not round_failed and scaffold_ok and branding_writes == 0 and not branding_nudged:
                branding_nudged = True
                messages.append(
                    HumanMessage(
                        content=(
                            "Scaffold succeeded. Do ONE branding pass now: rewrite "
                            "index.html and styles.css for the user's brand (name, "
                            "hero, three real features, contact email). Prefer parallel "
                            "file_io writes. Then stop — no further polish."
                        )
                    )
                )
                continue
            if not round_failed and successful_writes >= 3 and not scaffold_ok:
                result_text = (
                    "Files written. " + " | ".join(last_tool_outputs[-4:])
                )
                break
            # Last round wins: recovering inside the step clears the flag.
            failed = round_failed
            consec_fails = consec_fails + 1 if round_failed else 0
            if consec_fails >= 2:
                # Circuit breaker: same failure twice — stop, let replanner adapt.
                result_text = ""
                break
        if not result_text:
            result_text = (
                "Tools ran successfully; outputs: " + " | ".join(last_tool_outputs[-3:])
                if last_tool_outputs and not failed
                else FAILED_PREFIX + " step produced no result. Tool outputs: " + " | ".join(last_tool_outputs[-3:])
            )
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
        # Cap replan growth (measured live: replanner inflated 5 steps -> 10
        # and burned ~150s). A replan may fix/expand modestly, never balloon.
        cap = min(s.max_plan_steps, max(3, len(remaining) + 1), max(0, s.max_total_steps - idx))
        new_steps = clean_steps(decision.steps, s.max_plan_steps)[:cap]
        if not new_steps:
            trace.append(timed("replanner:llm->done(total-cap)", t0))
            return {"finished": True, "replans": replans + 1, "trace": trace}
        new_plan = plan_steps[:idx] + new_steps
        trace.append(timed(f"replanner:llm->replan:{len(new_steps)}steps", t0))
        return {"plan": new_plan, "replans": replans + 1, "finished": False, "trace": trace}

    def finalizer_node(state: AgentState):
        t0 = time.perf_counter()
        past = list(state.get("past_steps") or [])
        request = last_human_text(state)
        results = "\n".join(f"Step {i + 1} ({p}): {r}" for i, (p, r) in enumerate(past)) or "(no steps ran)"
        # Ground the finalizer: if step text mentions workspace files, attach short snapshots
        snapshots = _file_snapshots_from_text(results, limit=3, max_chars=900)
        snap_block = ""
        if snapshots:
            snap_block = "\n\nFILE SNAPSHOTS (authoritative):\n" + "\n".join(snapshots)
        try:
            resp = llm.invoke(
                [
                    SystemMessage(content=FINALIZER_PROMPT),
                    HumanMessage(
                        content=f"Request: {request}\n\nStep results:\n{results}{snap_block}"
                    ),
                ]
            )
            text = str(resp.content or "").strip()
        except Exception as e:
            logger.warning("finalizer invoke failed: %s: %s", type(e).__name__, e)
            text = ""
        if not text:  # deterministic fallback: never swallow results
            lines = "\n".join(f"- {p}: {r[:300]}" for p, r in past) or "- (nothing completed)"
            if snapshots:
                lines += "\n" + "\n".join(snapshots)
            text = f"Completed task: {request}\n\n{lines}"
        trace = list(state.get("trace") or []) + [timed("finalizer", t0)]
        return {"messages": [AIMessage(content=text)], "trace": trace}

    # ---------------------------------------------------------------- edges
    _tool_node = ToolNode(TOOLS)

    def tool_node(state: AgentState):
        """Timed ToolNode wrapper (tool latency was invisible in traces)."""
        t0 = time.perf_counter()
        out = _tool_node.invoke(state)
        update = dict(out)
        names = []
        for m in reversed(state.get("messages") or []):
            if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                names = [c.get("name", "?") for c in m.tool_calls if isinstance(c, dict)]
                break
        trace = list(state.get("trace") or []) + [timed(f"tools:{','.join(names)}", t0)]
        update["trace"] = trace
        return update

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
