from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """State of the Nally agent.

    ``messages`` uses the add_messages reducer (conversation history).
    Planning fields are plain overwrite fields: each node computes the full
    new value from current state. This intentionally RESETS plan/past_steps
    per turn (planner_node writes fresh values), so a checkpointed thread
    never leaks last turn's plan into the next request.
    """

    messages: Annotated[Sequence[BaseMessage], add_messages]
    plan: list[str]
    current_step: int
    past_steps: list[tuple[str, str]]  # (step text, result text)
    replans: int
    planned: bool
    finished: bool
    tool_rounds: int  # direct-path tool rounds used this turn (budget guard)
    trace: list[str]  # per-node latency/tool trace, reset by planner
