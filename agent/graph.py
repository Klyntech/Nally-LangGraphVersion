"""LangGraph hybrid agent: ReAct + plan-aware system prompt."""

from functools import lru_cache

from langchain_core.messages import SystemMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from psycopg_pool import ConnectionPool

from agent.prompts import SYSTEM_PROMPT
from agent.providers import create_chat_model
from agent.state import AgentState
from agent.tools import TOOLS
from config import get_settings


def build_agent_graph(checkpointer=None):
    llm = create_chat_model(temperature=0.2)
    llm_with_tools = llm.bind_tools(TOOLS)

    def agent_node(state: AgentState):
        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(TOOLS)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "tools", END: END},
    )
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)


@lru_cache(maxsize=1)
def get_agent():
    s = get_settings()
    if not s.postgres_url:
        raise RuntimeError("NEON_DATABASE_URL / DATABASE_URL is required")

    pool = ConnectionPool(
        conninfo=s.postgres_url,
        max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    )
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()
    return build_agent_graph(checkpointer=checkpointer)
