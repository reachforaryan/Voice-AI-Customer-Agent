"""
The agent's "brain": a small LangGraph StateGraph wiring an LLM (with tool calling)
to a ToolNode, with per-session conversational memory via a checkpointer.

Graph shape:

    START -> agent -> (conditional) -> tools -> agent -> ... -> END
                    -> END (no tool call needed, direct path)

`MemorySaver` persists the running message list per `thread_id`, so calling the graph
again with the same session_id continues the same conversation with full context.
"""
from functools import lru_cache
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.tools import TOOLS
from app.config import get_settings


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def _build_llm():
    settings = get_settings()
    return ChatOpenAI(
        model=settings.agent_model,
        api_key=settings.openai_api_key,
        temperature=0.3,
    ).bind_tools(TOOLS)


def _agent_node(state: AgentState, llm) -> dict:
    messages = state["messages"]
    # Prepend the system prompt on every call if it's not already the first message.
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    response = llm.invoke(messages)
    return {"messages": [response]}


@lru_cache
def get_graph():
    """Compiled, cached LangGraph app. Cached so the LLM client and checkpointer are
    built once per process."""
    llm = _build_llm()

    graph = StateGraph(AgentState)
    graph.add_node("agent", lambda state: _agent_node(state, llm))
    graph.add_node("tools", ToolNode(TOOLS))

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


def run_turn(session_id: str, user_text: str) -> dict:
    """Run one user turn through the agent graph and return the reply plus any tool
    calls that were made, keyed by session_id for conversational memory."""
    app_graph = get_graph()
    config = {"configurable": {"thread_id": session_id}}

    result = app_graph.invoke({"messages": [("user", user_text)]}, config=config)

    messages = result["messages"]
    tool_calls: list[str] = []
    for msg in messages:
        calls = getattr(msg, "tool_calls", None)
        if calls:
            tool_calls.extend(c["name"] for c in calls)

    final_reply = messages[-1].content
    return {"reply": final_reply, "tool_calls": tool_calls}
