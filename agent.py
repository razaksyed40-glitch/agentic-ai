from dotenv import load_dotenv
load_dotenv()
import os
import time
from typing import Annotated, List, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages


@tool
def calculate_expression(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression).issubset(allowed):
        return "Error: Unsupported characters."
    return str(eval(expression, {"__builtins__": {}}))


TOOLS = [calculate_expression]
TOOL_MAP = {t.name: t for t in TOOLS}


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

def assistant_node(state: AgentState):
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        api_key=os.getenv("GROQ_API_KEY"),
    ).bind_tools(TOOLS)
    return {"messages": [llm.invoke(state["messages"])]}


def tool_node(state: AgentState):
    last_msg = state["messages"][-1]
    outputs = []
    for call in getattr(last_msg, "tool_calls", []):
        fn = TOOL_MAP.get(call["name"])
        res = fn.invoke(call.get("args", {})) if fn else f"Unknown tool: {call['name']}"
        outputs.append(ToolMessage(content=str(res), tool_call_id=call["id"]))
    return {"messages": outputs}


def route(state: AgentState):
    return "tools" if getattr(state["messages"][-1], "tool_calls", None) else END


graph = StateGraph(AgentState)
graph.add_node("assistant", assistant_node)
graph.add_node("tools", tool_node)
graph.set_entry_point("assistant")
graph.add_conditional_edges("assistant", route, {"tools": "tools", END: END})
graph.add_edge("tools", "assistant")
APP = graph.compile()


def run_agent(message: str, history: list[dict] | None = None) -> dict:
    start = time.perf_counter()
    msgs = [
        HumanMessage(content=m["content"])
        for m in (history or [])
        if m.get("role") == "user"
    ]
    msgs.append(HumanMessage(content=message))
    out = APP.invoke({"messages": msgs})
    return {
        "reply": out["messages"][-1].content,
        "latency_sec": round(time.perf_counter() - start, 3),
    }