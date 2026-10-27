"""
ScriptedChatModel drives a real LangGraph agent<->ToolNode loop from a fixed
script, and get_llm() returns it under EDA_FAKE_LLM=1 without needing a key.
"""
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import src.bootstrap  # noqa: F401
from src.agent.fake_llm import ScriptedChatModel, default_script, endless_default_script
from src.agent.graph import build_graph
from src.agent.llm_router import get_llm
from src.agent.tool_adapter import build_tools_for_session


def test_scripted_model_drives_graph_to_completion(minimal_dco):
    tools = build_tools_for_session(minimal_dco)
    llm = ScriptedChatModel(messages=iter(default_script()))
    graph = build_graph(llm=llm, tools=tools)

    out = graph.invoke({"messages": [HumanMessage("hi")], "dco": minimal_dco})

    msgs = out["messages"]
    assert any(isinstance(m, ToolMessage) and m.name == "missingness_report" for m in msgs)
    final = msgs[-1]
    assert isinstance(final, AIMessage)
    assert final.content == default_script()[1].content


def test_get_llm_returns_scripted_model_in_fake_mode(monkeypatch):
    monkeypatch.setenv("EDA_FAKE_LLM", "1")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert isinstance(get_llm("reasoning"), ScriptedChatModel)


def test_endless_script_appends_across_turns_on_one_thread(minimal_dco):
    """Fresh message objects per lap -> distinct ids -> add_messages appends
    instead of overwriting earlier turns."""
    graph = build_graph(
        llm=ScriptedChatModel(messages=endless_default_script()),
        tools=build_tools_for_session(minimal_dco),
        checkpointer=InMemorySaver(),
    )
    cfg = {"configurable": {"thread_id": "t1"}}
    graph.invoke({"messages": [HumanMessage("one")], "dco": minimal_dco}, cfg)
    out = graph.invoke({"messages": [HumanMessage("two")], "dco": minimal_dco}, cfg)

    ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
    assert len(ai) == 4
    assert len({m.id for m in ai}) == 4
    assert out["messages"][-1].content == default_script()[1].content
    assert [m.tool_calls[0]["id"] for m in ai if m.tool_calls] == ["demo_call", "demo_call_1"]
