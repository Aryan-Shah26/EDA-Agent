"""
Chat panel – talk to the LangGraph EDA agent.

Routes user messages through the full LangGraph agent graph, which can
call any registered process tool and fall back to sandboxed code
execution. Supports HITL (human-in-the-loop) approval when enabled.
Integrates ChatMemory for rolling conversation context.
"""
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from traccia import observe, get_current_span

from src.agent.graph import build_graph
from src.agent.llm_router import get_llm
from src.agent.tool_adapter import build_tools_for_session, build_sandbox_tool
from src.agent.checkpointer import get_checkpointer
from src.memory.chat_memory import ChatMemory


def _ensure_graph():
    """Lazily build (or rebuild) the agent graph when settings change."""
    dco = st.session_state.dco
    if dco is None:
        return None

    enable_sandbox = st.session_state.get("enable_sandbox", False)
    enable_hitl = st.session_state.get("enable_hitl", False)

    # Rebuild if settings changed
    cache_key = (id(dco), enable_sandbox, enable_hitl)
    if st.session_state.get("_graph_cache_key") == cache_key:
        return st.session_state["compiled_graph"]

    llm = get_llm("reasoning")
    fast_llm = st.session_state.get("_test_fast_llm_override") or get_llm("fast")
    llm_fn = lambda p: fast_llm.invoke(p).content

    tools = build_tools_for_session(
        dco=dco,
        llm_fn=llm_fn,
        enable_sandbox=enable_sandbox,
        sandbox_fix_fn=(lambda code, err: llm_fn(
            f"Fix this Python code.\nCode:\n{code}\nError:\n{err}\n\n"
            "Return ONLY the corrected code, no explanation."
        )) if enable_sandbox else None,
    )

    checkpointer = get_checkpointer()
    graph = build_graph(
        llm=llm,
        tools=tools,
        checkpointer=checkpointer,
        enable_hitl=enable_hitl,
    )

    st.session_state["compiled_graph"] = graph
    st.session_state["_graph_cache_key"] = cache_key
    return graph


def _ensure_memory() -> ChatMemory:
    """Return (or create) the ChatMemory instance for this session."""
    if st.session_state.get("chat_memory") is None:
        st.session_state["chat_memory"] = ChatMemory()
    return st.session_state["chat_memory"]


def render_chat_section():
    st.subheader("AI Co-Pilot")
    st.caption(
        "Ask analytical questions about your data. The agent can call any "
        "analysis tool, generate charts, run custom code (if enabled), and "
        "provide data-driven insights."
    )

    graph = _ensure_graph()
    if graph is None:
        st.info("Upload a dataset first.")
        return

    memory = _ensure_memory()

    # ── render history ────────────────────────────────────────────────
    chat_container = st.container(height=500)

    with chat_container:
        for turn in st.session_state.chat_messages:
            with st.chat_message(turn["role"]):
                st.write(turn["content"])

    # ── HITL: check for pending approval ──────────────────────────────
    if st.session_state.get("enable_hitl", False):
        _handle_hitl(graph, chat_container)

    # ── user input ────────────────────────────────────────────────────
    user_input = st.chat_input("Ask about your data…")

    if user_input:
        st.session_state.chat_messages.append({"role": "user", "content": user_input})
        memory.add("user", user_input)

        with chat_container:
            with st.chat_message("user"):
                st.write(user_input)

            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    response = _invoke_agent(graph, user_input, memory)
                st.write(response)

        memory.add("assistant", response)
        st.session_state.chat_messages.append({"role": "assistant", "content": response})


@observe(name="chat_turn", skip_args=["graph", "memory"])
def _invoke_agent(graph, user_msg: str, memory: ChatMemory) -> str:
    """Run one turn through the LangGraph agent and return the final
    assistant text. Root span of the trace for this turn."""
    get_current_span().set_attribute("session.id", st.session_state.session_id)
    dco = st.session_state.dco
    config = {"configurable": {"thread_id": st.session_state.session_id}}

    # Build the input. The graph's agent_node rebuilds the system prompt
    # from dco.to_prompt_context() each turn, so we just pass messages.
    input_state = {
        "messages": [HumanMessage(content=user_msg)],
        "dco": dco,
    }

    # Inject memory summary as prefix context if available
    summary = memory.as_context()
    if summary:
        input_state["messages"].insert(
            0, HumanMessage(content=f"[Context from earlier conversation]\n{summary}")
        )

    try:
        result = graph.invoke(input_state, config=config)
        # Extract the last AI message
        ai_msgs = [m for m in result["messages"]
                   if isinstance(m, AIMessage) and m.content and not getattr(m, 'tool_calls', None)]
        if ai_msgs:
            return ai_msgs[-1].content
        return "*(no response)*"
    except Exception as e:
        return f"**Agent error:** {e}"


@observe(name="hitl_resume", skip_args=["graph", "config"], skip_result=True)
def _resume_agent(graph, config: dict, approved: bool):
    """Resumes a graph paused at human_approval - its own trace, since the
    original chat_turn span ended when the graph interrupted."""
    from langgraph.types import Command
    get_current_span().set_attribute("session.id", st.session_state.session_id)
    return graph.invoke(Command(resume=approved), config=config)


def _handle_hitl(graph, chat_container):
    """If the graph is paused for human approval, render the pending
    tool calls and approve/reject buttons."""
    config = {"configurable": {"thread_id": st.session_state.session_id}}

    try:
        state = graph.get_state(config)
    except Exception:
        return

    if not state or not state.next or "human_approval" not in state.next:
        return

    # There are pending tool calls to approve
    last_msg = state.values.get("messages", [])[-1] if state.values.get("messages") else None
    if last_msg is None or not hasattr(last_msg, "tool_calls") or not last_msg.tool_calls:
        return

    with chat_container:
        st.warning("🔒 **Agent is requesting approval for tool calls:**")
        for tc in last_msg.tool_calls:
            st.code(f"Tool: {tc['name']}\nArgs: {tc.get('args', {})}", language="yaml")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Approve", type="primary", key="hitl_approve"):
                result = _resume_agent(graph, config, approved=True)
                ai_msgs = [m for m in result["messages"]
                           if isinstance(m, AIMessage) and m.content and not getattr(m, 'tool_calls', None)]
                if ai_msgs:
                    response = ai_msgs[-1].content
                    st.session_state.chat_messages.append({"role": "assistant", "content": response})
                    memory = _ensure_memory()
                    memory.add("assistant", response)
                st.rerun()
        with col2:
            if st.button("❌ Reject", key="hitl_reject"):
                result = _resume_agent(graph, config, approved=False)
                ai_msgs = [m for m in result["messages"]
                           if isinstance(m, AIMessage) and m.content and not getattr(m, 'tool_calls', None)]
                if ai_msgs:
                    response = ai_msgs[-1].content
                    st.session_state.chat_messages.append({"role": "assistant", "content": response})
                    memory = _ensure_memory()
                    memory.add("assistant", response)
                st.rerun()