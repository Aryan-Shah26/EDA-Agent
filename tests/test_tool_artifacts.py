"""
Tools built by tool_adapter return (summary, artifact): the LLM-facing
ToolMessage.content is a short summary, ToolMessage.artifact is the full
result dict for the UI.
"""
import pytest
from langchain_core.messages import ToolMessage

import src.bootstrap  # noqa: F401
from src.config import CONFIG
from src.agent.tool_adapter import build_tools_for_session, build_sandbox_tool


def _call(tool, args=None):
    return tool.invoke({"type": "tool_call", "name": tool.name, "args": args or {}, "id": "c1"})


def test_registry_tool_returns_summary_and_artifact(sample_dco):
    tool = next(t for t in build_tools_for_session(sample_dco) if t.name == "box_plots")
    msg = _call(tool)
    assert isinstance(msg, ToolMessage)
    assert msg.artifact["type"] == "altair_boxplots"
    assert len(msg.content) <= 2000 and "median" in msg.content


@pytest.fixture
def roomy_sandbox(monkeypatch):
    """The default 50 MB RSS watchdog is below a bare pandas import, so the
    runner kills itself before executing anything. Raise it for tests that
    need the subprocess to actually run user code."""
    monkeypatch.setattr(CONFIG.sandbox, "max_memory_mb", 512)


def test_sandbox_tool_artifact_shape(sample_dco, roomy_sandbox):
    msg = _call(build_sandbox_tool(sample_dco), {"code": "result = int(df.shape[0])"})
    assert msg.artifact["type"] == "sandbox_result"
    assert msg.artifact["success"] is True and msg.artifact["code"].startswith("result")
    assert "100" in msg.content


def test_sandbox_violation_is_reported(sample_dco):
    msg = _call(build_sandbox_tool(sample_dco), {"code": "import os"})
    assert msg.artifact["success"] is False and "security" in msg.content.lower()


def test_sandbox_text_is_capped_but_artifact_is_complete(sample_dco, roomy_sandbox):
    msg = _call(build_sandbox_tool(sample_dco), {"code": "result = list(range(2000))"})
    assert len(msg.content) <= 2000
    assert "truncated" in msg.content
    assert msg.artifact["result"] == list(range(2000))


def test_sandbox_artifact_carries_self_corrected_code(sample_dco, roomy_sandbox):
    tool = build_sandbox_tool(sample_dco, fix_fn=lambda code, feedback: "result = 1")
    msg = _call(tool, {"code": "result = undefined_name"})
    assert msg.artifact["success"] is True
    assert msg.artifact["code"] == "result = 1"
