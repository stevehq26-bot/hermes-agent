"""Regression tests for Steve OS compatibility on Hermes v0.18."""

from types import SimpleNamespace

import agent.codex_runtime as codex_runtime
import tools.approval as approval
from agent.image_routing import decide_image_input_mode
from agent.transports.codex_app_server_session import CodexAppServerSession
from agent.turn_context import _memory_review_is_available
from hermes_cli.runtime_provider import _wants_codex_app_server_runtime


class _FakeCodexClient:
    def __init__(self) -> None:
        self.requests = []

    def initialize(self, **_kwargs):
        return {}

    def request(self, method, params=None, timeout=None):
        self.requests.append((method, params or {}, timeout))
        return {"thread": {"id": "thread-steveos"}}


def test_profile_codex_home_prefers_explicit_home(monkeypatch):
    monkeypatch.setenv("HERMES_HOME", "/profiles/mothership")
    monkeypatch.setenv("CODEX_HOME", "/profiles/mothership/custom-codex")
    assert codex_runtime._profile_codex_home() == "/profiles/mothership/custom-codex"


def test_profile_codex_home_defaults_inside_hermes_profile(monkeypatch):
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.setenv("HERMES_HOME", "/profiles/mothership")
    assert codex_runtime._profile_codex_home() == "/profiles/mothership/codex"


def test_thread_start_includes_profile_developer_instructions():
    client = _FakeCodexClient()
    session = CodexAppServerSession(
        cwd="/tmp",
        developer_instructions="You are Mothership.",
        client_factory=lambda **_kwargs: client,
    )

    assert session.ensure_started() == "thread-steveos"
    assert client.requests == [
        (
            "thread/start",
            {"cwd": "/tmp", "developerInstructions": "You are Mothership."},
            15,
        )
    ]


def test_codex_apps_elicitation_uses_hermes_approval_and_redacts_secret():
    calls = []

    def approve(command, description, *, allow_permanent):
        calls.append((command, description, allow_permanent))
        return "once"

    session = CodexAppServerSession(approval_callback=approve)
    action = session._decide_mcp_elicitation(
        {"serverName": "codex_apps", "token": "sk-test-steve-secret"}
    )

    assert action == "accept"
    assert calls[0][0] == "MCP connector request: codex_apps"
    assert "sk-test-steve-secret" not in calls[0][1]
    assert calls[0][2] is False


def test_non_hermes_mcp_elicitation_fails_closed():
    session = CodexAppServerSession(approval_callback=lambda *_args, **_kwargs: "once")
    assert session._decide_mcp_elicitation({"serverName": "unknown"}) == "decline"


def test_codex_app_server_forces_text_image_routing_in_auto_mode():
    cfg = {"model": {"openai_runtime": "codex_app_server"}}
    assert decide_image_input_mode("openai-codex", "gpt-5.5", cfg) == "text"


def test_runtime_provider_recognizes_codex_app_server_without_api_key():
    cfg = {"openai_runtime": "codex_app_server"}
    assert _wants_codex_app_server_runtime("openai-codex", cfg)
    assert not _wants_codex_app_server_runtime("anthropic", cfg)


def test_codex_app_server_can_run_memory_review_without_direct_memory_tool():
    agent = SimpleNamespace(valid_tool_names=set(), api_mode="codex_app_server")
    assert _memory_review_is_available(agent)


def test_gateway_approval_wrapper_maps_native_decision(monkeypatch):
    token = approval.set_current_session_key("steveos-test")
    monkeypatch.setitem(approval._gateway_notify_cbs, "steveos-test", lambda _payload: None)
    monkeypatch.setattr(
        approval,
        "_await_gateway_decision",
        lambda *_args, **_kwargs: {"resolved": True, "choice": "once"},
    )
    try:
        assert approval.request_gateway_approval("connect", "approve connector") == "once"
    finally:
        approval.reset_current_session_key(token)
