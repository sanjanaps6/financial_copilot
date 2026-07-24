"""Agent loop tests (deterministic fake chat_fn — no Ollama needed)."""

from modules.agent import run_agent


TOOLS = [{"type": "function", "function": {"name": "get_metrics",
          "description": "x", "parameters": {"type": "object", "properties": {}}}}]


def test_agent_calls_tool_then_answers():
    """Model asks for a tool, we run it, model answers using the result."""
    calls = {"n": 0}

    def fake_chat(messages, tools, model):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"function": {"name": "get_metrics", "arguments": {}}}]}
        assert any(m["role"] == "tool" for m in messages)
        return {"role": "assistant", "content": "Your savings rate is 78.5%."}

    def dispatch(name, args):
        assert name == "get_metrics"
        return {"savings_rate": 78.5}

    r = run_agent("what is my savings rate?", TOOLS, dispatch, "m", chat_fn=fake_chat)
    assert r["answer"] == "Your savings rate is 78.5%."
    assert r["mode"] == "tool_call"                 # a tool was actually used
    assert r["tools_used"] == ["get_metrics"]
    assert calls["n"] == 2


def test_agent_direct_answer_no_tools():
    def fake_chat(messages, tools, model):
        return {"role": "assistant", "content": "Hello!"}
    r = run_agent("hi", TOOLS, lambda n, a: {}, "m", chat_fn=fake_chat)
    assert r["answer"] == "Hello!"
    assert r["mode"] == "direct"               # answered without needing a tool
    assert r["tools_used"] == []


def test_agent_falls_back_on_empty():
    def fake_chat(messages, tools, model):
        return {"role": "assistant", "content": ""}   # never produces an answer
    r = run_agent("x", TOOLS, lambda n, a: {}, "m", chat_fn=fake_chat,
                  rag_fallback=lambda q: "FALLBACK")
    assert r["answer"] == "FALLBACK"
    assert r["mode"] == "fallback"


def test_agent_falls_back_on_tool_error():
    def fake_chat(messages, tools, model):
        # keep asking for a tool that always errors; loop exhausts → fallback
        return {"role": "assistant", "content": "",
                "tool_calls": [{"function": {"name": "boom", "arguments": {}}}]}

    def dispatch(name, args):
        raise ValueError("kaboom")

    r = run_agent("x", TOOLS, dispatch, "m", chat_fn=fake_chat,
                  rag_fallback=lambda q: "FALLBACK", max_steps=2)
    assert r["answer"] == "FALLBACK"
    assert r["mode"] == "fallback"
    assert r["tools_used"] == ["boom", "boom"]     # attempted twice before giving up


def test_agent_nudges_then_falls_back_when_model_narrates_instead_of_calling():
    """Reproduces the real observed bug: a small model describes calling a tool
    in prose ('I'll call `get_anomalies`') instead of actually invoking it.
    That must NOT be accepted as a final answer — it should be nudged, and
    fall back to RAG if it keeps happening."""
    def fake_chat(messages, tools, model):
        return {"role": "assistant", "content":
                "I'll need to call `get_anomalies` to check that."}
    r = run_agent("how many anomalies?", TOOLS, lambda n, a: {}, "m",
                  chat_fn=fake_chat, rag_fallback=lambda q: "FALLBACK", max_steps=3)
    assert r["answer"] == "FALLBACK"
    assert r["mode"] == "fallback"


def test_agent_recovers_after_nudge():
    """If the model narrates once but then calls the tool properly after the
    nudge, the agent should succeed without falling back, mode='tool_call'."""
    calls = {"n": 0}

    def fake_chat(messages, tools, model):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"role": "assistant", "content": "I'll call `get_metrics`."}
        if calls["n"] == 2:
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"function": {"name": "get_metrics", "arguments": {}}}]}
        return {"role": "assistant", "content": "Savings rate is 45.2%."}

    r = run_agent("what's my savings rate?", TOOLS, lambda n, a: {"savings_rate": 45.2},
                  "m", chat_fn=fake_chat, rag_fallback=lambda q: "FALLBACK", max_steps=5)
    assert r["answer"] == "Savings rate is 45.2%."
    assert r["mode"] == "tool_call"
    assert r["tools_used"] == ["get_metrics"]
