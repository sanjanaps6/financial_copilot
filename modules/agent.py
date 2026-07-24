"""
agent.py  ·  GenAI Financial Analyst Copilot
============================================
A small tool-calling agent over a local Ollama model.

Instead of stuffing pre-computed context into the prompt (RAG), the model is
given a set of TOOLS and decides which to call, with what arguments; the agent
executes them, feeds the results back, and loops until the model produces a
final answer. This is genuine multi-step reasoning ("compare Q1 vs Q2" → call
compare_periods → answer) rather than a single pass.

Small local models don't always emit clean tool calls, so `run_agent` degrades
gracefully to a caller-supplied `rag_fallback` on any failure or empty result.

The chat function is pluggable (`chat_fn`) so the loop is unit-testable without
a running Ollama.
"""

from __future__ import annotations

import json
import os
from typing import Callable, Optional

import requests

OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://localhost:11434")

SYSTEM_PROMPT = (
    "You are a financial analyst assistant. Answer the user's question about "
    "their finances by calling the provided tools to get real numbers — never "
    "guess or invent figures. Call one or more tools as needed, then give a "
    "concise, direct answer in plain language. Amounts are in Indian Rupees (Rs)."
)


def ollama_chat(messages: list[dict], tools: list[dict], model: str) -> dict:
    """Call Ollama's /api/chat with tools. Returns the assistant message dict."""
    r = requests.post(
        f"{OLLAMA_BASE}/api/chat",
        json={"model": model, "messages": messages, "tools": tools, "stream": False},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["message"]


def _normalise_args(args) -> dict:
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            return json.loads(args)
        except json.JSONDecodeError:
            return {}
    return {}


def run_agent(
    question: str,
    tools: list[dict],
    dispatch: Callable[[str, dict], object],
    model: str,
    chat_fn: Optional[Callable[[list[dict], list[dict], str], dict]] = None,
    rag_fallback: Optional[Callable[[str], str]] = None,
    max_steps: int = 5,
) -> dict:
    """
    tools     : OpenAI-style tool schemas.
    dispatch  : (tool_name, args_dict) -> JSON-serialisable result.
    chat_fn   : override for the LLM call (tests inject a deterministic one).

    Returns {"answer": str, "mode": str, "tools_used": [tool names]}, where
    mode is one of:
      "tool_call" — the model called at least one tool and answered from it
      "direct"    — the model answered without needing a tool
      "fallback"  — tool-calling failed/looped/errored; RAG fallback was used
    This lets the UI show the user how the answer was produced.
    """
    chat = chat_fn or ollama_chat
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    tools_used: list[str] = []

    try:
        for _ in range(max_steps):
            msg = chat(messages, tools, model)
            tool_calls = msg.get("tool_calls") or []

            if not tool_calls:
                answer = (msg.get("content") or "").strip()
                # A real answer shouldn't need to reference tool names in prose.
                # Small local models sometimes *describe* calling a tool instead
                # of actually invoking it (e.g. "I'll call `get_anomalies`") —
                # that is not a valid answer, so nudge once instead of accepting it.
                if answer and "`" not in answer and not answer.lower().startswith("i apologize"):
                    mode = "tool_call" if tools_used else "direct"
                    return {"answer": answer, "mode": mode, "tools_used": tools_used}
                if answer:
                    messages.append({"role": "assistant", "content": answer})
                    messages.append({"role": "user", "content": (
                        "Do not describe which tool you would call, or ask for "
                        "confirmation — call it now using the tool-calling "
                        "mechanism, with no explanation text."
                    )})
                    continue
                break  # empty answer, no tools → fall back

            # record the assistant's tool-call turn, then run each tool
            messages.append({"role": "assistant", "content": msg.get("content", ""),
                             "tool_calls": tool_calls})
            for call in tool_calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                args = _normalise_args(fn.get("arguments", {}))
                tools_used.append(name)
                try:
                    result = dispatch(name, args)
                except Exception as exc:                      # noqa: BLE001
                    result = {"error": f"tool '{name}' failed: {exc}"}
                messages.append({"role": "tool", "name": name,
                                 "content": json.dumps(result, default=str)})
        # loop exhausted or empty answer
    except requests.RequestException:
        pass  # network/Ollama problem → fall back

    if rag_fallback is not None:
        return {"answer": rag_fallback(question), "mode": "fallback", "tools_used": tools_used}
    return {"answer": ("I couldn't complete that with the available tools. "
                       "Try rephrasing, or ask a simpler question."),
            "mode": "fallback", "tools_used": tools_used}
