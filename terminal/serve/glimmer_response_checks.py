"""CPU-safe response checks carried forward from the   Glimmer probe.

The live probe also exercises native slot save/restore endpoints, which are not
available on this PR's ```` base. These response helpers are the part
needed to check that budget truncation and a genuinely empty turn stay distinct.
"""
from __future__ import annotations

import json


def signature(body: bytes | str) -> dict:
    """Capture generated fields used by the /w59 native restore comparison."""
    j = json.loads(body)
    choice = j["choices"][0]
    message = choice["message"]
    usage = j.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "reasoning": message.get("reasoning_content") or "",
        "content": message.get("content") or "",
        "tool_calls": message.get("tool_calls") or [],
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
    }


def nonempty(sig: dict) -> bool:
    """Require generated text and a positive completion count (never empty == empty)."""
    return bool((sig["reasoning"].strip() or sig["content"].strip()) and
                (sig["completion_tokens"] or 0) > 0)
