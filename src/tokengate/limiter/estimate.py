from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from typing import Any

from tokengate.config import PricingConfig

__all__ = [
    "estimate_completion_tokens_from_choices",
    "estimate_content_tokens",
    "estimate_messages_tokens",
    "estimate_prompt_tokens",
    "estimate_text_tokens",
    "estimate_tools_tokens",
    "extract_usage",
    "usage_cost",
]

CHARS_PER_TOKEN = 4
MESSAGE_OVERHEAD = 4
REPLY_PRIMING = 3
IMAGE_TOKENS = 85
AUDIO_TOKENS = 100


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def estimate_content_tokens(content: Any) -> int:
    if isinstance(content, str):
        return estimate_text_tokens(content)
    if not isinstance(content, list):
        return 0
    total = 0
    for part in content:
        if not isinstance(part, Mapping):
            continue
        kind = part.get("type")
        if kind in {"text", "input_text"}:
            total += estimate_text_tokens(str(part.get("text", "")))
        elif kind == "image_url":
            total += IMAGE_TOKENS
        elif kind in {"input_audio", "audio"}:
            total += AUDIO_TOKENS
    return total


def estimate_messages_tokens(messages: Iterable[Mapping[str, Any]]) -> int:
    total = REPLY_PRIMING
    for message in messages:
        total += MESSAGE_OVERHEAD
        total += estimate_content_tokens(message.get("content"))
        for field in ("name", "tool_call_id"):
            value = message.get(field)
            if isinstance(value, str):
                total += estimate_text_tokens(value)
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for call in tool_calls:
                if isinstance(call, Mapping):
                    function = call.get("function")
                    if isinstance(function, Mapping):
                        total += estimate_text_tokens(str(function.get("name", "")))
                        total += estimate_text_tokens(str(function.get("arguments", "")))
        total += 2
    return total


def estimate_tools_tokens(tools: Any) -> int:
    if not tools:
        return 0
    try:
        serialized = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return 0
    return estimate_text_tokens(serialized) + 8


def estimate_prompt_tokens(
    messages: Iterable[Mapping[str, Any]], tools: Any = None
) -> int:
    return estimate_messages_tokens(messages) + estimate_tools_tokens(tools)


def estimate_completion_tokens_from_choices(choices: Any) -> int:
    if not isinstance(choices, list):
        return 0
    total = 0
    for choice in choices:
        if not isinstance(choice, Mapping):
            continue
        message = choice.get("message")
        if not isinstance(message, Mapping):
            continue
        total += estimate_content_tokens(message.get("content"))
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for call in tool_calls:
                if isinstance(call, Mapping):
                    function = call.get("function")
                    if isinstance(function, Mapping):
                        total += estimate_text_tokens(str(function.get("arguments", "")))
    return total


def extract_usage(usage: Any) -> tuple[int, int] | None:
    if not isinstance(usage, Mapping):
        return None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return None
    return prompt, completion


def usage_cost(pricing: PricingConfig, prompt_tokens: int, completion_tokens: int) -> float:
    cost = pricing.cost_usd(prompt_tokens, completion_tokens)
    return max(0.0, float(cost))
