from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["SSEUsageTracker", "Usage", "merge_stream_options"]

DEFAULT_MAX_LINE_BYTES = 1_048_576
CHARS_PER_TOKEN = 4


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class SSEUsageTracker:
    """Incremental SSE observer that never buffers or rewrites the stream."""

    def __init__(self, max_line_bytes: int = DEFAULT_MAX_LINE_BYTES) -> None:
        self._max_line_bytes = max_line_bytes
        self._buffer = bytearray()
        self._usage: Usage | None = None
        self._done = False
        self._completion_chars = 0

    @property
    def usage(self) -> Usage | None:
        return self._usage

    @property
    def done(self) -> bool:
        return self._done

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._buffer.extend(chunk)
        if len(self._buffer) > self._max_line_bytes * 4:
            self._buffer.clear()
            return
        while True:
            index = self._buffer.find(b"\n")
            if index < 0:
                break
            line = bytes(self._buffer[:index])
            del self._buffer[: index + 1]
            self._handle_line(line)

    def finish(self) -> None:
        if self._buffer:
            line = bytes(self._buffer)
            self._buffer.clear()
            self._handle_line(line)

    def completion_tokens(self, fallback: int = 0) -> int:
        if self._usage is not None:
            return self._usage.completion_tokens
        estimated = math.ceil(self._completion_chars / CHARS_PER_TOKEN)
        return max(fallback, estimated)

    def prompt_tokens(self, fallback: int) -> int:
        if self._usage is not None:
            return self._usage.prompt_tokens
        return fallback

    def _handle_line(self, line: bytes) -> None:
        line = line.rstrip(b"\r")
        if not line.startswith(b"data:"):
            return
        payload = line[len(b"data:") :].strip()
        if not payload:
            return
        if payload == b"[DONE]":
            self._done = True
            return
        if len(payload) > self._max_line_bytes:
            return
        try:
            event = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return
        if not isinstance(event, Mapping):
            return
        usage = event.get("usage")
        if isinstance(usage, Mapping):
            prompt = usage.get("prompt_tokens")
            completion = usage.get("completion_tokens")
            total = usage.get("total_tokens")
            if isinstance(prompt, int) and isinstance(completion, int):
                if not isinstance(total, int):
                    total = prompt + completion
                self._usage = Usage(
                    prompt_tokens=prompt,
                    completion_tokens=completion,
                    total_tokens=total,
                )
        choices = event.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, Mapping):
                    continue
                delta = choice.get("delta")
                if not isinstance(delta, Mapping):
                    continue
                content = delta.get("content")
                if isinstance(content, str):
                    self._completion_chars += len(content)
                reasoning = delta.get("reasoning_content")
                if isinstance(reasoning, str):
                    self._completion_chars += len(reasoning)
                tool_calls = delta.get("tool_calls")
                if isinstance(tool_calls, list):
                    for call in tool_calls:
                        if not isinstance(call, Mapping):
                            continue
                        function = call.get("function")
                        if isinstance(function, Mapping):
                            arguments = function.get("arguments")
                            if isinstance(arguments, str):
                                self._completion_chars += len(arguments)


def merge_stream_options(payload: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(payload)
    if merged.get("stream") is True and "stream_options" not in merged:
        merged["stream_options"] = {"include_usage": True}
    return merged
