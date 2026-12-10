"""Bounded usage-only response observer; never modifies or stores model output."""

import json
from typing import Any


class UsageObserver:
    def __init__(self, streaming: bool) -> None:
        self.streaming = streaming
        self.buffer = b''
        self.frame: list[bytes] = []
        self.usage: dict[str, Any] | None = None
        self.disabled = False
        self.has_content = False

    def _json(self, data: bytes) -> None:
        try:
            value = json.loads(data)
        except (ValueError, UnicodeError):
            return
        if not isinstance(value, dict):
            return
        choices = value.get('choices')
        if isinstance(choices, list):
            for choice in choices:
                delta = choice.get('delta') if isinstance(choice, dict) else None
                if isinstance(delta, dict) and isinstance(delta.get('content'), str) and delta['content']:
                    self.has_content = True
        delta = value.get('delta')
        if isinstance(delta, dict) and isinstance(delta.get('text'), str) and delta['text']:
            self.has_content = True
        usage = value.get('usage')
        if not isinstance(usage, dict):
            message = value.get('message')
            usage = message.get('usage') if isinstance(message, dict) else None
        if isinstance(usage, dict):
            # Whitelist numerical billing facts; no text or request payloads.
            self.usage = {**(self.usage or {}), **{key: item for key, item in usage.items()
                if key in {'prompt_tokens', 'completion_tokens', 'total_tokens', 'input_tokens', 'output_tokens',
                           'cache_read_input_tokens', 'cache_creation_input_tokens', 'cost', 'prompt_tokens_details', 'input_tokens_details'}
                and isinstance(item, (int, float, dict))}}

    def feed(self, chunk: bytes) -> None:
        if self.disabled:
            return
        self.buffer += chunk
        if not self.streaming:
            if len(self.buffer) > 1024 * 1024:
                self.disabled, self.buffer = True, b''
            return
        while b'\n' in self.buffer:
            line, self.buffer = self.buffer.split(b'\n', 1)
            line = line.rstrip(b'\r')
            if not line:
                if self.frame:
                    self._json(b'\n'.join(self.frame))
                self.frame = []
            elif line.startswith(b'data:'):
                self.frame.append(line[5:].lstrip())
            if sum(map(len, self.frame)) > 1024 * 1024:
                self.frame = []
                self.disabled = True
                break
        if len(self.buffer) > 1024 * 1024:
            self.disabled, self.buffer = True, b''

    def finish(self) -> None:
        if not self.disabled and not self.streaming:
            self._json(self.buffer)
