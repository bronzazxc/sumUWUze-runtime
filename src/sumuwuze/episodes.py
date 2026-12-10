"""Atomic assistant/tool episodes. Never leave orphaned calls or results."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast

from pydantic import JsonValue

from .models import JsonObject, Protocol


@dataclass
class Call:
    id: str
    name: str
    arguments: JsonValue
    result_indices: list[int] = field(default_factory=list)
    result_parts: list[JsonObject] = field(default_factory=list)

    def arguments_object(self) -> JsonObject:
        value: object = self.arguments
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return {}
        return cast(JsonObject, value) if isinstance(value, dict) else {}


@dataclass
class Episode:
    assistant_index: int
    indices: set[int] = field(default_factory=set)
    calls: list[Call] = field(default_factory=list)
    protected: bool = False


def only_tool_results(message: JsonObject, protocol: Protocol) -> bool:
    if protocol == 'openai':
        return message.get('role') == 'tool'
    content = message.get('content')
    return message.get('role') == 'user' and isinstance(content, list) and bool(content) and all(
        isinstance(part, dict) and part.get('type') == 'tool_result' for part in content)


def episodes(messages: Sequence[JsonObject], protocol: Protocol) -> list[Episode]:
    result: list[Episode] = []
    calls: dict[str, tuple[Episode, Call] | None] = {}
    for index, message in enumerate(messages):
        role = message.get('role')
        content = message.get('content')
        if role == 'assistant':
            episode = Episode(index, {index})
            if protocol == 'openai' and isinstance(content, list):
                episode.protected = any(not isinstance(part, dict) or part.get('type') != 'text' for part in content)
            result.append(episode)
            declared = message.get('tool_calls') if protocol == 'openai' else content
            if isinstance(declared, list):
                for part in declared:
                    if not isinstance(part, dict):
                        episode.protected = True
                        continue
                    if protocol == 'openai':
                        function = part.get('function')
                        if part.get('type') != 'function' or not isinstance(function, dict):
                            episode.protected = True
                            continue
                        ident, name, args = part.get('id'), function.get('name'), function.get('arguments')
                    else:
                        if part.get('type') in {'text', 'thinking', 'redacted_thinking'}:
                            continue
                        if part.get('type') != 'tool_use':
                            episode.protected = True
                            continue
                        ident, name, args = part.get('id'), part.get('name'), part.get('input')
                    if not isinstance(ident, str) or not isinstance(name, str):
                        episode.protected = True
                        continue
                    call = Call(ident, name, args)
                    episode.calls.append(call)
                    if ident in calls:
                        previous = calls[ident]
                        if previous is not None:
                            previous[0].protected = True
                        episode.protected = True
                        calls[ident] = None
                    else:
                        calls[ident] = (episode, call)
            continue
        observed: list[tuple[str, JsonObject]] = []
        if protocol == 'openai' and role == 'tool' and isinstance(message.get('tool_call_id'), str):
            observed.append((cast(str, message['tool_call_id']), message))
        elif protocol == 'anthropic' and role == 'user' and isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get('type') == 'tool_result' and isinstance(part.get('tool_use_id'), str):
                    observed.append((cast(str, part['tool_use_id']), part))
        owners = set()
        for ident, part in observed:
            linked = calls.get(ident)
            if linked is None:
                continue
            episode, call = linked
            if call.result_indices:
                episode.protected = True  # Ambiguous repeated response.
            call.result_indices.append(index)
            call.result_parts.append(part)
            episode.indices.add(index)
            owners.add(episode.assistant_index)
            if part.get('is_error') is True:
                episode.protected = True
            observed_content = part.get('content')
            if isinstance(observed_content, list) and any(
                not isinstance(item, dict) or item.get('type') != 'text' for item in observed_content
            ):
                episode.protected = True
            if not only_tool_results(message, protocol):
                episode.protected = True  # Do not discard user text or attachments.
        if len(owners) > 1:
            for episode in result:
                if episode.assistant_index in owners:
                    episode.protected = True
    for episode in result:
        if any(not call.result_indices for call in episode.calls):
            episode.protected = True
    return result


def recovery_tool(body: JsonObject, protocol: Protocol) -> str | None:
    tools = body.get('tools')
    if not isinstance(tools, list):
        return None
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get('function') if protocol == 'openai' else tool
        if not isinstance(function, dict):
            continue
        name = function.get('name')
        if isinstance(name, str) and (name == 'sumuwuze_restore' or name.endswith('_sumuwuze_restore')):
            return name
    return None
