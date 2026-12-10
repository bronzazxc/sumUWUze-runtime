"""Lossless wire parsing: project only text leaves of matched tool results."""

import json
from hashlib import sha256
from typing import cast
from pydantic import JsonValue

from .models import JsonObject, Protocol, ToolOutput


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def wire_bytes(value: object) -> bytes:
    """UTF-8 on the wire; canonical ASCII remains stable for pinned hash keys."""
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def fingerprint(value: object) -> str:
    return sha256(canonical(value)).hexdigest()


def task_text(body: JsonObject) -> str:
    messages = body.get('messages')
    if not isinstance(messages, list):
        return ''
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get('role') != 'user':
            continue
        content = message.get('content')
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [part['text'] for part in content if isinstance(part, dict) and part.get('type') == 'text' and isinstance(part.get('text'), str)]
            if texts:
                return '\n'.join(cast(list[str], texts))
    return ''


def conversation_key(body: JsonObject, explicit: str | None = None) -> str:
    if explicit:
        return fingerprint(['explicit', explicit])
    messages = body.get('messages', [])
    anchor = []
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and message.get('role') in {'system', 'developer', 'user'}:
                anchor.append(message)
                if message.get('role') == 'user':
                    break
    return fingerprint([body.get('system'), anchor])


def parse_outputs(body: JsonObject, protocol: Protocol) -> list[ToolOutput]:
    raw_messages = body.get('messages')
    if not isinstance(raw_messages, list) or not all(isinstance(item, dict) for item in raw_messages):
        raise ValueError('messages must be an array of objects')
    messages = cast(list[JsonObject], raw_messages)

    def only_results(message: JsonObject) -> bool:
        if protocol == 'openai':
            return message.get('role') == 'tool'
        content = message.get('content')
        return message.get('role') == 'user' and isinstance(content, list) and bool(content) and all(
            isinstance(part, dict) and part.get('type') == 'tool_result' for part in content
        )

    tail = len(messages)
    while tail and only_results(messages[tail - 1]):
        tail -= 1
    calls: dict[str, tuple[str, JsonValue, str] | None] = {}
    result: list[ToolOutput] = []
    prefix = sha256(canonical(body.get('system')))
    for index, message in enumerate(messages):
        prefix.update(canonical(message))
        role = message.get('role')
        content = message.get('content')
        if role == 'assistant':
            declared = message.get('tool_calls') if protocol == 'openai' else content
            if isinstance(declared, list):
                for part in declared:
                    if not isinstance(part, dict):
                        continue
                    if protocol == 'openai':
                        function = part.get('function')
                        if part.get('type') != 'function' or not isinstance(function, dict):
                            continue
                        call_id, name, args = part.get('id'), function.get('name'), function.get('arguments')
                    else:
                        if part.get('type') != 'tool_use':
                            continue
                        call_id, name, args = part.get('id'), part.get('name'), part.get('input')
                    if isinstance(call_id, str) and isinstance(name, str):
                        # Ambiguous reused IDs are never rewritten.
                        calls[call_id] = (name, args, prefix.hexdigest()) if call_id not in calls else None
        fields: list[tuple[str, object, tuple[str | int, ...], bool]] = []
        if protocol == 'openai' and role == 'tool' and isinstance(message.get('tool_call_id'), str):
            fields.append((cast(str, message['tool_call_id']), content, ('messages', index, 'content'), False))
        elif protocol == 'anthropic' and role == 'user' and isinstance(content, list):
            for j, part in enumerate(content):
                if isinstance(part, dict) and part.get('type') == 'tool_result' and isinstance(part.get('tool_use_id'), str):
                    fields.append((cast(str, part['tool_use_id']), part.get('content'), ('messages', index, 'content', j, 'content'), part.get('is_error') is True))
        for call_id, value, path, is_error in fields:
            call = calls.get(call_id)
            if call is None:
                continue
            name, args, call_prefix = call
            leaves: list[tuple[str, tuple[str | int, ...]]] = []
            if isinstance(value, str):
                leaves.append((value, path))
            elif isinstance(value, list):
                for j, part in enumerate(value):
                    if isinstance(part, dict) and part.get('type') == 'text' and isinstance(part.get('text'), str):
                        leaves.append((cast(str, part['text']), (*path, j, 'text')))
            for text, location in leaves:
                result.append(ToolOutput(call_id, name, args, text, location, index, call_prefix, index >= tail, is_error))
    return result


def replace_text(body: JsonObject, path: tuple[str | int, ...], text: str) -> None:
    current: object = body
    for component in path[:-1]:
        if isinstance(current, dict) and isinstance(component, str):
            current = current[component]
        elif isinstance(current, list) and isinstance(component, int):
            current = current[component]
        else:
            raise ValueError('Invalid projection path')
    last = path[-1]
    if isinstance(current, dict) and isinstance(last, str):
        current[last] = text
    elif isinstance(current, list) and isinstance(last, int):
        current[last] = text
    else:
        raise ValueError('Invalid projection leaf')
