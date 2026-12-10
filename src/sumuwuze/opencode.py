"""Read-only OpenCode import. Supports inline and separately stored parts."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from pydantic import JsonValue, TypeAdapter

from .models import JsonObject


@dataclass(frozen=True)
class Session:
    id: str
    directory: str
    messages: tuple[JsonObject, ...]


def load_session(database: Path, session_id: str) -> Session:
    uri = database.resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute('PRAGMA query_only=ON')
        connection.execute('BEGIN')
        row = connection.execute('SELECT directory FROM session_v2 WHERE id=?', (session_id,)).fetchone()
        if row is None:
            raise ValueError('Session not found')
        messages = []
        for ident, kind, payload in connection.execute('SELECT id,type,data FROM session_message WHERE session_id=? ORDER BY seq', (session_id,)):
            data = TypeAdapter(JsonObject).validate_json(payload)
            if kind == 'assistant':
                parts: list[JsonValue] = [TypeAdapter(JsonObject).validate_json(part[0]) for part in connection.execute('SELECT data FROM session_part WHERE message_id=? ORDER BY ordinal', (ident,))]
                if parts:
                    data['content'] = parts
            messages.append({'id': ident, 'type': kind, **data})
    return Session(session_id, row[0], tuple(messages))


def requests(session: Session) -> Iterator[tuple[JsonObject, JsonObject | None]]:
    """Reconstruct historical request boundaries; not OpenCode's hidden prompts.

    Responses/tool results are appended AFTER yielding the request which caused
    them. No future user goals/results leak into the compression decision.
    """
    messages: list[JsonValue] = []
    for record in session.messages:
        kind = record.get('type')
        if kind in {'user', 'system', 'synthetic', 'skill'} and isinstance(record.get('text'), str):
            messages.append({'role': 'system' if kind == 'system' else 'user', 'content': record['text']})
        elif kind == 'assistant':
            usage = record.get('tokens')
            if messages:
                yield {'model': 'replay-only', 'messages': list(messages)}, usage if isinstance(usage, dict) else None
            content = record.get('content')
            if not isinstance(content, list):
                continue
            parts = [part for part in content if isinstance(part, dict)]
            text = '\n'.join(cast(str, part['text']) for part in parts if part.get('type') == 'text' and isinstance(part.get('text'), str))
            tools = [part for part in parts if part.get('type') == 'tool' and isinstance(part.get('state'), dict)]
            if not text and not tools:
                continue
            assistant: JsonObject = {'role': 'assistant', 'content': text or None}
            calls: list[JsonValue] = []
            results: list[JsonValue] = []
            for tool in tools:
                state = cast(JsonObject, tool['state'])
                if state.get('status') in {'running', 'streaming'}:
                    continue
                args = state.get('input')
                calls.append({'id': tool.get('id'), 'type': 'function', 'function': {'name': tool.get('name'),
                    'arguments': args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
                output = state.get('content')
                texts = [cast(str, part['text']) for part in output if isinstance(part, dict) and part.get('type') == 'text' and isinstance(part.get('text'), str)] if isinstance(output, list) else []
                if state.get('error'):
                    texts.append(json.dumps(state['error'], ensure_ascii=False))
                results.append({'role': 'tool', 'tool_call_id': tool.get('id'), 'content': '\n'.join(texts)})
            if calls:
                assistant['tool_calls'] = calls
            messages.extend([assistant, *results])
