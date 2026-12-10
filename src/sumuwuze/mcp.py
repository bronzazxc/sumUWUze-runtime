"""Minimal read-only MCP stdio archive recovery. No provider/LLM calls."""

import json
import sys
from typing import Annotated, TextIO

from pydantic import Field, ValidationError

from .models import Settings, StrictModel
from .storage import Archive, StateError


class RestoreArguments(StrictModel):
    sha256: Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')]
    start_line: Annotated[int, Field(ge=1)] = 1
    max_lines: Annotated[int, Field(ge=1, le=400)] = 200
    offset_chars: Annotated[int, Field(ge=0)] = 0
    max_chars: Annotated[int, Field(ge=1, le=64000)] = 32000


class RestoreServer:
    def __init__(self, settings: Settings) -> None:
        self.archive = Archive(settings.data_dir / 'outputs')
        self.initialized = False
        self.ready = False

    def dispatch(self, message: object) -> dict[str, object] | None:
        if not isinstance(message, dict) or message.get('jsonrpc') != '2.0':
            return {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'Invalid JSON-RPC request'}}
        if 'id' not in message:
            if message.get('method') == 'notifications/initialized' and self.initialized:
                self.ready = True
            return None
        ident, method = message['id'], message.get('method')
        if not (ident is None or type(ident) in (str, int)):
            return {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'Invalid request id'}}
        result: object
        if method == 'initialize':
            self.initialized = True
            result = {'protocolVersion': '2025-03-26', 'capabilities': {'tools': {}},
                      'serverInfo': {'name': 'sumuwuze-archive', 'version': '0.1.0'},
                      'instructions': 'Restore omitted tool output by its SHA-256 archive filename. This server is read-only.'}
        elif method == 'ping':
            result = {}
        elif not self.ready:
            return {'jsonrpc': '2.0', 'id': ident, 'error': {'code': -32002, 'message': 'Server not initialized'}}
        elif method == 'tools/list':
            result = {'tools': [{'name': 'sumuwuze_restore', 'description': 'Read exact archived tool output, with bounded line ranges. The sha256 is the filename in a sumUWUze extract.',
                                 'inputSchema': RestoreArguments.model_json_schema(), 'annotations': {'readOnlyHint': True, 'destructiveHint': False}}]}
        elif method == 'tools/call':
            try:
                params = message.get('params', {})
                if not isinstance(params, dict) or params.get('name') != 'sumuwuze_restore':
                    raise ValueError('Unknown tool')
                args = RestoreArguments.model_validate(params.get('arguments', {}))
                lines = self.archive.read(args.sha256).splitlines(keepends=True)
                if args.start_line > len(lines):
                    raise ValueError('Line range starts beyond the archive')
                selected = lines[args.start_line - 1:args.start_line - 1 + args.max_lines]
                section = ''.join(selected)
                text = section[args.offset_chars:args.offset_chars + args.max_chars]
                result = {'content': [{'type': 'text', 'text': f'Archive {args.sha256}, lines {args.start_line}-{args.start_line + len(selected) - 1} of {len(lines)}; characters {args.offset_chars}-{args.offset_chars + len(text)} of selected {len(section)}:\n{text}'}], 'isError': False}
            except (ValueError, OSError, StateError, ValidationError):
                result = {'content': [{'type': 'text', 'text': 'Archive or line range unavailable. Supply the original SHA-256 and a bounded valid range.'}], 'isError': True}
        else:
            return {'jsonrpc': '2.0', 'id': ident, 'error': {'code': -32601, 'message': 'Method not found'}}
        return {'jsonrpc': '2.0', 'id': ident, 'result': result}

    def handle(self, payload: object) -> dict[str, object] | list[dict[str, object]] | None:
        if isinstance(payload, list) and payload:
            responses = [response for message in payload if (response := self.dispatch(message)) is not None]
            return responses or None
        return self.dispatch(payload)

    def serve(self, incoming: TextIO = sys.stdin, outgoing: TextIO = sys.stdout) -> None:
        for line in incoming:
            response: dict[str, object] | list[dict[str, object]] | None
            if len(line) > 1024 * 1024:
                response = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Message too large'}}
            else:
                try:
                    response = self.handle(json.loads(line))
                except ValueError:
                    response = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Invalid JSON'}}
            if response is not None:
                outgoing.write(json.dumps(response, ensure_ascii=False) + '\n')
                outgoing.flush()
