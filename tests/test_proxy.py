import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from sumuwuze.engine import Engine
from sumuwuze.models import Settings
from sumuwuze.server import make_app
from sumuwuze.usage import UsageObserver
from test_engine import packet


async def inline(function, *args):
    return function(*args)


class ProxyTests(unittest.IsolatedAsyncioTestCase):
    async def test_checkpoint_route_and_automatic_pressure_control(self):
        from test_compact import history
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(data_dir=Path(directory), upstream_url='http://upstream.test/v1',
                checkpoint_trigger_tokens=16000, checkpoint_target_tokens=12000,
                checkpoint_keep_recent_tokens=500)
            seen = []
            def upstream(request):
                seen.append(json.loads(request.content))
                return httpx.Response(200, json={'choices': []})
            app = make_app(settings, transport=httpx.MockTransport(upstream))
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
                    with patch('sumuwuze.server.asyncio.to_thread', side_effect=inline):
                        manual = await client.post('/v1/context/compact', json={'body': history(),
                            'options': {'target_tokens': 12000, 'keep_recent_tokens': 500}})
                        self.assertEqual(manual.status_code, 200)
                        self.assertEqual(manual.json()['stats']['external_summary_calls'], 0)
                        self.assertEqual(len(seen), 0)
                        first = await client.post('/v1/chat/completions', json=history())
                        second = await client.post('/v1/chat/completions', json=history())
                        self.assertEqual(first.headers['x-sumuwuze-checkpoint'], 'created')
                        self.assertEqual(second.headers['x-sumuwuze-checkpoint'], 'reused')
                        self.assertEqual(seen[0], seen[1])
                        missing = history(); missing['tools'] = []
                        blocked = await client.post('/v1/chat/completions', json=missing,
                            headers={'x-sumuwuze-session': 'missing-recovery'})
                        self.assertEqual(blocked.status_code, 409)
                        self.assertEqual(len(seen), 2)

    async def test_real_route_forwards_compressed_body_and_exact_sse_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(data_dir=Path(directory), upstream_url='http://upstream.test/v1')
            seen = []
            wire = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: {"usage":{"prompt_tokens":123,"completion_tokens":2}}\n\ndata: [DONE]\n\n'

            def upstream(request):
                seen.append(request)
                return httpx.Response(200, content=wire, headers={'content-type': 'text/event-stream', 'x-request-id': 'test'})

            app = make_app(settings, transport=httpx.MockTransport(upstream))
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
                    body = packet(); body['stream'] = True
                    with patch('sumuwuze.server.asyncio.to_thread', side_effect=inline):
                        response = await client.post('/v1/chat/completions', json=body, headers={'authorization': 'Bearer caller-token', 'x-sumuwuze-session': 'session'})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, wire)
            self.assertEqual(str(seen[0].url), 'http://upstream.test/v1/chat/completions')
            self.assertEqual(seen[0].headers['authorization'], 'Bearer caller-token')
            self.assertNotIn('x-sumuwuze-session', seen[0].headers)
            projected = json.loads(seen[0].content)
            self.assertLess(len(projected['messages'][3]['content']), len(body['messages'][3]['content']))
            self.assertGreater(int(response.headers['x-sumuwuze-estimated-tokens-saved']), 0)

    async def test_invalid_requests_auth_and_upstream_errors_are_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            count = 0

            def upstream(request):
                nonlocal count
                count += 1
                return httpx.Response(429, content=b'{"error":"limited"}', headers={'content-type': 'application/json', 'retry-after': '5'})

            settings = Settings(data_dir=Path(directory), upstream_url='http://upstream.test/v1', local_token='local')
            app = make_app(settings, transport=httpx.MockTransport(upstream))
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
                    self.assertEqual((await client.post('/v1/chat/completions', json=packet())).status_code, 401)
                    headers = {'x-sumuwuze-token': 'local', 'content-type': 'application/json'}
                    for invalid in (b'{"model":"m","messages":[],"temperature":NaN}', b'{"model":"m","messages":[],"temperature":1e999}', b'{"messages":[]}'):
                        result = await client.post('/v1/chat/completions', content=invalid, headers=headers)
                        self.assertEqual(result.status_code, 400)
                    with patch('sumuwuze.server.asyncio.to_thread', side_effect=inline):
                        result = await client.post('/v1/chat/completions', json=packet(), headers=headers)
                    self.assertEqual(result.status_code, 429)
                    self.assertEqual(result.headers['retry-after'], '5')
                    self.assertEqual(result.content, b'{"error":"limited"}')
            self.assertEqual(count, 1)

    def test_usage_observer_handles_split_frames_and_anthropic_usage(self):
        observer = UsageObserver(True)
        wire = b'data: {"type":"message_start","message":{"usage":{"input_tokens":20}}}\r\n\r\ndata: {"usage":{"output_tokens":3}}\n\n'
        for byte in wire:
            observer.feed(bytes([byte]))
        observer.finish()
        self.assertEqual(observer.usage, {'input_tokens': 20, 'output_tokens': 3})

    async def test_anthropic_route_preserves_signatures_and_uses_correct_auth(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(data_dir=Path(directory), upstream_url='http://anthropic.test/v1', upstream_api_key='fixture-key')
            seen = []

            def upstream(request):
                seen.append(request)
                return httpx.Response(200, json={'type': 'message', 'content': [{'type': 'text', 'text': 'ok'}], 'usage': {'input_tokens': 100, 'output_tokens': 1}})

            app = make_app(settings, transport=httpx.MockTransport(upstream))
            body = {'model': 'fixture', 'max_tokens': 32, 'messages': [
                {'role': 'user', 'content': 'Read fixture'},
                {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'opaque', 'signature': 'signed'}, {'type': 'tool_use', 'id': 'tool1', 'name': 'read', 'input': {'path': 'fixture'}}]},
                {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'tool1', 'content': 'x\n' * 10000}]}]}
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
                    with patch('sumuwuze.server.asyncio.to_thread', side_effect=inline):
                        response = await client.post('/v1/messages', json=body, headers={'anthropic-version': '2023-06-01'})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(seen[0].headers['x-api-key'], 'fixture-key')
            self.assertEqual(str(seen[0].url), 'http://anthropic.test/v1/messages')
            sent = json.loads(seen[0].content)
            self.assertEqual(sent['messages'][1], body['messages'][1])
            self.assertLess(len(sent['messages'][2]['content'][0]['content']), len(body['messages'][2]['content'][0]['content']))

    async def test_discovery_and_anthropic_count_use_the_configured_upstream(self):
        with tempfile.TemporaryDirectory() as directory:
            seen = []

            def upstream(request):
                seen.append((request.method, request.url.path))
                return httpx.Response(200, json={'data': [{'id': 'fixture'}]} if request.method == 'GET' else {'input_tokens': 42})

            app = make_app(Settings(data_dir=Path(directory), upstream_url='http://upstream.test/v1'), transport=httpx.MockTransport(upstream))
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
                    response = await client.get('/v1/models')
                    self.assertEqual(response.json(), {'data': [{'id': 'fixture'}]})
                    with patch('sumuwuze.server.asyncio.to_thread', side_effect=inline):
                        response = await client.post('/v1/messages/count_tokens', json={'model': 'fixture', 'messages': [{'role': 'user', 'content': 'hello'}]})
                    self.assertEqual(response.json(), {'input_tokens': 42})
            self.assertEqual(seen, [('GET', '/v1/models'), ('POST', '/v1/messages/count_tokens')])
