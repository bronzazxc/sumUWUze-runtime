"""OpenAI/Anthropic forwarding gateway. No automatic retries or summarizer calls."""

import asyncio
import hmac
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from hashlib import sha256
from time import perf_counter
from typing import cast

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import TypeAdapter, ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .engine import Engine
from .compact import Compactor
from .compact_models import CompactRequest, CompactResult
from .checkpoint import CheckpointRequired
from .models import JsonObject, Protocol, Settings
from .protocol import canonical, wire_bytes
from .storage import StateError
from .usage import UsageObserver


def reject_constant(value: str) -> None:
    raise ValueError(f'Non-finite JSON constant: {value}')


def make_app(settings: Settings, engine: Engine | None = None, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with httpx.AsyncClient(timeout=settings.timeout_seconds, trust_env=False, transport=transport) as client:
            app.state.client = client
            yield

    app = FastAPI(title='sumUWUze', version='0.1.0', lifespan=lifespan)
    app.state.engine = engine or Engine(settings)
    app.state.compactor = Compactor(settings, app.state.engine.archive, app.state.engine.counter)
    adapter = TypeAdapter(JsonObject)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost', '[::1]'])

    def authorize(request: Request) -> None:
        if settings.local_token and not hmac.compare_digest(request.headers.get('x-sumuwuze-token', '').encode(), settings.local_token.encode()):
            raise HTTPException(401, 'Local proxy token required')

    @app.get('/health')
    async def health() -> dict[str, object]:
        return {'status': 'ok', 'version': '0.1.0', 'external_calls': 'only explicit forwarded requests'}

    @app.post('/v1/context/compact')
    async def compact_context(request: Request, body: CompactRequest) -> CompactResult:
        authorize(request)
        if request.headers.get('content-type', '').split(';')[0].strip() != 'application/json':
            raise HTTPException(415, 'Content-Type must be application/json')
        try:
            return await asyncio.to_thread(app.state.compactor.compact, body.body, body.protocol, body.options)
        except ValueError as exc:
            raise HTTPException(422, 'Invalid compaction request or counter units') from exc
        except (StateError, OSError) as exc:
            raise HTTPException(503, 'Local checkpoint archive unavailable') from exc

    async def forward(request: Request, protocol: Protocol, endpoint: str | None = None) -> StreamingResponse:
        authorize(request)
        if request.headers.get('content-encoding', 'identity') != 'identity':
            raise HTTPException(415, 'Send uncompressed JSON to this local gateway')
        if request.headers.get('content-type', '').split(';')[0].strip() != 'application/json':
            raise HTTPException(415, 'Content-Type must be application/json')
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > settings.max_request_bytes:
                raise HTTPException(413, 'Request exceeds configured size limit')
        try:
            payload = json.loads(raw, parse_constant=reject_constant)
            body = adapter.validate_python(payload, strict=True)
            canonical(body)  # Reject overflowing float literals such as 1e999.
            wire_bytes(body)  # Validate actual UTF-8 before committing any projection.
            if not isinstance(body.get('model'), str) or not body['model']:
                raise ValueError('model must be a nonempty string')
            if 'stream' in body and not isinstance(body['stream'], bool):
                raise ValueError('stream must be boolean')
            credential = request.headers.get('authorization') or request.headers.get('x-api-key') or settings.upstream_api_key or 'anonymous'
            tenant = sha256(credential.encode()).hexdigest()
            projection = await asyncio.to_thread(app.state.engine.project, body, protocol,
                                                  request.headers.get('x-sumuwuze-session'), tenant)
        except CheckpointRequired as exc:
            raise HTTPException(409 if exc.stats.status == 'restore_tool_missing' else 413,
                {'error': 'checkpoint_required', 'status': exc.stats.status,
                 'protected_floor_tokens_estimate': exc.stats.protected_floor_tokens_estimate,
                 'target_tokens': exc.stats.target_tokens, 'tokenizer': exc.stats.tokenizer}) from exc
        except (ValueError, TypeError, UnicodeError, RecursionError, ValidationError) as exc:
            raise HTTPException(400, 'Invalid JSON conversation') from exc
        except (StateError, OSError) as exc:
            raise HTTPException(503, 'Local projection state unavailable; no unpinned fallback was sent') from exc
        headers = {key: value for key, value in request.headers.items()
                   if key.lower() in {'authorization', 'x-api-key', 'anthropic-version', 'anthropic-beta', 'accept', 'http-referer', 'x-title'}}
        headers['content-type'] = 'application/json'
        if settings.upstream_api_key:
            headers['x-api-key' if protocol == 'anthropic' else 'authorization'] = settings.upstream_api_key if protocol == 'anthropic' else f'Bearer {settings.upstream_api_key}'
        client = cast(httpx.AsyncClient, app.state.client)
        url = settings.upstream_url.rstrip('/') + (endpoint or ('/messages' if protocol == 'anthropic' else '/chat/completions'))
        started = perf_counter()
        try:
            outgoing = client.build_request('POST', url, content=wire_bytes(projection.body), headers=headers)
            upstream = await client.send(outgoing, stream=True)
        except httpx.TimeoutException as exc:
            raise HTTPException(504, 'Upstream timeout; the gateway did not retry') from exc
        except httpx.RequestError as exc:
            raise HTTPException(502, 'Upstream connection failed; the gateway did not retry') from exc
        observer = UsageObserver(body.get('stream') is True)
        forwarded_headers = {key: value for key, value in upstream.headers.items()
                             if key in {'content-type', 'retry-after', 'x-request-id', 'request-id', 'cache-control'}
                             or key.startswith(('x-ratelimit-', 'anthropic-ratelimit-'))}
        forwarded_headers['x-sumuwuze-estimated-tokens-saved'] = str(projection.stats.estimated_tokens_saved)
        forwarded_headers['x-sumuwuze-planning-ms'] = f'{projection.stats.planning_ms:.3f}'
        forwarded_headers['x-sumuwuze-checkpoint'] = 'created' if projection.stats.checkpoint_created else 'reused' if projection.stats.checkpoint_reused else 'none'
        if projection.stats.context_after_tokens_estimate is not None:
            forwarded_headers['x-sumuwuze-context-before-estimate'] = str(projection.stats.context_before_tokens_estimate)
            forwarded_headers['x-sumuwuze-context-after-estimate'] = str(projection.stats.context_after_tokens_estimate)
            forwarded_headers['x-sumuwuze-counter'] = projection.stats.tokenizer

        async def chunks() -> AsyncIterator[bytes]:
            first_byte_ms = None
            first_content_ms = None
            complete = False
            try:
                async for chunk in upstream.aiter_bytes():
                    if first_byte_ms is None:
                        first_byte_ms = (perf_counter() - started) * 1000
                    observer.feed(chunk)
                    if first_content_ms is None and observer.has_content:
                        first_content_ms = (perf_counter() - started) * 1000
                    yield chunk
                observer.finish()
                complete = True
            finally:
                await upstream.aclose()
                event = {'protocol': protocol, 'model': body['model'], 'status': upstream.status_code,
                         'complete': complete, 'upstream_first_byte_ms': first_byte_ms,
                         'upstream_first_content_ms': first_content_ms,
                         'upstream_total_ms': (perf_counter() - started) * 1000,
                         'projection': projection.stats.model_dump(exclude={'archive_paths'}), 'provider_usage': observer.usage}
                try:
                    await asyncio.to_thread(app.state.engine.ledger.event, event)
                except (StateError, OSError):
                    # Usage telemetry must not corrupt an already forwarded response.
                    pass

        return StreamingResponse(chunks(), status_code=upstream.status_code, headers=forwarded_headers)

    @app.post('/v1/chat/completions')
    async def openai(request: Request) -> StreamingResponse:
        return await forward(request, 'openai')

    @app.post('/v1/messages')
    async def anthropic(request: Request) -> StreamingResponse:
        return await forward(request, 'anthropic')

    @app.post('/v1/messages/count_tokens')
    async def count_tokens(request: Request) -> StreamingResponse:
        return await forward(request, 'anthropic', '/messages/count_tokens')

    @app.get('/v1/models')
    async def models(request: Request) -> StreamingResponse:
        authorize(request)
        headers = {key: value for key, value in request.headers.items() if key.lower() in {'authorization', 'x-api-key', 'accept'}}
        if settings.upstream_api_key:
            headers['authorization'] = 'Bearer ' + settings.upstream_api_key
        client = cast(httpx.AsyncClient, app.state.client)
        try:
            outgoing = client.build_request('GET', settings.upstream_url.rstrip('/') + '/models', headers=headers, params=request.query_params)
            upstream = await client.send(outgoing, stream=True)
        except httpx.TimeoutException as exc:
            raise HTTPException(504, 'Upstream model discovery timeout') from exc
        except httpx.RequestError as exc:
            raise HTTPException(502, 'Upstream model discovery unavailable') from exc

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(chunks(), status_code=upstream.status_code,
                                 headers={'content-type': upstream.headers.get('content-type', 'application/json')})

    return app
