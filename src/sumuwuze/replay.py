"""Causal local replay measuring stable prefixes, token estimates and CPU time."""

import json
import math
import statistics
from pathlib import Path
from time import perf_counter
from typing import cast

from pydantic import JsonValue

from .engine import Engine
from .models import JsonObject, Settings
from .opencode import Session, requests
from .protocol import canonical
from .tokenizer import Counter


def message_costs(body: JsonObject, counter: Counter) -> list[int]:
    messages = body.get('messages')
    if not isinstance(messages, list):
        return []
    def content_cost(content: JsonValue) -> int:
        if isinstance(content, str):
            return counter.count(content)
        if isinstance(content, list):
            return sum(counter.count(cast(str, part['text'])) for part in content
                       if isinstance(part, dict) and part.get('type') == 'text' and isinstance(part.get('text'), str))
        return 0

    costs = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        count = content_cost(message.get('content'))
        calls = message.get('tool_calls')
        if isinstance(calls, list):
            for call in calls:
                function = call.get('function') if isinstance(call, dict) else None
                if isinstance(function, dict):
                    count += content_cost(function.get('name')) + content_cost(function.get('arguments'))
        costs.append(count)
    return costs


def common_prefix(previous: list[JsonValue], current: list[JsonValue]) -> int:
    count = 0
    for before, after in zip(previous, current):
        if before != after:
            break
        count += 1
    return count


def evaluate(session: Session, settings: Settings, output: Path) -> dict[str, object]:
    if output.exists():
        raise FileExistsError('Use a new report directory; initial state must be empty')
    output.mkdir(mode=0o700, parents=True)
    settings = settings.model_copy(update={'data_dir': output / 'state'})
    engine = Engine(settings)
    previous_original: list[JsonValue] = []
    previous_projected: list[JsonValue] = []
    baseline_total = projected_total = 0
    baseline_uncached = projected_uncached = 0
    rows = []
    broken = 0
    last_request: JsonObject | None = None
    last_projection: JsonObject | None = None
    for index, (body, native_usage) in enumerate(requests(session)):
        start = perf_counter()
        projected = engine.project(body, 'openai', session.id)
        elapsed = (perf_counter() - start) * 1000
        original_messages = cast(list[JsonValue], body['messages'])
        projected_messages = cast(list[JsonValue], projected.body['messages'])
        shared = common_prefix(previous_original, original_messages)
        stable = previous_projected[:shared] == projected_messages[:shared]
        broken += not stable
        # Per-message token counts avoid re-tokenizing large identical history.
        # This is not a provider tokenizer/framing or an exact billing estimate.
        original_costs = message_costs(body, engine.counter)
        projected_costs = message_costs(projected.body, engine.counter)
        baseline = sum(original_costs)
        compact = sum(projected_costs)
        base_new = sum(original_costs[shared:])
        comp_new = sum(projected_costs[shared:])
        baseline_total += baseline
        projected_total += compact
        baseline_uncached += base_new
        projected_uncached += comp_new
        rows.append({'request_idx': index, 'original_tokens_estimate': baseline, 'projected_tokens_estimate': compact,
                     'uncached_original_tokens_estimate': base_new, 'uncached_projected_tokens_estimate': comp_new,
                     'prefix_stable': stable, 'shared_messages': shared, 'projection_ms': elapsed,
                     'stats': projected.stats.model_dump(exclude={'archive_paths'}), 'native_usage_original_only': native_usage})
        previous_original = original_messages
        previous_projected = projected_messages
        last_request, last_projection = body, projected.body
    timings = sorted(cast(float, row['projection_ms']) for row in rows)
    report: dict[str, object] = {
        'session_id': session.id, 'directory': session.directory, 'requests': len(rows), 'tokenizer': engine.counter.name,
        'cumulative_original_tokens_estimate': baseline_total, 'cumulative_projected_tokens_estimate': projected_total,
        'cumulative_token_reduction': 1 - projected_total / max(1, baseline_total),
        'new_prefix_original_tokens_estimate': baseline_uncached, 'new_prefix_projected_tokens_estimate': projected_uncached,
        'broken_cached_prefixes': broken,
        'latency': {'p50_ms': statistics.median(timings) if timings else 0,
                    'p95_ms': timings[max(0, math.ceil(.95 * len(timings)) - 1)] if timings else 0,
                    'max_ms': max(timings, default=0), 'total_ms': sum(timings)},
        'last_original_tokens_estimate': rows[-1]['original_tokens_estimate'] if rows else 0,
        'last_projected_tokens_estimate': rows[-1]['projected_tokens_estimate'] if rows else 0,
        'limits': ['Counterfactual local replay, not an actual provider run', 'No model answer quality or billing benefit is proven by this report',
                   'OpenCode hidden prompts/framing/reasoning are not reconstructed', 'Counts cover separately tokenized content and function arguments, excluding API framing',
                   'Common-prefix model ignores cache blocks, expiry and provider-generated completion cache',
                   'Archived originals are included in local storage, not prompt token counts'], 'measurements': rows,
    }
    if settings.input_usd_per_million is not None and settings.cached_input_usd_per_million is not None:
        regular, cached = settings.input_usd_per_million, settings.cached_input_usd_per_million
        original_cost = (baseline_uncached * regular + (baseline_total - baseline_uncached) * cached) / 1e6
        projected_cost = (projected_uncached * regular + (projected_total - projected_uncached) * cached) / 1e6
        report['illustrative_cost_model_NOT_PROVIDER_BILL'] = {'original': original_cost, 'projected': projected_cost,
            'difference': original_cost - projected_cost, 'prices_assumed_per_million_counter_units': {'input': regular, 'cached': cached}}
    if last_request is not None:
        (output / 'last-original.json').write_bytes(canonical(last_request))
        (output / 'last-projected.json').write_bytes(canonical(last_projection))
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report
