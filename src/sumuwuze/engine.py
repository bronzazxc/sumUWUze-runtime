"""Stable suffix projection: prepare once before cache insertion, replay forever."""

from copy import deepcopy
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from .models import JsonObject, Projection, ProjectionRecord, ProjectionStats, Protocol, Settings, ToolOutput
from .protocol import canonical, conversation_key, fingerprint, parse_outputs, replace_text, task_text
from .selection import Extract, select_excerpt, valid_extract
from .storage import Archive, Ledger, StateError, text_hash
from .tokenizer import CachedCounter, Counter, LocalTokenizer, RegexCounter


POLICY_VERSION = 'stable-fresh-extract-v1'


class Engine:
    def __init__(self, settings: Settings, counter: Counter | None = None,
                 selector: Callable[[str, str, Path, Settings], Extract | None] = select_excerpt) -> None:
        self.settings = settings
        self.archive = Archive(settings.data_dir / 'outputs')
        self.ledger = Ledger(settings.data_dir)
        self.counter = CachedCounter(counter or (LocalTokenizer(settings.tokenizer_file) if settings.tokenizer_file else RegexCounter()))
        self.selector = selector
        self.checkpoints = None
        if settings.checkpoint_trigger_tokens is not None:
            from .checkpoint import CheckpointController
            from .compact import Compactor

            self.checkpoints = CheckpointController(settings, Compactor(settings, self.archive, self.counter), self.ledger)

    @staticmethod
    def key(output: ToolOutput) -> str:
        # Call context distinguishes branches and reused IDs in other sessions.
        return fingerprint([output.call_prefix_sha256, output.call_id, output.tool_name, output.path[-2:], output.text])

    def propose(self, output: ToolOutput, key: str, query: str) -> ProjectionRecord:
        started = perf_counter()
        digest = text_hash(output.text)
        reason = 'historical_prefix_preserved' if not output.fresh else 'small_or_uncompressible'
        replacement = None
        archive_path = None
        saved = 0
        if output.is_error:
            reason = 'explicit_error_preserved'
        recovering = output.tool_name == 'sumuwuze_restore' or output.tool_name.endswith('_sumuwuze_restore')
        if recovering:
            reason = 'archive_recovery_preserved'
        if output.fresh and not output.is_error and not recovering and len(output.text) >= self.settings.min_output_chars:
            path = self.archive.path(digest)
            extract = self.selector(output.text, query, path, self.settings)
            if extract is not None and not valid_extract(output.text, extract, path, self.settings):
                extract = None
                reason = 'selector_guard_abstained'
            if extract is not None:
                before = self.counter.count(output.text)
                after = self.counter.count(extract.text)
                if after < before * (1 - self.settings.min_savings_ratio):
                    archive_path = str(self.archive.put(output.text))
                    replacement = extract.text
                    saved = before - after
                    reason = 'fresh_recoverable_extract'
        if replacement is not None:
            elapsed = perf_counter() - started
            gain = saved * self.settings.input_usd_per_million / 1_000_000 if self.settings.input_usd_per_million is not None else None
            net_time = saved / self.settings.prefill_tokens_per_second - elapsed if self.settings.prefill_tokens_per_second else None
            if gain is not None and gain <= elapsed * self.settings.cpu_usd_per_second:
                reason, replacement, archive_path, saved = 'cost_gate_abstained', None, None, 0
            elif net_time is not None and net_time <= 0:
                reason, replacement, archive_path, saved = 'latency_gate_abstained', None, None, 0
        return ProjectionRecord(
            key=key, action='COLLAPSE' if replacement is not None else 'KEEP', reason=reason,
            original_sha256=digest, replacement=replacement,
            replacement_sha256=text_hash(replacement) if replacement is not None else None,
            archive_path=archive_path, original_chars=len(output.text),
            projected_chars=len(replacement) if replacement is not None else len(output.text),
            estimated_tokens_saved=saved, policy_version=POLICY_VERSION,
        )

    def project(self, body: JsonObject, protocol: Protocol, session: str | None = None, tenant: str = 'local') -> Projection:
        start = perf_counter()
        outputs = parse_outputs(body, protocol)
        namespace = fingerprint([tenant, protocol, conversation_key(body, session)])
        keys = [self.key(output) for output in outputs]
        found = self.ledger.get_many(namespace, keys)
        query = task_text(body)
        new = [self.propose(output, key, query) for output, key in zip(outputs, keys, strict=True) if key not in found]
        winners = self.ledger.pin_many(namespace, new)
        pinned = {**found, **winners}
        projected = deepcopy(body)
        records = []
        paths = []
        fresh_savings = 0
        for output, key in zip(outputs, keys, strict=True):
            record = pinned[key]
            if record.original_sha256 != text_hash(output.text):
                raise StateError('Pinned projection does not match the original output')
            if record.replacement is not None:
                expected = self.archive.path(record.original_sha256)
                if record.archive_path != str(expected) or not expected.exists():
                    raise StateError('Pinned output archive is missing')
                self.archive.verify(record.original_sha256)
                replace_text(projected, output.path, record.replacement)
                paths.append(record.archive_path)
                if output.fresh and key not in found:
                    fresh_savings += record.estimated_tokens_saved
            records.append(record)
        elapsed = (perf_counter() - start) * 1000
        price = self.settings.input_usd_per_million
        speed = self.settings.prefill_tokens_per_second
        stats = ProjectionStats(
            tokenizer=self.counter.name, outputs_seen=len(outputs), new_outputs=len(new), replayed_outputs=len(found),
            compressed_outputs=sum(record.replacement is not None for record in records),
            estimated_tokens_saved=sum(record.estimated_tokens_saved for record in records),
            original_output_chars=sum(len(output.text) for output in outputs),
            projected_output_chars=sum(record.projected_chars for record in records), planning_ms=elapsed,
            archive_paths=paths,
            fresh_input_savings_estimate_usd=(fresh_savings * price / 1_000_000 - elapsed / 1000 * self.settings.cpu_usd_per_second) if price is not None else None,
            prefill_time_savings_estimate_ms=(fresh_savings / speed * 1000 - elapsed) if speed is not None else None,
        )
        result = Projection(projected, stats, tuple(records))
        return self.checkpoints.project(body, result, protocol, namespace) if self.checkpoints is not None else result
