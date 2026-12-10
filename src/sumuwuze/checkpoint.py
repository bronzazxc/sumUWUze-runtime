"""Append-only epoch checkpoints and automatic context-pressure control."""

from copy import deepcopy
from time import perf_counter
from typing import cast

from pydantic import JsonValue

from .compact import Compactor
from .compact_models import CompactOptions, CompactStats, EpochRecord
from .models import JsonObject, Projection, Settings, Protocol
from .protocol import fingerprint
from .storage import Ledger, StateError


class CheckpointRequired(RuntimeError):
    def __init__(self, stats: CompactStats) -> None:
        super().__init__(stats.status)
        self.stats = stats


class EpochStore:
    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger
        with ledger.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS epochs (id INTEGER PRIMARY KEY, namespace TEXT, count INTEGER, sha TEXT, counter TEXT, target INTEGER, record TEXT, UNIQUE(namespace,sha,counter,target))')

    def match(self, namespace: str, original: JsonObject) -> EpochRecord | None:
        messages = cast(list[JsonValue], original['messages'])
        with self.ledger.connect() as db:
            rows = list(db.execute('SELECT id,count,sha FROM epochs WHERE namespace=? ORDER BY count DESC,id DESC', (namespace,)))
            seen: dict[int, str] = {}
            for ident, count, sha in rows:
                if count > len(messages):
                    continue
                if count not in seen:
                    seen[count] = fingerprint(messages[:count])
                if seen[count] == sha:
                    raw = db.execute('SELECT record FROM epochs WHERE id=?', (ident,)).fetchone()[0]
                    try:
                        record = EpochRecord.model_validate_json(raw)
                        if record.original_prefix_count != count or record.original_prefix_sha256 != sha or record.namespace != namespace:
                            raise ValueError('Epoch identity changed')
                        return record
                    except ValueError as exc:
                        raise StateError('Checkpoint ledger corrupted') from exc
        return None

    def pin(self, record: EpochRecord) -> EpochRecord:
        with self.ledger.connect() as db:
            db.execute('INSERT OR IGNORE INTO epochs(namespace,count,sha,counter,target,record) VALUES(?,?,?,?,?,?)',
                       (record.namespace, record.original_prefix_count, record.original_prefix_sha256,
                        record.counter, record.target_tokens, record.model_dump_json()))
            value = db.execute('SELECT record FROM epochs WHERE namespace=? AND sha=? AND counter=? AND target=?',
                               (record.namespace, record.original_prefix_sha256, record.counter, record.target_tokens)).fetchone()[0]
            return EpochRecord.model_validate_json(value)


class CheckpointController:
    def __init__(self, settings: Settings, compactor: Compactor, ledger: Ledger) -> None:
        self.settings, self.compactor = settings, compactor
        self.store = EpochStore(ledger)

    def apply(self, record: EpochRecord, flat: JsonObject) -> JsonObject:
        self.compactor.archive.verify(record.memory_sha256)
        result = deepcopy(flat)
        suffix = cast(list[JsonValue], flat['messages'])[record.original_prefix_count:]
        result['messages'] = cast(list[JsonValue], deepcopy([*record.replacement_prefix, *suffix]))
        return result

    def project(self, original: JsonObject, flat: Projection, protocol: Protocol, namespace: str) -> Projection:
        start = perf_counter()
        record = self.store.match(namespace, original)
        current = self.apply(record, flat.body) if record is not None else flat.body
        before = self.compactor.count(current)
        created = False
        trigger = self.settings.checkpoint_trigger_tokens
        if trigger is not None and before >= trigger:
            options = CompactOptions(target_tokens=self.settings.checkpoint_target_tokens,
                                     keep_recent_tokens=self.settings.checkpoint_keep_recent_tokens,
                                     token_units=self.compactor.counter.name)
            # Rebuild from the complete source at each epoch, not from an already
            # lossy summary of a summary. Stable suffix projections remain pinned.
            checkpoint = self.compactor.compact(flat.body, protocol, options, original)
            if checkpoint.stats.status != 'compacted' or checkpoint.stats.memory_archive_sha256 is None:
                raise CheckpointRequired(checkpoint.stats)
            raw_messages = cast(list[JsonValue], original['messages'])
            record = self.store.pin(EpochRecord(namespace=namespace,
                original_prefix_count=checkpoint.raw_prefix_messages,
                original_prefix_sha256=fingerprint(raw_messages[:checkpoint.raw_prefix_messages]),
                replacement_prefix=checkpoint.replacement_prefix,
                memory_sha256=checkpoint.stats.memory_archive_sha256,
                counter=self.compactor.counter.name, target_tokens=options.target_tokens))
            current = self.apply(record, flat.body)
            created = True
        after = self.compactor.count(current)
        if created and after > self.settings.checkpoint_target_tokens:
            # A concurrent request may have pinned a larger memory for the same
            # raw prefix. Never mutate the winning epoch or forward an over-budget
            # winner as though the newly calculated smaller plan had been used.
            raise CheckpointRequired(checkpoint.stats.model_copy(update={
                'status': 'budget_unreachable', 'after_tokens_estimate': after,
                'target_met_in_counter_units': False}))
        stats = flat.stats.model_copy(update={'checkpoint_created': created, 'checkpoint_reused': record is not None and not created,
            'context_before_tokens_estimate': before, 'context_after_tokens_estimate': after,
            'checkpoint_elapsed_ms': (perf_counter()-start)*1000,
            'planning_ms': flat.stats.planning_ms + (perf_counter()-start)*1000})
        return Projection(current, stats, flat.records)
