"""CPU-only whole-history checkpointing, with atomic tool-pair removal.

This operation is an explicit epoch change: unlike stable suffix projection it
may invalidate the provider prefix cache. It never calls a summarizing LLM.
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal, cast

from pydantic import JsonValue

from .compact_models import CompactOptions, CompactResult, CompactStats
from .episodes import Call, Episode, episodes, recovery_tool
from .models import JsonObject, Protocol, Settings
from .protocol import fingerprint, task_text, wire_bytes
from .selection import DIAGNOSTIC, select_excerpt, terms
from .storage import Archive
from .tokenizer import Counter


@dataclass(frozen=True)
class Fact:
    priority: float
    value: JsonObject
    # Store only selected full-text artifacts; the complete bundle is always kept.
    source_text: str | None = None


def result_text(call: Call) -> str:
    texts = []
    for part in call.result_parts:
        content = part.get('content')
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(cast(str, item['text']) for item in content if isinstance(item, dict)
                         and item.get('type') == 'text' and isinstance(item.get('text'), str))
    return '\n'.join(texts)


class Compactor:
    def __init__(self, settings: Settings, archive: Archive, counter: Counter) -> None:
        self.settings, self.archive, self.counter = settings, archive, counter

    def count(self, body: JsonObject) -> int:
        # Exact for the configured counter/serialization, NOT a provider promise.
        return self.counter.count(wire_bytes(body).decode('utf-8'))

    def _boundary(self, messages: list[JsonObject], graph: list[Episode], options: CompactOptions) -> int:
        cut = len(messages)
        if graph:
            cut = graph[max(0, len(graph) - options.keep_recent_assistant_messages)].assistant_index
        total = 0
        for index in range(len(messages) - 1, -1, -1):
            if total >= options.keep_recent_tokens:
                break
            cut = min(cut, index)
            total += self.counter.count(wire_bytes(messages[index]).decode())
        # A retained result must bring its complete assistant episode with it.
        while True:
            crossing = [episode.assistant_index for episode in graph if episode.assistant_index < cut <= max(episode.indices)]
            if not crossing:
                return cut
            cut = min(crossing)

    def _facts(self, old: list[Episode], messages: list[JsonObject], bundle_sha: str,
               query: str, options: CompactOptions) -> tuple[list[Fact], list[JsonObject]]:
        facts: list[Fact] = []
        index_rows: list[JsonObject] = []
        # These are reconstructed REQUESTED versions, not an assertion about disk.
        files: dict[str, tuple[str | None, str, int]] = {}
        query_words = terms(query)
        for line, episode in enumerate(old, 1):
            for call in episode.calls:
                args = call.arguments_object()
                path = next((value for key in ('path', 'filePath', 'file_path', 'target_path')
                             if isinstance(value := args.get(key), str)), None)
                source: JsonObject = {'archive': bundle_sha, 'line': line, 'call_id': call.id}
                row: JsonObject = {'tool': call.name, 'call_id': call.id, 'source': source}
                if path is not None:
                    row['path'] = path
                command = args.get('command') or args.get('cmd')
                if isinstance(command, str):
                    row['command_preview'] = command[:160]
                index_rows.append(row)
                name = call.name.lower().replace('-', '_')
                known_failed = any(part.get('is_error') is True for part in call.result_parts)
                content = args.get('content')
                if path and name in {'write', 'write_file'} and isinstance(content, str) and not known_failed:
                    files[path] = (content, call.id, line)
                elif path and name in {'edit', 'edit_file', 'replace'} and not known_failed:
                    previous = files.get(path)
                    old_text = next((value for key in ('oldString', 'old_string', 'old') if isinstance(value := args.get(key), str)), None)
                    new_text = next((value for key in ('newString', 'new_string', 'new') if isinstance(value := args.get(key), str)), None)
                    if previous is not None:
                        current = previous[0]
                        if current is not None and old_text and new_text is not None and current.count(old_text) == 1:
                            files[path] = (current.replace(old_text, new_text, 1), call.id, line)
                        else:
                            files[path] = (None, call.id, line)
                output = result_text(call)
                if not output:
                    continue
                # Preserve literal diagnostic lines; never invent error resolution.
                diagnostics = [text for text in output.splitlines() if DIAGNOSTIC.search(text)]
                if diagnostics:
                    selected = '\n'.join(diagnostics)
                    if len(selected) > options.max_fact_chars:
                        selected = selected[:options.max_fact_chars] + '\n[Diagnostic excerpt incomplete; restore source]'
                    facts.append(Fact(200 + len(terms(selected) & query_words),
                        {'kind': 'observed_diagnostic_excerpt', 'tool': call.name, 'text': selected, 'source': source}))
                elif len(output) <= 256 and len(terms(output) & query_words):
                    facts.append(Fact(10, {'kind': 'observed_tool_output', 'tool': call.name, 'text': output, 'source': source}))
        for path, (content, call_id, line) in files.items():
            source = {'archive': bundle_sha, 'line': line, 'call_id': call_id}
            inventory: JsonObject = {'kind': 'file_history', 'path': path, 'source': source,
                                    'state': 'requested_version_reconstructed' if content is not None else 'ambiguous_edit_restore_history'}
            index_rows.append(inventory)
            if content is None:
                facts.append(Fact(25 + len(terms(path) & query_words), inventory))
                continue
            from .storage import text_hash

            sha = text_hash(content)
            full_path = self.archive.path(sha)
            priority = 100 + 10 * len(terms(path) & query_words)
            if len(content) <= options.small_file_chars:
                facts.append(Fact(priority, {**inventory, 'text': content, 'file_archive': sha}, content))
            else:
                excerpt = select_excerpt(content, query, full_path, self.settings)
                file_fact: JsonObject = {**inventory, 'file_archive': sha}
                if excerpt is not None:
                    file_fact['text_excerpt'] = excerpt.text
                facts.append(Fact(priority - 40, file_fact, content))
        return facts, index_rows

    @staticmethod
    def _restore_messages(memory_sha: str, memory: str, name: str, protocol: Protocol) -> list[JsonObject]:
        ident = 'call_swz_' + memory_sha[:32]
        args: JsonObject = {'sha256': memory_sha, 'start_line': 1, 'max_lines': 1, 'offset_chars': 0, 'max_chars': 64000}
        result = f'Archive {memory_sha}, lines 1-1 of 1; characters 0-{len(memory)} of selected {len(memory)}:\n{memory}'
        if protocol == 'openai':
            return [{'role': 'assistant', 'content': 'Loading a local extractive checkpoint of earlier tool activity.',
                     'tool_calls': [{'id': ident, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args, separators=(',', ':'))}}]},
                    {'role': 'tool', 'tool_call_id': ident, 'content': result}]
        return [{'role': 'assistant', 'content': [{'type': 'tool_use', 'id': ident, 'name': name, 'input': args}]},
                {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': ident, 'content': result}]}]

    def compact(self, body: JsonObject, protocol: Protocol, options: CompactOptions,
                original_body: JsonObject | None = None) -> CompactResult:
        start = perf_counter()
        if options.token_units is not None and options.token_units != self.counter.name:
            raise ValueError('Compaction budget counter units do not match')
        raw = body.get('messages')
        if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
            raise ValueError('messages must be an array of objects')
        messages = cast(list[JsonObject], raw)
        source_body = original_body or body
        source_messages = source_body.get('messages')
        if not isinstance(source_messages, list) or len(source_messages) != len(messages) or not all(isinstance(item, dict) for item in source_messages):
            raise ValueError('Original source does not align with projected messages')
        originals = cast(list[JsonObject], source_messages)
        before = self.count(body)

        def finish(status: Literal['compacted', 'already_fits', 'budget_unreachable', 'restore_tool_missing'],
                   projected: JsonObject, cut: int = 0, prefix: list[JsonObject] | None = None,
                   archived: int = 0, floor: int = 0, history: str | None = None, index: str | None = None,
                   memory: str | None = None) -> CompactResult:
            after = self.count(projected)
            return CompactResult(body=projected, stats=CompactStats(
                status=status, tokenizer=self.counter.name, before_tokens_estimate=before, after_tokens_estimate=after,
                target_tokens=options.target_tokens, target_met_in_counter_units=after <= options.target_tokens,
                archived_messages=archived, kept_messages=len(cast(list[JsonValue], projected['messages'])),
                protected_floor_tokens_estimate=floor, elapsed_ms=(perf_counter()-start)*1000,
                history_archive_sha256=history, index_archive_sha256=index, memory_archive_sha256=memory),
                raw_prefix_messages=cut, raw_prefix_sha256=fingerprint(messages[:cut]), replacement_prefix=prefix or [])

        if before <= options.target_tokens:
            return finish('already_fits', body)
        name = recovery_tool(body, protocol)
        if name is None:
            return finish('restore_tool_missing', body)
        graph = episodes(messages, protocol)
        cut = self._boundary(messages, graph, options)
        old = [episode for episode in graph if not episode.protected and max(episode.indices) < cut]
        removed = set().union(*(episode.indices for episode in old)) if old else set()
        if not removed:
            return finish('budget_unreachable', body, floor=before)
        copied = deepcopy(body)
        retained = [message for i, message in enumerate(messages[:cut]) if i not in removed]
        first_removed = min(removed)
        insert = sum(i not in removed for i in range(first_removed))
        empty_memory = '{"type":"sumuwuze_checkpoint","facts":[]}'

        def rebuild(memory_text: str, memory_hash: str) -> tuple[JsonObject, list[JsonObject]]:
            prefix = [*retained[:insert], *self._restore_messages(memory_hash, memory_text, name, protocol), *retained[insert:]]
            result = deepcopy({key: value for key, value in copied.items() if key != 'messages'})
            result['messages'] = cast(list[JsonValue], deepcopy([*prefix, *messages[cut:]]))
            return result, prefix

        floor_body, _ = rebuild(empty_memory, '0' * 64)
        floor = self.count(floor_body)
        if floor > options.target_tokens:
            return finish('budget_unreachable', body, floor=floor)
        history_sha = self.archive.put(wire_bytes(source_body).decode()).stem
        source_graph = {episode.assistant_index: episode for episode in episodes(originals, protocol)}
        old_source = [source_graph[episode.assistant_index] for episode in old]
        bundle = '\n'.join(wire_bytes({'indices': sorted(episode.indices), 'messages': [originals[i] for i in sorted(episode.indices)]}).decode() for episode in old_source)
        bundle_sha = self.archive.put(bundle).stem
        facts, index_rows = self._facts(old_source, originals, bundle_sha, task_text(body), options)
        index_sha = self.archive.put('\n'.join(wire_bytes(row).decode() for row in index_rows)).stem
        base: JsonObject = {'type': 'sumuwuze_checkpoint', 'version': 1,
                            'history_archive': history_sha, 'index_archive': index_sha,
                            'scope': 'Earlier completed assistant/tool episodes; user and system messages remain verbatim.',
                            'file_state_notice': 'File versions are reconstructed from requested writes/edits, not verified against disk. Restore or reread before relying on current filesystem state.',
                            'facts': []}
        initial = wire_bytes(base).decode()
        base_body, _ = rebuild(initial, '0' * 64)
        base_count = self.count(base_body)
        selected: list[Fact] = []
        used = base_count + 128  # Conservative allowance for hash/framing changes.
        characters = len(initial)
        for fact in sorted(facts, key=lambda item: -item.priority):
            encoded = wire_bytes(fact.value).decode()
            cost = self.counter.count(wire_bytes({'x': encoded}).decode()) + 32
            if used + cost <= options.target_tokens and characters + len(encoded) + 1 <= options.max_memory_chars:
                selected.append(fact)
                used += cost
                characters += len(encoded) + 1
        while True:
            base['facts'] = [fact.value for fact in selected]
            memory_text = wire_bytes(base).decode()
            memory_sha = fingerprint(memory_text)  # Only a shape placeholder until archived.
            candidate, prefix = rebuild(memory_text, memory_sha)
            if self.count(candidate) <= options.target_tokens:
                break
            if not selected:
                return finish('budget_unreachable', body, floor=base_count)
            selected.pop()
        # Commit originals and the exact recovery view before exposing the checkpoint.
        for fact in selected:
            if fact.source_text is not None:
                self.archive.put(fact.source_text)
        memory_sha = self.archive.put(memory_text).stem
        candidate, prefix = rebuild(memory_text, memory_sha)
        if self.count(candidate) > options.target_tokens:
            return finish('budget_unreachable', body, floor=base_count)
        return finish('compacted', candidate, cut, prefix, len(removed), floor, history_sha, index_sha, memory_sha)
