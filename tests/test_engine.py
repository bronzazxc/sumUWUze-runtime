import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from contextlib import closing

from sumuwuze.engine import Engine
from sumuwuze.models import Settings
from sumuwuze.protocol import canonical, parse_outputs
from sumuwuze.storage import StateError
from sumuwuze.protocol import wire_bytes
from sumuwuze.cli import settings_from_environment
from unittest.mock import patch
import os


def output_text():
    return ('environment ready\n' + ''.join(f'progress packet {i}: processed successfully\n' for i in range(250))
            + 'def parse_uri(raw):\n    return decode_uri(raw)\n'
            + 'Warning: optional dependency missing\n'
            + ''.join(f'progress packet {i}: processed successfully\n' for i in range(250, 500))
            + 'result: completed\n')


def packet(text=None):
    return {'model': 'test-model', 'stream': False, 'temperature': 0.0,
            'messages': [{'role': 'system', 'content': 'Do not change public APIs.'},
                         {'role': 'user', 'content': 'Fix parse_uri and retain all warnings.'},
                         {'role': 'assistant', 'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': {'name': 'read', 'arguments': '{"filePath":"server.py"}'}}]},
                         {'role': 'tool', 'tool_call_id': 'call_1', 'content': output_text() if text is None else text}],
            'tools': [{'type': 'function', 'function': {'name': 'read', 'parameters': {'type': 'object'}}}]}


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.settings = Settings(data_dir=Path(self.directory.name))
        self.engine = Engine(self.settings)

    def test_compresses_fresh_output_preserving_request_and_recoverable_exact_original(self):
        original = packet()
        before = canonical(original)
        result = self.engine.project(original, 'openai')
        self.assertEqual(canonical(original), before)
        self.assertEqual(result.body['messages'][:3], original['messages'][:3])
        self.assertEqual(result.body['tools'], original['tools'])
        self.assertEqual(result.body['temperature'], 0.0)
        excerpt = result.body['messages'][3]['content']
        self.assertIn('def parse_uri(raw):', excerpt)
        self.assertIn('Warning: optional dependency missing', excerpt)
        self.assertIn('result: completed', excerpt)
        self.assertLess(len(excerpt), len(output_text()) // 2)
        self.assertEqual(self.engine.archive.read(result.records[0].original_sha256), output_text())
        self.assertEqual(result.stats.compressed_outputs, 1)
        self.assertIsNone(result.stats.fresh_input_savings_estimate_usd)

    def test_pinned_prefix_is_identical_across_restart_new_task_and_policy_settings(self):
        original = packet()
        first = self.engine.project(original, 'openai')
        extended = deepcopy(original)
        extended['messages'].extend([{'role': 'assistant', 'content': 'Done.'}, {'role': 'user', 'content': 'Now investigate database performance instead.'}])
        restarted = Engine(self.settings.model_copy(update={'max_excerpt_chars': 500, 'head_lines': 1}))
        second = restarted.project(extended, 'openai')
        self.assertEqual(second.body['messages'][:4], first.body['messages'])
        self.assertEqual(second.stats.new_outputs, 0)
        self.assertEqual(second.stats.replayed_outputs, 1)

    def test_historical_unknown_output_is_pinned_keep_even_on_later_rewind(self):
        old = packet()
        old['messages'].append({'role': 'assistant', 'content': 'Already sent to provider.'})
        first = self.engine.project(old, 'openai')
        self.assertEqual(first.body, old)
        self.assertEqual(first.records[0].reason, 'historical_prefix_preserved')
        rewind = self.engine.project(packet(), 'openai')
        self.assertEqual(rewind.body, packet())

    def test_parallel_tools_and_anthropic_attachments_errors_signatures_preserved(self):
        body = {'model': 'test', 'max_tokens': 100, 'system': [{'type': 'text', 'text': 'Keep constraints', 'cache_control': {'type': 'ephemeral'}}],
                'messages': [{'role': 'user', 'content': 'Find parse_uri'},
                    {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'private', 'signature': 'opaque'},
                        {'type': 'tool_use', 'id': 'a', 'name': 'read', 'input': {'path': 'a.py'}},
                        {'type': 'tool_use', 'id': 'b', 'name': 'shell', 'input': {'command': 'test'}}]},
                    {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'a', 'content': [
                        {'type': 'text', 'text': output_text(), 'cache_control': {'type': 'ephemeral'}},
                        {'type': 'image', 'source': {'type': 'base64', 'data': 'unchanged'}}]},
                        {'type': 'tool_result', 'tool_use_id': 'b', 'is_error': True, 'content': output_text()}]}]}
        result = self.engine.project(body, 'anthropic')
        self.assertEqual(result.body['system'], body['system'])
        self.assertEqual(result.body['messages'][1], body['messages'][1])
        self.assertEqual(result.body['messages'][2]['content'][1], body['messages'][2]['content'][1])
        projected = result.body['messages'][2]['content'][0]['content']
        self.assertEqual(projected[1], body['messages'][2]['content'][0]['content'][1])
        self.assertEqual(projected[0]['cache_control'], {'type': 'ephemeral'})
        self.assertLess(len(projected[0]['text']), len(output_text()))

    def test_unmatched_outputs_minified_data_and_diagnostic_overflow_abstain(self):
        for value in ('x' * 10000, 'Error: fatal\n' * 1000):
            result = self.engine.project(packet(value), 'openai')
            self.assertEqual(result.body, packet(value))
        unmatched = packet()
        unmatched['messages'][3]['tool_call_id'] = 'missing'
        self.assertEqual(self.engine.project(unmatched, 'openai').body, unmatched)

    def test_corrupted_archive_or_plan_fails_closed(self):
        first = self.engine.project(packet(), 'openai')
        Path(first.records[0].archive_path).write_text('corrupted')
        with self.assertRaises(StateError):
            self.engine.project(packet(), 'openai')
        # A separate namespace allows testing ledger validation independently.
        other = self.engine.project(packet('x\n' * 5000), 'openai', session='other')
        with closing(sqlite3.connect(self.engine.ledger.path)) as db, db:
            row = db.execute('SELECT namespace,key,record FROM projections WHERE key=?', (other.records[0].key,)).fetchone()
            data = json.loads(row[2]); data['replacement'] = 'tampered'
            db.execute('UPDATE projections SET record=? WHERE namespace=? AND key=?', (json.dumps(data), row[0], row[1]))
        with self.assertRaises(StateError):
            self.engine.project(packet('x\n' * 5000), 'openai', session='other')

    def test_parallel_commit_uses_the_same_winning_representation(self):
        engines = [Engine(self.settings), Engine(self.settings)]
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda engine: engine.project(packet(), 'openai'), engines))
        self.assertEqual(results[0].body, results[1].body)

    def test_cost_and_latency_gates_abstain_for_bad_assumptions(self):
        settings = self.settings.model_copy(update={'input_usd_per_million': 0.0, 'cpu_usd_per_second': 1.0})
        result = Engine(settings).project(packet(), 'openai', session='zero-priced')
        self.assertEqual(result.records[0].reason, 'cost_gate_abstained')
        self.assertEqual(result.body, packet())
        settings = self.settings.model_copy(update={'prefill_tokens_per_second': 1e15})
        result = Engine(settings).project(packet(), 'openai', session='fast-prefill')
        self.assertEqual(result.records[0].reason, 'latency_gate_abstained')

    def test_default_skips_small_output_and_wire_utf8_is_lossless(self):
        original = packet('normal progress\n' * 300)
        result = self.engine.project(original, 'openai')
        self.assertEqual(result.body, original)
        self.assertEqual(result.stats.compressed_outputs, 0)
        value = {'text': 'Русский текст 中文 ' * 100}
        self.assertEqual(json.loads(wire_bytes(value)), value)
        self.assertLess(len(wire_bytes(value)), len(canonical(value)))

    def test_config_paths_are_relative_to_config_not_process_directory(self):
        path = Path(self.directory.name) / 'config' / 'settings.json'
        path.parent.mkdir()
        path.write_text(json.dumps({'data_dir': '../shared-state'}))
        with patch.dict(os.environ, {}, clear=True):
            settings = settings_from_environment(path)
        self.assertEqual(settings.data_dir, (path.parent / '../shared-state').resolve())

    def test_numeric_fact_beats_navigation_and_selector_cannot_invent_text(self):
        text = 'header\n' + 'unrelated log event\n' * 200 + '[Widget Version Wiki](https://example.test/widget/version)\n\n'
        text += 'unrelated log event\n' * 200 + 'Widget requires version 7.42 or newer.\n\n'
        text += 'Required disk space: 17 GB.\n\n' + 'unrelated log event\n' * 200 + 'end\n'
        body = packet(text)
        body['messages'][1]['content'] = 'Extract the minimum Widget version and required disk space.'
        result = self.engine.project(body, 'openai')
        excerpt = result.body['messages'][-1]['content']
        self.assertIn('7.42', excerpt)
        self.assertIn('17 GB', excerpt)
        self.assertLess(len(excerpt), len(text) // 2)
        from sumuwuze.selection import Extract
        malicious = lambda original, query, archive, settings: Extract('invented version 999', 1, 1, 1, (0,))
        guarded = Engine(self.settings, selector=malicious).project(packet(), 'openai', session='untrusted-selector')
        self.assertEqual(guarded.body, packet())
        self.assertEqual(guarded.records[0].reason, 'selector_guard_abstained')
