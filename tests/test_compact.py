import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from sumuwuze.compact import Compactor
from sumuwuze.compact_models import CompactOptions
from sumuwuze.engine import Engine
from sumuwuze.episodes import episodes
from sumuwuze.models import Settings
from sumuwuze.protocol import canonical


def history():
    messages = [{'role': 'system', 'content': 'Constraint: never change the public API.'},
                {'role': 'user', 'content': 'Build a parser. Retain the exact marker USER_CONSTRAINT_271828.'}]
    for index in range(12):
        content = ('def parse_uri(raw):\n    return raw\n' if index == 0 else 'line of old requested source\n' * 300)
        args = {'path': 'parser.py' if index == 0 else f'file_{index}.py', 'content': content}
        messages.extend([{'role': 'assistant', 'tool_calls': [{'id': f'call_{index}', 'type': 'function', 'function': {'name': 'write', 'arguments': json.dumps(args)}}]},
                         {'role': 'tool', 'tool_call_id': f'call_{index}', 'content': 'write completed'}])
    messages.append({'role': 'user', 'content': 'Next request must still retain USER_CONSTRAINT_271828.'})
    return {'model': 'fixture', 'messages': messages, 'tools': [{'type': 'function', 'function': {'name': 'archive_sumuwuze_restore', 'parameters': {'type': 'object'}}}]}


class CompactionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.settings = Settings(data_dir=Path(self.directory.name))
        self.engine = Engine(self.settings)
        self.compactor = Compactor(self.settings, self.engine.archive, self.engine.counter)

    def test_whole_episodes_and_arguments_compact_to_budget_with_originals_recoverable(self):
        body = history()
        original = canonical(body)
        options = CompactOptions(target_tokens=12000, keep_recent_tokens=500)
        result = self.compactor.compact(body, 'openai', options)
        self.assertEqual(result.stats.status, 'compacted')
        self.assertLessEqual(result.stats.after_tokens_estimate, options.target_tokens)
        self.assertGreater(result.stats.archived_messages, 0)
        self.assertEqual(canonical(body), original)
        user_before = [message for message in body['messages'] if message['role'] in ('user', 'system')]
        user_after = [message for message in result.body['messages'] if message['role'] in ('user', 'system')]
        self.assertEqual(user_before, user_after)
        self.assertEqual(json.loads(self.engine.archive.read(result.stats.history_archive_sha256)), body)
        graph = episodes(result.body['messages'], 'openai')
        self.assertTrue(all(call.result_indices for episode in graph for call in episode.calls))
        memory = json.loads(self.engine.archive.read(result.stats.memory_archive_sha256))
        self.assertEqual(memory['type'], 'sumuwuze_checkpoint')
        self.assertTrue(any(fact.get('path') == 'parser.py' and 'def parse_uri' in fact.get('text', '') for fact in memory['facts']))
        # Recovered material must not immediately be shortened again.
        projected = self.engine.project(result.body, 'openai')
        self.assertEqual(projected.body, result.body)

    def test_protected_floor_and_missing_restore_never_claim_success(self):
        body = history()
        no_restore = deepcopy(body)
        no_restore['tools'] = []
        result = self.compactor.compact(no_restore, 'openai', CompactOptions(target_tokens=5000, keep_recent_tokens=500))
        self.assertEqual(result.stats.status, 'restore_tool_missing')
        self.assertEqual(result.body, no_restore)
        body['messages'][0]['content'] *= 2000
        result = self.compactor.compact(body, 'openai', CompactOptions(target_tokens=1000, keep_recent_tokens=0))
        self.assertEqual(result.stats.status, 'budget_unreachable')
        self.assertFalse(result.stats.target_met_in_counter_units)
        self.assertEqual(result.body, body)

    def test_pending_calls_and_anthropic_explicit_errors_remain_atomic(self):
        messages = [{'role': 'user', 'content': 'Exact user instruction'},
                    {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'old', 'signature': 'signed'}, {'type': 'tool_use', 'id': 'failed', 'name': 'shell', 'input': {'command': 'test'}}]},
                    {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'failed', 'is_error': True, 'content': 'Error: retain this'}]},
                    {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'pending', 'name': 'write', 'input': {'content': 'x' * 30000}}]}]
        graph = episodes(messages, 'anthropic')
        self.assertTrue(all(episode.protected for episode in graph))

    def test_recovery_output_is_never_recompressed(self):
        body = {'model': 'fixture', 'messages': [
            {'role': 'assistant', 'tool_calls': [{'id': 'restore', 'type': 'function', 'function': {'name': 'archive_sumuwuze_restore', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'restore', 'content': 'Restored exact source\n' * 2000}]}
        result = self.engine.project(body, 'openai')
        self.assertEqual(result.body, body)
        self.assertEqual(result.records[0].reason, 'archive_recovery_preserved')

    def test_epoch_survives_restart_append_and_branch_without_rewriting_prefix(self):
        settings = self.settings.model_copy(update={'checkpoint_trigger_tokens': 16000,
            'checkpoint_target_tokens': 12000, 'checkpoint_keep_recent_tokens': 500})
        body = history()
        engine = Engine(settings)
        first = engine.project(body, 'openai', 'epoch-test')
        self.assertTrue(first.stats.checkpoint_created)
        self.assertLessEqual(first.stats.context_after_tokens_estimate, 12000)
        later = deepcopy(body)
        later['messages'].append({'role': 'user', 'content': 'A new requirement, after the checkpoint.'})
        replay = Engine(settings).project(later, 'openai', 'epoch-test')
        self.assertTrue(replay.stats.checkpoint_reused)
        self.assertEqual(replay.body['messages'][:-1], first.body['messages'])
        branch = deepcopy(body)
        branch['messages'][1]['content'] = 'Different branch constraint'
        changed = engine.project(branch, 'openai', 'epoch-test')
        self.assertTrue(changed.stats.checkpoint_created)
        self.assertIn('Different branch constraint', canonical(changed.body).decode())

    def test_automatic_checkpoint_without_restore_fails_closed(self):
        from sumuwuze.checkpoint import CheckpointRequired

        settings = self.settings.model_copy(update={'checkpoint_trigger_tokens': 16000,
            'checkpoint_target_tokens': 12000, 'checkpoint_keep_recent_tokens': 500})
        body = history()
        body['tools'] = []
        with self.assertRaises(CheckpointRequired) as caught:
            Engine(settings).project(body, 'openai', 'missing-recovery')
        self.assertEqual(caught.exception.stats.status, 'restore_tool_missing')

    def test_second_epoch_uses_full_original_and_missing_memory_fails_closed(self):
        from sumuwuze.storage import StateError
        settings = self.settings.model_copy(update={'checkpoint_trigger_tokens': 16000,
            'checkpoint_target_tokens': 12000, 'checkpoint_keep_recent_tokens': 500})
        engine = Engine(settings)
        body = history()
        first = engine.project(body, 'openai', 'second-epoch')
        expanded = deepcopy(body)
        for i in range(12, 24):
            expanded['messages'].extend([
                {'role': 'assistant', 'tool_calls': [{'id': f'call_{i}', 'type': 'function',
                    'function': {'name': 'write', 'arguments': json.dumps({'path': f'new_{i}.py', 'content': 'new source line\n' * 300})}}]},
                {'role': 'tool', 'tool_call_id': f'call_{i}', 'content': 'written'}])
        second = engine.project(expanded, 'openai', 'second-epoch')
        self.assertTrue(second.stats.checkpoint_created)
        memory_result = next(m['content'] for m in second.body['messages']
                             if m.get('role') == 'tool' and 'sumuwuze_checkpoint' in str(m.get('content')))
        memory = json.loads(memory_result.split('\n', 1)[1])
        self.assertEqual(json.loads(engine.archive.read(memory['history_archive'])), expanded)
        # A missing immutable memory cannot silently fall back to a rewritten prefix.
        from sumuwuze.protocol import fingerprint, conversation_key
        namespace = fingerprint(['local', 'openai', conversation_key(expanded, 'second-epoch')])
        record = engine.checkpoints.store.match(namespace, expanded)
        engine.archive.path(record.memory_sha256).unlink()
        with self.assertRaises((StateError, OSError)):
            Engine(settings).project(expanded, 'openai', 'second-epoch')

    def test_multimodal_episodes_are_protected(self):
        messages = [
            {'role': 'assistant', 'content': [{'type': 'image_url', 'image_url': {'url': 'fixture'}}]},
            {'role': 'assistant', 'tool_calls': [{'id': 'image', 'type': 'function', 'function': {'name': 'read', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'image', 'content': [{'type': 'image_url', 'image_url': {'url': 'fixture'}}]}]
        self.assertTrue(all(episode.protected for episode in episodes(messages, 'openai')))
