import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sumuwuze.setup import ConfigPatch, SetupError, connection, effective_config, read_config


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / 'project with spaces'
        self.project.mkdir()
        self.state = self.root / 'private state'
        self.state.mkdir()
        self.patch = ConfigPatch(self.project, self.state)
        self.python = self.root / 'venv with spaces/bin/python'
        self.settings = self.state / 'settings.json'

    def apply(self):
        return self.patch.apply('openrouter', 'http://127.0.0.1:8090/v1', self.python, self.settings)

    def test_jsonc_backups_preserve_exact_bytes_and_unrelated_settings(self):
        folder = self.project / '.opencode'; folder.mkdir()
        path = folder / 'opencode.jsonc'
        raw = b'{\n// retained in the backup\n"providers":{"openrouter":{"settings":{"apiKey":"fixture-not-a-real-key","headers":{"A":"B"}}}},"mcp":{"servers":{"sumuwuze_archive":{"type":"remote","url":"https://example.test/mcp"}}},"permissions":[{"action":"shell","resource":"*","effect":"deny"}],"theme":"dark",\n}\n'
        path.write_bytes(raw); path.chmod(0o640)
        configured = self.apply(); self.assertEqual(configured, path)
        value = read_config(path)
        self.assertEqual(value['providers']['openrouter']['settings']['apiKey'], 'fixture-not-a-real-key')
        self.assertEqual(value['providers']['openrouter']['settings']['headers'], {'A': 'B'})
        self.assertEqual(value['permissions'][0]['action'], 'shell')
        self.assertEqual(value['theme'], 'dark')
        self.assertEqual(value['mcp']['servers']['sumuwuze_archive']['type'], 'remote')
        command = value['mcp']['servers']['sumuwuze_archive_2']['command']
        self.assertEqual(command[0], str(self.python))
        self.assertEqual(command[-2], str(self.settings))
        self.assertTrue(all(Path(command[i]).is_absolute() for i in (0, 4)))
        metadata = json.loads(self.patch.record.read_text())
        backup = Path(metadata['backup'])
        self.assertEqual(backup.read_bytes(), raw)
        self.assertEqual(backup.stat().st_mode & 0o777, 0o600)
        self.patch.restore()
        self.assertEqual(path.read_bytes(), raw)
        self.assertEqual(path.stat().st_mode & 0o777, 0o640)
        self.assertFalse(self.patch.record.exists())

    def test_new_overlay_does_not_change_direct_project_config_and_is_removed(self):
        original = self.project / 'opencode.json'
        raw = b'{"model":"openrouter/example","compaction":{"auto":true},"custom":"keep"}'
        original.write_bytes(raw)
        target = self.apply()
        self.assertEqual(original.read_bytes(), raw)
        self.assertFalse(read_config(target)['compaction']['auto'])
        self.patch.restore()
        self.assertEqual(original.read_bytes(), raw)
        self.assertFalse(target.exists())
        self.assertFalse((self.project / '.opencode').exists())

    def test_interrupted_launch_can_be_recovered_and_repeated(self):
        folder = self.project / '.opencode'; folder.mkdir()
        target = folder / 'opencode.json'; target.write_text('{"theme":"original"}\n')
        original = target.read_bytes()
        self.apply()
        recovered = ConfigPatch(self.project, self.state)
        recovered.restore()
        self.assertEqual(target.read_bytes(), original)
        self.apply(); self.patch.restore()
        self.assertEqual(target.read_bytes(), original)

    def test_external_edits_are_never_overwritten_during_cleanup(self):
        target = self.apply()
        value = read_config(target); value['theme'] = 'edited while running'
        changed = json.dumps(value).encode(); target.write_bytes(changed)
        with self.assertRaises(SetupError):
            self.patch.restore()
        self.assertEqual(target.read_bytes(), changed)
        self.assertTrue(self.patch.record.exists())

    def test_invalid_or_symlinked_config_is_not_overwritten(self):
        folder = self.project / '.opencode'; folder.mkdir()
        target = folder / 'opencode.json'
        target.write_text('{"permissions": "invalid"}')
        original = target.read_bytes()
        with self.assertRaises(SetupError): self.apply()
        self.assertEqual(target.read_bytes(), original)
        self.assertFalse(self.patch.record.exists())
        target.unlink(); external = self.root / 'external.json'; external.write_text('{}')
        target.symlink_to(external)
        with self.assertRaises(SetupError): self.apply()
        self.assertTrue(target.is_symlink())
        self.assertEqual(external.read_text(), '{}')

    def test_jsonc_parser_preserves_urls_and_comment_like_string_values(self):
        target = self.root / 'comments.jsonc'
        target.write_text('{/* block */"url":"https://example.test/a//b", "text":"/*not a comment*/,}", "escaped":"a\\\"//b", "array":[1,2,],//line\n}')
        value = read_config(target)
        self.assertEqual(value['url'], 'https://example.test/a//b')
        self.assertEqual(value['text'], '/*not a comment*/,}')
        self.assertEqual(value['array'], [1, 2])
        target.write_text('{"number":1/* do not join numeric tokens */2}')
        with self.assertRaises(SetupError): read_config(target)
        target.write_text('{"number":NaN}')
        with self.assertRaises(SetupError): read_config(target)

    def test_effective_provider_uses_existing_config_without_copying_credentials(self):
        global_dir = self.root / 'global'; global_dir.mkdir()
        (global_dir / 'opencode.json').write_text(json.dumps({'model':'fixture/mock', 'providers':{'fixture':{'settings':{'baseURL':'https://example.test/v1','apiKey':'fixture'}}}}))
        (self.project / 'opencode.json').write_text('{"theme":"project"}')
        config = effective_config(self.project, global_dir)
        with patch.dict(os.environ, {}, clear=True):
            found = connection(config, None, None, 'http://127.0.0.1:8090/v1')
        self.assertEqual((found.provider, found.upstream), ('fixture', 'https://example.test/v1'))
        target = self.patch.apply(found.provider, 'http://127.0.0.1:8090/v1', self.python, self.settings)
        self.assertNotIn('apiKey', read_config(target)['providers']['fixture']['settings'])
        self.patch.restore()

    def test_proxy_recursion_and_unknown_upstream_are_rejected(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SetupError):
                connection({}, 'unknown', None, 'http://127.0.0.1:8090/v1')
            with self.assertRaises(SetupError):
                connection({}, 'openrouter', 'http://127.0.0.1:8090/v1', 'http://127.0.0.1:8090/v1')
            self.assertEqual(connection({}, None, None, 'http://127.0.0.1:8090/v1').provider, 'openrouter')
