import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from sumuwuze.mcp import RestoreServer
from sumuwuze.models import Settings
from sumuwuze.opencode import load_session, requests
from sumuwuze.replay import evaluate
from sumuwuze.storage import Archive
from test_engine import output_text


class IntegrationTests(unittest.TestCase):
    def test_mcp_handshake_range_read_rejects_traversal_and_preserves_stdout_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(data_dir=Path(directory))
            archive = Archive(settings.data_dir / 'outputs')
            path = archive.put('first\nsecond\nthird\n')
            server = RestoreServer(settings)
            self.assertIn('error', server.dispatch({'jsonrpc': '2.0', 'id': 0, 'method': 'tools/list'}))
            frames = [{'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-03-26'}},
                      {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
                      {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'},
                      {'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call', 'params': {'name': 'sumuwuze_restore', 'arguments': {'sha256': path.stem, 'start_line': 2, 'max_lines': 1}}},
                      {'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call', 'params': {'name': 'sumuwuze_restore', 'arguments': {'sha256': '../../etc/passwd'}}}]
            incoming = io.StringIO(''.join(json.dumps(frame) + '\n' for frame in frames))
            outgoing = io.StringIO()
            server.serve(incoming, outgoing)
            replies = [json.loads(line) for line in outgoing.getvalue().splitlines()]
            self.assertEqual([frame['id'] for frame in replies], [1, 2, 3, 4])
            self.assertIn('\nsecond\n', replies[2]['result']['content'][0]['text'])
            self.assertFalse(replies[2]['result']['isError'])
            self.assertTrue(replies[3]['result']['isError'])

    def test_sqlite_both_storage_formats_and_causal_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / 'opencode.sqlite'
            with closing(sqlite3.connect(database)) as db, db:
                db.execute('CREATE TABLE session_v2(id TEXT,directory TEXT)')
                db.execute('CREATE TABLE session_message(id TEXT,session_id TEXT,type TEXT,seq INTEGER,data TEXT)')
                db.execute('CREATE TABLE session_part(message_id TEXT,ordinal INTEGER,data TEXT)')
                for sid, separate in [('inline', False), ('parts', True)]:
                    db.execute('INSERT INTO session_v2 VALUES(?,?)', (sid, '/example'))
                    rows = [('u', 'user', {'text': 'Find parse_uri'}),
                            ('a1', 'assistant', {'content': [{'type': 'tool', 'id': 'tool1', 'name': 'read', 'state': {'status': 'completed', 'input': {'path': 'a.py'}, 'content': [{'type': 'text', 'text': output_text()}]}}]}),
                            ('a2', 'assistant', {'content': [{'type': 'text', 'text': 'Done'}], 'tokens': {'input': 123}}),
                            ('u2', 'user', {'text': 'Future goal must not change earlier decisions'}),
                            ('a3', 'assistant', {'content': [{'type': 'text', 'text': 'Acknowledged'}]})]
                    for seq, (ident, kind, body) in enumerate(rows):
                        if separate and kind == 'assistant':
                            for ordinal, part in enumerate(body['content']):
                                db.execute('INSERT INTO session_part VALUES(?,?,?)', (sid + ident, ordinal, json.dumps(part)))
                            body = {**body, 'content': []}
                        db.execute('INSERT INTO session_message VALUES(?,?,?,?,?)', (sid + ident, sid, kind, seq, json.dumps(body)))
            for sid in ('inline', 'parts'):
                session = load_session(database, sid)
                packets = list(requests(session))
                self.assertEqual(len(packets), 3)
                self.assertNotIn('Future goal', json.dumps(packets[1][0]))
                self.assertEqual(packets[1][0]['messages'][-1]['role'], 'tool')
                report = evaluate(session, Settings(), root / ('report-' + sid))
                self.assertEqual(report['broken_cached_prefixes'], 0)
                self.assertGreater(report['cumulative_token_reduction'], 0)
