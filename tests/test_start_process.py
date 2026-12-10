"""Exercise real proxy startup and cleanup with an offline stand-in for the TUI."""
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


FAKE = '''#!/usr/bin/env python3
import json, os, sys, urllib.request
from pathlib import Path
if '--help' in sys.argv:
    print('OpenCode fixture --standalone'); sys.exit(0)
root = Path(sys.argv[-1])
config = json.loads((root / '.opencode/opencode.json').read_text())
url = config['providers']['openrouter']['settings']['baseURL'].removesuffix('/v1')
with urllib.request.urlopen(url + '/health') as response:
    assert json.load(response)['status'] == 'ok'
command = config['mcp']['servers']['sumuwuze_archive']['command']
assert Path(command[0]).is_absolute() and Path(command[4]).is_absolute()
(root / 'client-report.json').write_text(json.dumps({'args':sys.argv[1:], 'endpoint':url, 'command':command}))
sys.exit(int(os.environ.get('FAKE_EXIT', '0')))
'''


class StartProcessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / 'code with spaces'; self.project.mkdir()
        self.bin = self.root / 'bin'; self.bin.mkdir()
        executable = self.bin / 'opencode'; executable.write_text(FAKE); executable.chmod(0o755)
        self.state = self.root / 'state'
        self.env = {**os.environ, 'PATH':str(self.bin) + os.pathsep + os.environ.get('PATH',''),
            'PYTHONPATH':str(Path(__file__).resolve().parents[1] / 'src'), 'XDG_CONFIG_HOME':str(self.root / 'config')}
        for key in ('SUMUWUZE_UPSTREAM_URL','SUMUWUZE_DATA_DIR','SUMUWUZE_LOCAL_TOKEN'):
            self.env.pop(key, None)
        self.command = [sys.executable,'-m','sumuwuze','start',str(self.project),'--state-dir',str(self.state)]

    def test_proxy_starts_and_original_config_survives_client_failure(self):
        original = self.project / 'opencode.json'; original.write_bytes(b'{"theme":"original"}\n')
        raw = original.read_bytes()
        result = subprocess.run([*self.command,'--port','0','--continue'],env={**self.env,'FAKE_EXIT':'7'},capture_output=True,timeout=30)
        self.assertEqual(result.returncode,7,result.stderr.decode())
        report = json.loads((self.project/'client-report.json').read_text())
        self.assertIn('--standalone',report['args']); self.assertIn('--continue',report['args'])
        self.assertEqual(original.read_bytes(),raw)
        self.assertFalse((self.project/'.opencode/opencode.json').exists())
        self.assertFalse(list(self.state.rglob('config-transaction.json')))
        self.assertTrue(list(self.state.rglob('ledger.sqlite')))

    def test_occupied_port_is_not_reused_or_stopped(self):
        with socket.socket() as busy:
            busy.bind(('127.0.0.1',0)); busy.listen()
            port = busy.getsockname()[1]
            result = subprocess.run([*self.command,'--port',str(port)],env=self.env,capture_output=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr.decode())
            report = json.loads((self.project/'client-report.json').read_text())
            self.assertNotEqual(report['endpoint'],f'http://127.0.0.1:{port}')
            self.assertEqual(busy.getsockname()[1],port)
            self.assertFalse((self.project/'.opencode/opencode.json').exists())

    def test_termination_restores_jsonc_and_keeps_private_backup(self):
        folder = self.project/'.opencode'; folder.mkdir()
        target = folder/'opencode.jsonc'; raw = b'{// original comment\n"theme":"keep",}\n';target.write_bytes(raw)
        process = subprocess.Popen([*self.command,'--port','0','--proxy-only'],env=self.env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:
            deadline = time.monotonic()+15
            while time.monotonic()<deadline:
                if process.poll() is not None:
                    break
                if target.read_bytes()!=raw:
                    break
                time.sleep(.05)
            self.assertNotEqual(target.read_bytes(),raw,'Launcher never installed its temporary configuration')
            process.send_signal(signal.SIGTERM)
            stdout,stderr=process.communicate(timeout=15)
            self.assertEqual(process.returncode,130,(stdout+stderr).decode())
            self.assertEqual(target.read_bytes(),raw)
            backups=list(self.state.rglob('backups/*.jsonc'))
            self.assertEqual(len(backups),1)
            self.assertEqual(backups[0].read_bytes(),raw)
            self.assertFalse(list(self.state.rglob('config-transaction.json')))
        finally:
            if process.poll() is None:
                process.kill();process.communicate()
