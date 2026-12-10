"""Start a local proxy and a configured OpenCode client with scoped cleanup."""
import argparse
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path
from typing import IO

import httpx

from .models import Settings
from .setup import ConfigPatch, SetupError, atomic_write, connection, effective_config


def listener(preferred: int) -> socket.socket:
    if not 0 <= preferred <= 65535:
        raise SetupError('Port must be between 0 and 65535.')
    sock = socket.socket()
    try:
        try:
            sock.bind(('127.0.0.1', preferred))
        except OSError:
            if preferred == 0:
                raise
            sock.bind(('127.0.0.1', 0))
        sock.listen(128)
        return sock
    except BaseException:
        sock.close()
        raise


def stop(process: subprocess.Popen[bytes] | None) -> None:
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()


def wait_ready(process: subprocess.Popen[bytes], endpoint: str, log: Path) -> None:
    deadline = time.monotonic() + 20
    with httpx.Client(timeout=.5, trust_env=False) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise SetupError(f'The proxy exited during startup. See {log}')
            try:
                response = client.get(endpoint + '/health')
                if response.status_code == 200 and response.json().get('status') == 'ok':
                    return
            except (httpx.RequestError, ValueError):
                pass
            time.sleep(.1)
    raise SetupError(f'The proxy did not become ready. See {log}')


def interrupted(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def run(args: argparse.Namespace) -> int:
    project = args.project.expanduser().resolve()
    if not project.is_dir():
        raise SetupError(f'Project directory does not exist: {project}')
    executable = shutil.which('opencode')
    if executable is None:
        raise SetupError('Install OpenCode V2 and make opencode available in PATH.')
    help_result = subprocess.run([executable, '--help'], capture_output=True, timeout=15)
    if help_result.returncode or b'--standalone' not in help_result.stdout:
        raise SetupError('This launcher requires OpenCode V2 with --standalone support.')
    if os.environ.get('SUMUWUZE_LOCAL_TOKEN'):
        raise SetupError('Automatic setup does not configure custom authentication headers. Unset SUMUWUZE_LOCAL_TOKEN for the loopback launcher, or use manual setup.')
    state_root = args.state_dir.expanduser().resolve()
    state = state_root / 'projects' / sha256(str(project).encode()).hexdigest()[:20]
    state.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(state, 0o700)
    fd = os.open(state / 'launcher.lock', os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd, 'a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SetupError('A sumUWUze launcher is already running for this project.') from exc
        return _launch(args, project, state, executable)


def _launch(args: argparse.Namespace, project: Path, state: Path, executable: str) -> int:
    patch = ConfigPatch(project, state)
    patch.restore()  # Recover an interrupted previous launch before resolving its upstream.
    global_dir = Path(os.environ.get('XDG_CONFIG_HOME', str(Path.home() / '.config'))) / 'opencode'
    config = effective_config(project, global_dir)
    if 'provider' in config:
        raise SetupError('OpenCode V1 configuration detected. This launcher requires V2.')
    sock = listener(args.port)
    port = sock.getsockname()[1]
    endpoint = f'http://127.0.0.1:{port}'
    proxy: subprocess.Popen[bytes] | None = None
    client: subprocess.Popen[bytes] | None = None
    stream: IO[bytes] | None = None
    previous_signal = signal.signal(signal.SIGTERM, interrupted)
    try:
        target = connection(config, args.provider, args.upstream, endpoint + '/v1')
        data = Path(os.environ.get('SUMUWUZE_DATA_DIR', str(state / 'archive-state'))).expanduser().resolve()
        settings_path = state / 'settings.json'
        settings = Settings(data_dir=data, upstream_url=target.upstream, checkpoint_trigger_tokens=65000,
                            checkpoint_target_tokens=32768, checkpoint_keep_recent_tokens=15000)
        atomic_write(settings_path, settings.model_dump_json(indent=2).encode())
        log = state / 'proxy.log'
        stream = os.fdopen(os.open(log, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600), 'ab')
        environment = {**os.environ, 'SUMUWUZE_DATA_DIR': str(data), 'SUMUWUZE_UPSTREAM_URL': target.upstream}
        proxy = subprocess.Popen([sys.executable, '-m', 'sumuwuze', '--config', str(settings_path),
            'serve', '--port', str(port), '--fd', str(sock.fileno())], env=environment,
            stdout=stream, stderr=stream, pass_fds=(sock.fileno(),), start_new_session=True)
        sock.close()
        wait_ready(proxy, endpoint, log)
        path = patch.apply(target.provider, endpoint + '/v1', Path(sys.executable).absolute(), settings_path)
        print(f'[sumuwuze] Proxy ready: {endpoint}; provider: {target.provider}', flush=True)
        print(f'[sumuwuze] Temporary project configuration: {path}', flush=True)
        print(f'[sumuwuze] Private state and backups: {state}', flush=True)
        print('[sumuwuze] The original configuration will be restored on exit.', flush=True)
        if args.proxy_only:
            print('[sumuwuze] Proxy-only mode. Press Ctrl+C to stop.', flush=True)
            while proxy.poll() is None:
                time.sleep(.25)
            return proxy.returncode or 0
        command = [executable, '--standalone']
        if args.continue_session:
            command.append('--continue')
        command.append(str(project))
        # Keep the terminal attached for OpenCode's interactive UI; its own
        # credentials and model selection remain managed by OpenCode.
        client = subprocess.Popen(command, cwd=project, env=environment)
        while client.poll() is None:
            if proxy.poll() is not None:
                raise SetupError(f'The proxy stopped. See {log}')
            time.sleep(.2)
        return client.returncode or 0
    except KeyboardInterrupt:
        return 130
    finally:
        # Scope cleanup to children started by this launcher, never the user's
        # existing shared OpenCode service or unrelated port occupants.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        original_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            stop(client)
            stop(proxy)
            sock.close()
            if stream is not None:
                stream.close()
            patch.restore()
        finally:
            signal.signal(signal.SIGINT, original_sigint)
            signal.signal(signal.SIGTERM, previous_signal)
