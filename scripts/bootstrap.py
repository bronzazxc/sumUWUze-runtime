"""Prepare the repository's virtual environment, then launch the installed tool."""
import hashlib
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path


def main():
    if sys.version_info < (3, 11):
        raise SystemExit('Python 3.11+ is required. Set SUMUWUZE_PYTHON to a suitable interpreter.')
    root = Path(__file__).resolve().parents[1]
    if '--help' in sys.argv[1:] or '-h' in sys.argv[1:]:
        print('Usage: ./start.sh [PROJECT] [--provider ID] [--upstream URL] [--port PORT] [--continue] [--proxy-only]')
        print('Defaults: current directory; configured model provider or OpenRouter; preferred port 8090.')
        print('Creates .venv, installs dependencies, configures the project, and opens OpenCode V2.')
        print('The original project configuration is restored when the launcher exits.')
        return
    if not shutil.which('opencode'):
        raise SystemExit('OpenCode V2 must be installed and available as opencode in PATH.')
    environment = root / '.venv'
    python = environment / 'bin/python'
    if not python.exists():
        print('[sumuwuze] Creating .venv...', flush=True)
        venv.EnvBuilder(with_pip=True).create(environment)
    digest = hashlib.sha256()
    for path in [root / 'pyproject.toml', *sorted((root / 'src/sumuwuze').glob('*.py'))]:
        digest.update(path.name.encode()); digest.update(path.read_bytes())
    marker = environment / '.sumuwuze-installed'
    version = digest.hexdigest()
    ready = marker.exists() and marker.read_text() == version
    if ready:
        ready = subprocess.run([str(python), '-c', 'import sumuwuze, fastapi, httpx, pydantic, uvicorn'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if not ready:
        print('[sumuwuze] Installing the local package and dependencies...', flush=True)
        subprocess.run([str(python), '-m', 'pip', '--disable-pip-version-check', 'install', '--no-cache-dir', str(root)], check=True)
        marker.write_text(version)
    os.execv(str(python), [str(python), '-m', 'sumuwuze', 'start', '--state-dir', str(root / '.sumuwuze'), *sys.argv[1:]])


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode)
