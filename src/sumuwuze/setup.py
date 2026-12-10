"""Temporary OpenCode V2 configuration with exact backups and conflict-safe rollback."""
import json
import os
import re
import stat
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4


class SetupError(RuntimeError):
    pass


_STRING = r'"(?:\\.|[^"\\])*"'
_COMMENTS = re.compile(_STRING + r'|//[^\r\n]*|/\*[\s\S]*?\*/')
_TRAILING = re.compile(_STRING + r'|,\s*(?=[}\]])')
DEFAULT_UPSTREAM = {'openrouter': 'https://openrouter.ai/api/v1',
                    'openai': 'https://api.openai.com/v1', 'anthropic': 'https://api.anthropic.com/v1'}


def read_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding='utf-8-sig')
        raw = _COMMENTS.sub(lambda m: m[0] if m[0].startswith('"') else ''.join('\n' if char == '\n' else ' ' for char in m[0]), raw)
        raw = _TRAILING.sub(lambda m: m[0] if m[0].startswith('"') else '', raw)
        value = json.loads(raw)
        json.dumps(value, allow_nan=False)
        if not isinstance(value, dict):
            raise ValueError('Expected an object')
        return value
    except (ValueError, UnicodeError) as exc:
        raise SetupError(f'Cannot parse OpenCode JSON/JSONC configuration: {path}') from exc


def atomic_write(path: Path, raw: bytes, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix='.sumuwuze-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(left)
    for key, value in right.items():
        result[key] = merge(result[key], value) if isinstance(result.get(key), dict) and isinstance(value, dict) else deepcopy(value)
    return result


def effective_config(project: Path, global_dir: Path) -> dict[str, Any]:
    directories = [*reversed(project.parents), project]
    files = [global_dir / name for name in ('opencode.json', 'opencode.jsonc')]
    for nested in (False, True):
        files.extend((directory / '.opencode' if nested else directory) / name
                     for directory in directories for name in ('opencode.json', 'opencode.jsonc'))
    result: dict[str, Any] = {}
    for path in files:
        result = merge(result, read_config(path))
    return result


def object_field(body: dict[str, Any], key: str) -> dict[str, Any]:
    value = body.setdefault(key, {})
    if not isinstance(value, dict):
        raise SetupError(f'OpenCode V2 requires {key} to be an object; no configuration was changed.')
    return value


@dataclass(frozen=True)
class Connection:
    provider: str
    upstream: str


def connection(config: dict[str, Any], provider: str | None, upstream: str | None, endpoint: str) -> Connection:
    model = config.get('model')
    selected = provider or (model.split('/', 1)[0] if isinstance(model, str) and '/' in model else 'openrouter')
    providers = config.get('providers', {})
    entry = providers.get(selected, {}) if isinstance(providers, dict) else {}
    settings = entry.get('settings', {}) if isinstance(entry, dict) else {}
    existing = settings.get('baseURL') if isinstance(settings, dict) else None
    url = upstream or os.environ.get('SUMUWUZE_UPSTREAM_URL') or existing or DEFAULT_UPSTREAM.get(selected)
    if not isinstance(url, str) or not url.startswith(('http://', 'https://')):
        raise SetupError(f'No upstream URL for provider {selected!r}. Pass --upstream URL.')
    if url.rstrip('/') == endpoint.rstrip('/'):
        raise SetupError('The existing upstream points to this proxy. Pass --upstream with the real provider URL.')
    return Connection(selected, url.rstrip('/'))


class ConfigPatch:
    """One active project patch, with restart recovery after an interrupted launch."""
    def __init__(self, project: Path, state: Path) -> None:
        self.project, self.state = project, state
        self.record = state / 'config-transaction.json'

    def restore(self) -> None:
        if not self.record.exists():
            return
        value = json.loads(self.record.read_text())
        target = Path(value['target'])
        if target.is_symlink():
            raise SetupError('Project configuration became a symlink; backup retained.')
        raw = target.read_bytes() if target.exists() else None
        current = sha256(raw).hexdigest() if raw is not None else None
        if current == value['installed_sha256']:
            if value['backup']:
                original = Path(value['backup']).read_bytes()
                if sha256(original).hexdigest() != value['original_sha256']:
                    raise SetupError('Configuration backup checksum changed; refusing rollback.')
                atomic_write(target, original, value['original_mode'])
            else:
                target.unlink()
            if value['created_directory']:
                try:
                    target.parent.rmdir()
                except OSError:
                    pass
        elif current != value['original_sha256']:
            raise SetupError(f'Configuration was edited during the launch; it was preserved. Backup and recovery record: {self.state}')
        self.record.unlink()

    def apply(self, provider: str, endpoint: str, python: Path, settings_path: Path) -> Path:
        self.restore()
        parent = self.project / '.opencode'
        if parent.is_symlink():
            raise SetupError('Refusing to edit a symlinked .opencode directory.')
        candidates = [parent / 'opencode.json', parent / 'opencode.jsonc']
        if all(path.exists() for path in candidates):
            raise SetupError('Both .opencode/opencode.json and .jsonc exist; configuration precedence is ambiguous.')
        target = next((path for path in candidates if path.exists()), candidates[0])
        if target.is_symlink():
            raise SetupError(f'Refusing to edit a configuration symlink: {target}')
        body = read_config(target)
        if 'provider' in body:
            raise SetupError('OpenCode V1 configuration detected. This launcher requires OpenCode V2.')
        providers = object_field(body, 'providers')
        entry = object_field(providers, provider)
        object_field(entry, 'settings')['baseURL'] = endpoint
        compaction = object_field(body, 'compaction')
        compaction.update({'auto': False, 'background': False})
        servers = object_field(object_field(body, 'mcp'), 'servers')
        name = 'sumuwuze_archive'
        number = 1
        while name in servers:
            number += 1; name = f'sumuwuze_archive_{number}'
        servers[name] = {'type': 'local', 'protocol': 'legacy', 'codemode': False,
            'command': [str(python), '-m', 'sumuwuze', '--config', str(settings_path), 'mcp']}
        permissions = body.setdefault('permissions', [])
        if not isinstance(permissions, list):
            raise SetupError('OpenCode V2 permissions must be a list; no configuration was changed.')
        permissions.append({'action': name + '_sumuwuze_restore', 'resource': '*', 'effect': 'allow'})
        original = target.read_bytes() if target.exists() else None
        mode = stat.S_IMODE(target.stat().st_mode) if original is not None else 0o600
        created = not parent.exists()
        backup = self.state / 'backups' / (uuid4().hex + target.suffix) if original is not None else None
        if backup is not None and original is not None:
            atomic_write(backup, original)
        encoded = (json.dumps(body, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
        metadata = {'target': str(target), 'backup': str(backup) if backup else None,
            'original_mode': mode, 'original_sha256': sha256(original).hexdigest() if original is not None else None,
            'installed_sha256': sha256(encoded).hexdigest(), 'created_directory': created}
        atomic_write(self.record, json.dumps(metadata).encode())
        try:
            atomic_write(target, encoded)
        except BaseException:
            self.restore()
            raise
        return target
