"""Private archives and a transactional, append-only projection ledger."""

import json
import os
import sqlite3
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from threading import RLock

from .models import ProjectionRecord


def text_hash(text: str) -> str:
    return sha256(text.encode('utf-8')).hexdigest()


class StateError(RuntimeError):
    """Never silently abandon pinned representations after a state failure."""


class Archive:
    def __init__(self, directory: Path) -> None:
        self.directory = directory.resolve()
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.directory, 0o700)
        self._verified: dict[str, tuple[int, int]] = {}

    def path(self, digest: str) -> Path:
        if len(digest) != 64 or any(char not in '0123456789abcdef' for char in digest):
            raise ValueError('Invalid archive digest')
        return self.directory / f'{digest}.txt'

    def put(self, text: str) -> Path:
        raw = text.encode('utf-8')
        digest = sha256(raw).hexdigest()
        target = self.path(digest)
        if target.exists():
            if target.is_symlink() or sha256(target.read_bytes()).hexdigest() != digest:
                raise StateError('Archive changed or corrupted')
            return target
        fd, temporary = tempfile.mkstemp(prefix='.output-', dir=self.directory)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
            if os.name == 'posix':
                directory_fd = os.open(self.directory, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return target

    def read(self, digest: str) -> str:
        path = self.path(digest)
        if path.is_symlink():
            raise StateError('Archive is a symlink')
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise StateError('Archive checksum mismatch')
        return raw.decode('utf-8')

    def verify(self, digest: str) -> None:
        path = self.path(digest)
        stat = path.lstat()
        if path.is_symlink():
            raise StateError('Archive is a symlink')
        signature = (stat.st_mtime_ns, stat.st_size)
        if self._verified.get(digest) != signature:
            self.read(digest)
            self._verified[digest] = signature


class Ledger:
    """Plans are durable state, NOT an evictable embedding cache.

    Deleting an old plan can change historical wire prefixes. There is deliberately
    no automatic TTL, no eviction and no silent policy-version migration.
    """
    def __init__(self, directory: Path) -> None:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(directory, 0o700)
        self.path = directory / 'ledger.sqlite'
        fd = os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(fd)
        self.lock = RLock()
        with self.connect() as connection:
            connection.execute('PRAGMA journal_mode=WAL')
            connection.execute('CREATE TABLE IF NOT EXISTS projections (namespace TEXT, key TEXT, record TEXT NOT NULL, PRIMARY KEY(namespace,key))')
            connection.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP, data TEXT NOT NULL)')

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        try:
            with self.lock, closing(sqlite3.connect(self.path, timeout=15)) as connection, connection:
                # Unlike regenerable embeddings, pinned plans must survive an
                # acknowledged request and a crash. Keep SQLite FULL durability.
                connection.execute('PRAGMA synchronous=FULL')
                yield connection
        except sqlite3.Error as exc:
            raise StateError('Projection ledger unavailable') from exc

    def get_many(self, namespace: str, keys: Sequence[str]) -> dict[str, ProjectionRecord]:
        result = {}
        with self.connect() as connection:
            for start in range(0, len(keys), 400):
                group = keys[start:start + 400]
                if not group:
                    continue
                marks = ','.join('?' for _ in group)
                for key, raw in connection.execute(f'SELECT key,record FROM projections WHERE namespace=? AND key IN ({marks})', [namespace, *group]):
                    try:
                        record = ProjectionRecord.model_validate_json(raw)
                        if record.key != key or (record.replacement is not None and text_hash(record.replacement) != record.replacement_sha256):
                            raise ValueError('Ledger record mismatch')
                        result[key] = record
                    except ValueError as exc:
                        raise StateError('Projection ledger corrupted') from exc
        return result

    def pin_many(self, namespace: str, records: Sequence[ProjectionRecord]) -> dict[str, ProjectionRecord]:
        if not records:
            return {}
        with self.connect() as connection:
            connection.executemany('INSERT OR IGNORE INTO projections VALUES (?,?,?)',
                                   [(namespace, record.key, record.model_dump_json()) for record in records])
        # If concurrent requests race, always use the winning committed plan.
        return self.get_many(namespace, [record.key for record in records])

    def event(self, data: dict[str, object]) -> None:
        with self.connect() as connection:
            connection.execute('INSERT INTO events(data) VALUES (?)', (json.dumps(data, allow_nan=False, separators=(',', ':')),))
