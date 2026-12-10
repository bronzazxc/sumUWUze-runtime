"""Fast optional local tokenizer; estimates never masquerade as API usage."""

import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Protocol


class Counter(Protocol):
    name: str

    def count(self, text: str) -> int: ...


class RegexCounter:
    name = 'regex-estimate-v1'
    _tokens = re.compile(r'\w+|[^\w\s]', re.UNICODE)

    def count(self, text: str) -> int:
        # Bound long identifiers/base64 too; still explicitly an estimate.
        return sum(max(1, (len(match.group()) + 3) // 4) for match in self._tokens.finditer(text))


class LocalTokenizer:
    def __init__(self, path: Path) -> None:
        from tokenizers import Tokenizer

        self.backend = Tokenizer.from_file(str(path))
        self.backend.no_padding()
        self.backend.no_truncation()
        self.name = f'local-tokenizer:{sha256(path.read_bytes()).hexdigest()}'

    def count(self, text: str) -> int:
        return len(self.backend.encode(text, add_special_tokens=False).ids)


class CachedCounter:
    def __init__(self, backend: Counter) -> None:
        self.name = backend.name
        self.backend = backend
        # Cache hashes/counts, never megabytes of source strings.
        self.values: dict[str, int] = {}
        self.lock = Lock()

    def count(self, text: str) -> int:
        key = sha256(text.encode('utf-8', errors='surrogatepass')).hexdigest()
        with self.lock:
            found = self.values.get(key)
        if found is not None:
            return found
        result = self.backend.count(text)
        with self.lock:
            if len(self.values) >= 4096:
                self.values.pop(next(iter(self.values)))
            self.values[key] = result
        return result
