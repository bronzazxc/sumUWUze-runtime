"""Bounded task-aware extracts; mandatory facts bypass all learned ranking."""

import re
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .models import Settings


DIAGNOSTIC = re.compile(r'(?i)\b(?:error|failed|failure|fatal|exception|traceback|panic|assertion|warning|exit(?:ed)?\s*(?:code|status)|signal|passed|tests?\s+run)\b|ошибк|предупрежд|неудач')
SIGNATURE = re.compile(r'^\s*(?:(?:async\s+)?def |class |(?:export\s+)?(?:async\s+)?function |(?:export\s+)?(?:const|let)\s+\w+\s*=|diff --git|@@)')
WORD = re.compile(r'[\w./-]{3,}', re.UNICODE)
STOP = set('the and that this with from into return class const function should file files please code implement using only historical tool output identify whether json нужно чтобы сделай файл файлы код проект только'.split())


@dataclass(frozen=True)
class Extract:
    text: str
    shown_lines: int
    total_lines: int
    mandatory_lines: int
    selected_lines: tuple[int, ...] = ()


def terms(text: str) -> set[str]:
    words = (word for match in WORD.findall(text) for word in re.split(r'[_/.-]+', match.lower()))
    return {word for word in words if len(word) >= 3 and word not in STOP}


def fragment_ranges(lines: list[str], maximum: int) -> list[tuple[int, int]]:
    """Paragraphs for prose, bounded blocks for long logs/code paragraphs."""
    ranges = []
    start = 0
    while start < len(lines):
        if not lines[start].strip():
            start += 1
            continue
        end = start + 1
        while end < len(lines) and lines[end].strip() and end - start < maximum:
            end += 1
        ranges.append((start, end))
        start = end
    return ranges


def render(lines: list[str], selected: set[int], header: str) -> str:
    pieces = [header]
    previous = -1
    for index in sorted(selected):
        if index != previous + 1:
            pieces.append(f'\n[... omitted; resumes at output line {index + 1} ...]\n')
        pieces.append(lines[index])
        previous = index
    if previous < len(lines) - 1:
        pieces.append('\n[... omitted ...]\n')
    return ''.join(pieces)


def required_lines(lines: list[str], settings: Settings) -> set[int]:
    mandatory = set(range(min(settings.head_lines, len(lines))))
    mandatory.update(range(max(0, len(lines) - settings.tail_lines), len(lines)))
    for index, line in enumerate(lines):
        if DIAGNOSTIC.search(line):
            mandatory.update(range(max(0, index - settings.diagnostic_radius), min(len(lines), index + settings.diagnostic_radius + 1)))
    return mandatory


def extract_header(archive: Path, line_count: int) -> str:
    return f'[sumUWUze extract. Full original: {archive}. Original output: {line_count} lines. Omissions explicitly marked.]\n'


def valid_extract(original: str, extract: Extract, archive: Path, settings: Settings) -> bool:
    """A replaceable selector cannot invent text or discard mandatory evidence."""
    lines = original.splitlines(keepends=True)
    selected = set(extract.selected_lines)
    mandatory = required_lines(lines, settings)
    return (
        all(type(index) is int and 0 <= index < len(lines) for index in selected)
        and len(selected) == len(extract.selected_lines) and mandatory <= selected
        and extract.shown_lines == len(selected) and extract.total_lines == len(lines)
        and extract.mandatory_lines == len(mandatory)
        and extract.text == render(lines, selected, extract_header(archive, len(lines)))
        and len(extract.text) <= settings.max_excerpt_chars
    )


def select_excerpt(text: str, query: str, archive: Path, settings: Settings) -> Extract | None:
    lines = text.splitlines(keepends=True)
    if len(lines) <= settings.head_lines + settings.tail_lines:
        # A long minified line cannot be safely cut by pretending it is a log.
        return None
    mandatory = required_lines(lines, settings)
    header = extract_header(archive, len(lines))
    selected = mandatory.copy()
    initial = render(lines, selected, header)
    if len(initial) > settings.max_excerpt_chars:
        return None
    relevant_query = re.sub(r'\([^)]*\bnot\b[^)]*\)', '', query, flags=re.I)
    query_terms = terms(relevant_query)
    ordered = [word for match in WORD.findall(relevant_query.lower()) for word in re.split(r'[_/.-]+', match)
               if len(word) >= 3 and word not in STOP][:512]
    pairs = {tuple(sorted((left, right))) for left, right in zip(ordered, ordered[1:]) if left != right}

    def features(fragment: str) -> set[str]:
        found = terms(fragment) & query_terms
        value_features = {word + '\0value' for word in found} if re.search(r'\b\d+\.\d+\b|\b\d+\s*(?:GB|MB|GHz|ms)\b', fragment, re.I) else set()
        return found | value_features | {'\0'.join(pair) for pair in pairs if set(pair) <= found}
    blocks = []
    frequencies: Counter[str] = Counter()
    for start, end in fragment_ranges(lines, settings.fragment_lines):
        fragment = ''.join(lines[start:end])
        found = features(fragment)
        frequencies.update(found)
        signatures = sum(bool(SIGNATURE.match(line)) for line in lines[start:end])
        if found or signatures:
            blocks.append((start, end, len(fragment), found, signatures))
    weights = {word: math.log(1 + len(blocks) / (1 + frequency)) * (2 if '\0' in word else 1)
               for word, frequency in frequencies.items()}
    covered = terms(''.join(lines[i] for i in sorted(selected))) & query_terms
    for start, end in fragment_ranges(lines, settings.fragment_lines):
        if all(i in selected for i in range(start, end)):
            covered.update(features(''.join(lines[start:end])))
    # Bounded candidate set; avoid quadratic work on arbitrarily large logs.
    blocks.sort(key=lambda block: -(sum(weights[word] for word in block[3]) + .25 * block[4]) / max(1, block[2]) ** .5)
    remaining = blocks[:96]
    while remaining:
        def score(block: tuple[int, int, int, set[str], int]) -> float:
            return (sum(weights[word] for word in block[3] - covered) + .25 * block[4]) / max(1, block[2]) ** .5

        best = max(remaining, key=score)
        remaining.remove(best)
        if score(best) <= 0:
            break
        start, end, _, found, _ = best
        candidate = selected | set(range(start, end))
        if len(render(lines, candidate, header)) <= settings.max_excerpt_chars:
            selected = candidate
            covered.update(found)
    result = render(lines, selected, header)
    if len(result) >= len(text) * (1 - settings.min_savings_ratio):
        return None
    return Extract(result, len(selected), len(lines), len(mandatory), tuple(sorted(selected)))
