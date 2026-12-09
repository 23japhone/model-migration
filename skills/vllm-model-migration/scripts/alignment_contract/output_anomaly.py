"""可审计的输出异常特征，供评测预筛和原始生成定界消费。"""
from collections import deque
from hashlib import sha256
import json
import re

VERSION = 1
FIELD_LIMIT = 32768
MAX_PERIOD = 256
ANCHOR_LENGTH = 8
MAX_ANCHOR_HISTORY = 4
CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')
REPLACEMENT = re.compile('\ufffd')
CODE_BLOCK = re.compile(r'(?ms)^[^\S\r\n]*(?:`{3,}|~{3,})[^\n]*\n.*?^[^\S\r\n]*(?:`{3,}|~{3,})[^\n]*')


def request_texts(request):
    messages = (request or {}).get('messages')
    if not isinstance(messages, list):
        return []
    texts = []
    for message in messages:
        content = message.get('content') if isinstance(message, dict) else None
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(part['text'] for part in content if isinstance(part, dict)
                         and isinstance(part.get('text'), str))
    return texts


def _cluster(text, pattern, required):
    positions = deque(maxlen=required)
    first = None
    for match in pattern.finditer(text):
        position = match.start()
        if first is None:
            first = position
        positions.append(position)
        if len(positions) == required and position - positions[0] < 16:
            return (positions[0], position + 1), True
    return (None, False) if first is None else ((first, first + 1), False)


def _repeat_count(period):
    minimum_chars, minimum_copies = (40, 12) if period <= 8 else (80, 4)
    return max(minimum_copies, (minimum_chars + period - 1) // period)


def _repeat(text, start, period):
    unit = text[start:start + period]
    copies = _repeat_count(period)
    if not text.startswith(unit * copies, start):
        return None
    end = start + copies * period
    block = unit * 64
    while text.startswith(block, end):
        end += len(block)
    while text.startswith(unit, end):
        end += period
    for actual, expected in zip(text[end:end + period], unit):
        if actual != expected:
            break
        end += 1
    return start, end, unit


def _adjacent_repeats(text):
    anchors = {}
    resume = 0
    for position in range(len(text) - ANCHOR_LENGTH + 1):
        anchor = text[position:position + ANCHOR_LENGTH]
        recent = anchors.setdefault(anchor, deque(maxlen=MAX_ANCHOR_HISTORY))
        starts = tuple(reversed(recent))
        recent.append(position)
        if position < resume:
            continue
        for start in starts:
            if start < resume or position - start > MAX_PERIOD:
                break
            found = _repeat(text, start, position - start)
            if found is not None:
                yield found
                resume = found[1]
                break


def _structured(text):
    if not text.lstrip().startswith(('{', '[', '"')):
        return False
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def _signal(kind, channel, span, offset, strong):
    return {'kind': kind, 'channel': channel, 'span': [offset + i for i in span],
            'confidence': 'high' if strong else 'review'}


def _quoted(text, span, literals):
    snippet = text[span[0]:span[1]]
    return any(snippet in literal for literal in literals)


def _repeat_signals(text, channel, offset, contexts, structured):
    literals, full_size, terminal, fences = contexts
    for start, end, unit in _adjacent_repeats(text):
        enough_letters = len({ch for ch in unit if ch.isalpha()}) >= 2
        field_coverage = 2 * (end - start) >= full_size or end + offset >= terminal
        span = (start, end)
        code = any(left <= start + offset and end + offset <= right for left, right in fences)
        high = enough_letters and field_coverage and not (structured or code or _quoted(text, span, literals))
        signal = _signal('adjacent_repeat', channel, span, offset, high)
        phase = min(unit[i:] + unit[:i] for i in range(len(unit)))
        signal['pattern'] = sha256(phase.encode('utf-8', errors='surrogatepass')).hexdigest()
        signal['period'] = len(unit)
        yield signal


def _field_signals(text, channel, literals):
    over_limit = len(text) > FIELD_LIMIT
    half = FIELD_LIMIT // 2
    segments = [(0, text[:half]), (len(text) - half, text[-half:])] if over_limit else [(0, text)]
    contexts = (literals, len(text), len(text.rstrip()), [m.span() for m in CODE_BLOCK.finditer(text)]
                if not over_limit else [])
    structured = not over_limit and _structured(text)
    for offset, segment in segments:
        for kind, pattern, count in (('control_burst', CONTROL, 2), ('replacement_burst', REPLACEMENT, 4)):
            span, cluster = _cluster(segment, pattern, count)
            if span is not None:
                high = cluster and not _quoted(segment, span, literals)
                yield _signal(kind, channel, span, offset, high)
        yield from _repeat_signals(segment, channel, offset, contexts, structured)


def analyze(content, reasoning=None, *, request=None):
    fields = {'content': content, 'reasoning': reasoning}
    literals = request_texts(request)
    return {'version': VERSION,
            'limited_fields': [key for key, value in fields.items()
                               if isinstance(value, str) and len(value) > FIELD_LIMIT],
            'signals': [signal for key, value in fields.items() if isinstance(value, str)
                        for signal in _field_signals(value, key, literals)]}


def strong_signals(evidence):
    if evidence.get('version') != VERSION:
        return set()
    return {(item['channel'], item['kind'], item.get('pattern'))
            for item in evidence['signals'] if item['confidence'] == 'high'}
