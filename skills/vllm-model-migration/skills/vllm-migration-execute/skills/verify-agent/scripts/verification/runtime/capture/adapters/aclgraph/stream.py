"""在 SSE 真实迭代范围关联引擎结果，保留网络响应原件。"""
import json

from ..streaming import scoped_chunks


class Events:
    def __init__(self):
        self.buffer = b''
        self.response_id = None
        self.done = False
        self.error = None

    def feed(self, chunk):
        raw = chunk.encode() if isinstance(chunk, str) else chunk
        self.buffer += raw
        while b'\n' in self.buffer:
            line, self.buffer = self.buffer.split(b'\n', 1)
            if line.startswith(b'data:'):
                self.event(line[5:].strip())

    def event(self, data):
        if self.done:
            raise ValueError('SSE 在 DONE 后仍有事件')
        if data == b'[DONE]':
            self.done = True
            return
        event = json.loads(data)
        identity = event.get('id')
        if not identity or self.response_id not in (None, identity):
            raise ValueError('SSE 事件的响应 ID 缺失或改变')
        self.response_id = identity


async def traced(response, calls, context, publish):
    events = Events()
    exhausted = False
    scope = scoped_chunks(response, calls, context)
    try:
        async for part in scope:
            if events.error is None:
                try:
                    events.feed(part)
                except (ValueError, TypeError, AttributeError) as error:
                    events.error = str(error)
            yield part
        exhausted = True
    finally:
        try:
            await scope.aclose()
        finally:
            if events.response_id:
                complete = exhausted and events.done and not events.buffer.strip() and events.error is None
                publish(events.response_id, calls, complete=complete)
