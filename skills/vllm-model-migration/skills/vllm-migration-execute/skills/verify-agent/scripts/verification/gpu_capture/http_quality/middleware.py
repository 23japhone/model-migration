"""记录隔离评测服务的原始 Chat HTTP 请求与响应，不改写传输消息。"""
import json
import os
from pathlib import Path
from uuid import uuid4

from ..record import write_json


class Middleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['path'] != '/v1/chat/completions':
            return await self.app(scope, receive, send)
        request, response = bytearray(), bytearray()
        status = None

        async def received():
            event = await receive()
            if event['type'] == 'http.request':
                request.extend(event.get('body', b''))
            return event

        async def sent(event):
            nonlocal status
            if event['type'] == 'http.response.start':
                status = event['status']
            if event['type'] == 'http.response.body':
                response.extend(event.get('body', b''))
            await send(event)

        await self.app(scope, received, sent)
        path = Path(os.environ['GRAPH_HTTP_OPTIONS']).with_name(f'http-{uuid4().hex}.json')
        write_json(path, {'path':scope['path'], 'status':status, 'request':json.loads(request), 'response':json.loads(response)})
