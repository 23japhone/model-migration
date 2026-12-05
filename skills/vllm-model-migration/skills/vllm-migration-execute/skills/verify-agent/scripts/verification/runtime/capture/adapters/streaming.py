"""Keep the precision trace scoped to lazy iteration of the serving response."""
import json
from time import monotonic
from . import state


async def scoped_chunks(response, target, context):
    iterator = response.__aiter__()
    try:
        while True:
            token = context.set(target)
            try:
                chunk = await anext(iterator)
            except StopAsyncIteration:
                return
            finally:
                context.reset(token)
            yield chunk
    finally:
        close = getattr(iterator, 'aclose', None)
        if close is not None:
            await close()


async def traced_stream(response, target, context, started):
    folder, trace = target
    exhausted = False
    response_id = None
    scope = scoped_chunks(response, target, context)
    try:
        async for chunk in scope:
            if response_id is None:
                text = chunk.decode() if isinstance(chunk, bytes) else chunk
                for line in text.splitlines():
                    if line.startswith('data:') and line[5:].strip() != '[DONE]':
                        try:
                            response_id = json.loads(line[5:]).get('id')
                            if response_id:
                                mapped = state.read(folder / 'frontend.json')
                                state.write(folder / 'frontend.json', {**mapped, 'response_id': response_id})
                        except (ValueError, OSError, KeyError) as error:
                            state.fail(folder, error)
                        break
            yield chunk
        exhausted = True
    finally:
        try:
            await scope.aclose()
        finally:
            state.write(folder / 'frontend-end.json', {'trace_id': trace, 'stream_exhausted': exhausted,
                        'request_wall_seconds': monotonic() - started})


def engine_event(folder, result, external, tokens, delta, prompt):
    if result.request_id != external or len(result.outputs) != 1:
        raise ValueError('engine output identity changed')
    item, = result.outputs
    accumulate(tokens, item.token_ids, delta)
    if result.prompt_token_ids is not None:
        prompt[:] = result.prompt_token_ids
    state.write(folder / 'engine-output.json', {'external_id': external, 'prompt_ids': prompt, 'token_ids': tokens,
                'finished': result.finished, 'finish_reason': str(item.finish_reason) if result.finished else None})


def accumulate(tokens, token_ids, delta):
    values = list(token_ids)
    if delta:
        tokens.extend(values)
    else:
        if tokens != values[:len(tokens)]:
            raise ValueError('engine cumulative token prefix changed')
        tokens[:] = values
