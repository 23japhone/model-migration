"""保留采样时刻的成员行和原始向量直到异步返回对象实际交付结果。"""
from copy import copy
from functools import wraps

from .. import state


def bind(rec):
    if not rec.frame.get('batch_layout') or rec.pending is None:
        return
    from ..async_batch.worker import Pending
    if not hasattr(rec, 'scheduled_predictions'):
        rec.scheduled_predictions = Pending()
    rec.scheduled_predictions.bind(rec.pending, (rec.frame, rec.folder, rec.pending_vectors))


def select(rec, pending):
    bindings = getattr(rec, 'scheduled_predictions', None)
    if bindings:
        saved = bindings.take(pending)
        if saved:
            rec.frame, rec.folder, rec.pending_vectors = saved
            rec.pending = pending


def finish(rec, result):
    if not rec.frame.get('batch_layout') or not callable(getattr(result, 'get_output', None)):
        return rec.finish(result)
    if rec.frame.get('trace_only'):
        return
    frozen = copy(rec)
    frozen.frame = dict(rec.frame)
    frozen.pending_vectors = dict(rec.pending_vectors)
    original = result.get_output

    @wraps(original)
    def completed(*args, **kwargs):
        value = original(*args, **kwargs)
        try:
            frozen.finish(value)
        except Exception as error:
            state.fail(frozen.folder, error)
        return value

    result.get_output = completed
