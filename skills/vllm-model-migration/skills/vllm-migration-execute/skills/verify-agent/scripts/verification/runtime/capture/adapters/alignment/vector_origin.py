"""按实际前向封存两组预测向量，供封存器独立校验归属。"""
import hashlib
import os
from tempfile import NamedTemporaryFile

from .. import state

SUFFIXES = {'raw': 'raw', 'processed_probs': 'probs', 'probabilities': 'probabilities', 'scores': 'scores'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(frame):
    return {key: frame[key] for key in (
        'internal_id', 'forward_id', 'output_index', 'rank', 'batch_row', 'logits_indices')}


def publish_bytes(path, data):
    with NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(data)
        stream.flush()
        os.link(stream.name, path)


def publish(folder, frame, snapshots, rank):
    frame['rank'] = rank
    fid = frame['forward_id']
    files = {}
    for role in ('raw', 'processed_probs'):
        suffix = SUFFIXES[role]
        data, meta = snapshots[role]
        path = folder / f'{fid}-{suffix}.bin'
        publish_bytes(path, data)
        files[role] = {**meta, 'file': path.name, 'sha256': digest(data)}
    frame.update(files)
    record(folder, frame, files)


def record(folder, frame, files):
    state.publish(folder / ('origin-' + frame['forward_id'] + '.json'), {'identity': identity(frame), 'vectors': files})


def verify(folder, frame, role):
    fid = frame['forward_id']
    origin = state.read(folder / f'origin-{fid}.json')
    meta = frame[role]
    if (origin['identity'] != identity(frame) or origin['vectors'][role] != meta
            or meta['file'] != f'{fid}-{SUFFIXES[role]}.bin'):
        raise ValueError(f'{role} 向量的生产前向、rank、采样行或文件归属不符')
