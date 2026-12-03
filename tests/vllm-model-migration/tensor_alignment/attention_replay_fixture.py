"""在缩小宽度的模型里实际执行分页写入，并从独立的 L0 pre-hook 读回。"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from qwen3_fixture import Attention, captured
from verification.runtime.capture.adapters.attention_replay.gate import AttentionGate
from verification.runtime.capture.adapters.diagnostic import snapshots
from verification.runtime.capture.adapters.diagnostic.reference import ordinary_forward


def example(folder, start=3, count=1):
    layers = 40
    written = []
    physical = [4,5,0,1,2,3]
    original = Attention.forward
    write_folder = folder/'writer'
    write_folder.mkdir()
    store = snapshots.Snapshots(write_folder)

    def observe(module, q, k, v):
        first = 0
        for stop in sorted({min(2,start),start,start+count} - {0}):
            positions = list(range(first,stop))
            slots = physical[first:stop]
            record = {'layer':module.layer_name,'positions':positions,'slots':slots,
                      'rank':0,'forward_id':'worker-target' if first==start else str(first),'internal_id':'example'}
            for kind, cache, new in zip(('key','value'),module.kv_cache,(k,v)):
                pages = cache.flatten(0,1)
                if first == start:
                    pages[slots] = new.detach().reshape(count,2,4)
                node = store.tensor(pages[slots],True)
                record[kind] = {**node,'path':str(write_folder/node['path'])}
            written.append(record)
            first = stop
        return original(module,q,k,v)

    def target(plan, directory, rank, model, positions):
        coverage = SimpleNamespace(original_forward={id(m) for m in model.modules() if ordinary_forward(m)})
        rec = SimpleNamespace(folder=directory,rank=rank,target_plan=plan,frame={'positions':positions},coverage=coverage)
        return AttentionGate(rec,model)

    with patch('qwen3_fixture.ModuleGate',target), patch.object(Attention,'forward',observe), patch(
            'verification.runtime.capture.adapters.attention_replay.gate.is_14b',return_value=True):
        rows, gaps = captured(folder,start,count,layers=layers,observe_root=False)
    return {'phase':'decode' if start else 'prefill','prefix_token_ids':list(range(start+count)),
            'internal_id':'example','forward_id':'worker-target','positions':list(range(start,start+count)),
            'modules':rows,'uncovered':gaps,'writes':written,'write_errors':[]}
