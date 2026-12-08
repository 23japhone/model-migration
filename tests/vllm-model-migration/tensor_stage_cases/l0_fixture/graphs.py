"""Hash-bound graph replay fixtures used only at the device boundary."""
import hashlib
import json


def put(path, value):
    path.write_text(json.dumps(value))
    return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def rank_graphs(folder, mode, rank):
    replays = []
    for index in range(1 if mode == 'FULL' else 2):
        key = f'piece-{index}' if rank == 0 else f'rank-{rank}-piece-{index}'
        capture = {'graph_id':key,'mode':mode,'descriptor':key,'wrapper_id':key,'segment_fingerprint':key}
        replays.append({**capture,'ordinal':1,'capture':put(folder/f'{key}.json',capture)})
    return replays


def trace(folder, mode, record, target=None, forward='original', *, size=1):
    prefix = record['prompt_token_ids']
    members = [rank_graphs(folder, mode, rank) for rank in range(size)]
    frames = []
    for index, _ in enumerate(record['output_token_ids']):
        fid = forward if index == target else f'{forward}-{index}'
        count = len(prefix) if index == 0 else 1
        ranks = []
        for rank, replays in enumerate(members):
            source = put(folder/f'graph-source-{index}-{rank}.json',
                         {'step':{'forward_id':fid},'rank':rank,'replays':replays,'replay_errors':[]})
            ranks.append({'rank':rank,'mode':mode,'replays':replays,'source':source})
        frames.append({'forward_id':fid,'output_index':index,'position':0 if index == 0 else len(prefix)+index-1,
                       'count':count,'phase':'prefill' if index == 0 else 'decode',
                       'ranks':ranks})
    return put(folder/'graph-trace.json', {'status':'completed','requested_mode':mode,'tp_size':size,
                'output_ids':record['output_token_ids'],'forwards':frames})
