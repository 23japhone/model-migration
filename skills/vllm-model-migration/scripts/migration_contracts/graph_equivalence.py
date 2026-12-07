"""以实际调度与 rank 内有序分段验证复现；不同进程的随机图 ID 不可直接比较。"""


def original_verify(reference,load):
    report = load(reference)
    if report.get('operation')=='review':
        source = report['inputs']['source']
        raw = load(source)
        if (report.get('task_id')!='verify-agent' or report.get('status')!='completed' or report.get('success') is not True
                or report['evidence']['handoff']!=raw['evidence']['handoff']):
            raise ValueError('诊断服务的复核未绑定通过的原始部署交接')
        reference,report = source,raw
    if (report.get('task_id'),report.get('operation'),report.get('status'))!=('verify-agent','verify','completed'):
        raise ValueError('诊断服务身份没有已完成的原始部署回执')
    return reference


def same_deployment(left,right,load):
    return left==right or original_verify(left,load)==original_verify(right,load)


def segments(rank, mode, same_instance, load):
    events = rank['replays']
    if rank['mode']!=mode or not events or (mode=='FULL' and len(events)!=1):
        raise ValueError('模式回退或目标 rank 缺少实际图 replay')
    projection = []
    for e in events:
        compiled = load(e['capture'])
        fields = ('mode','descriptor','graph_id','wrapper_id')
        if any(e[k]!=compiled[k] for k in fields) or e['mode']!=mode or e['ordinal']<1:
            raise ValueError('实际 replay 与捕图原件身份不同')
        key = e['graph_id'] if same_instance else compiled.get('segment_fingerprint')
        if not isinstance(key,str) or not key:
            raise ValueError('无法核实重捕图的稳定子图身份')
        projection.append((e['mode'],e['descriptor'],key))
    return projection


def verify_rank(frame,rank,load):
    source = load(rank['source'])
    if source['step']['forward_id']!=frame['forward_id'] or source['rank']!=rank['rank']:
        raise ValueError('重放来源不是该 rank 的本次前向')
    original = [(e['graph_id'],e['ordinal']) for e in source['replays']]
    if original != [(e['graph_id'],e['ordinal']) for e in rank['replays']] or source['replay_errors']:
        raise ValueError('原始前向缺少对应的图执行序列')


def layout(trace, position, same_instance, load):
    if trace.get('status') != 'completed' or trace.get('errors'):
        raise ValueError('原图轨迹不是完整已核验的执行')
    mode,size = trace['requested_mode'],trace['tp_size']
    if mode not in ('FULL','PIECEWISE') or type(size)!=int or size<1:
        raise ValueError('未知图模式或 TP 配置')
    rows = []
    for frame in trace['forwards']:
        group = sorted(frame['ranks'],key=lambda item:item['rank'])
        if [r['rank'] for r in group]!=list(range(size)):
            raise ValueError('目标前向缺少完整 TP rank')
        for rank in group:
            verify_rank(frame,rank,load)
        rows.append((frame['position'],frame['count'],frame['phase'],frame['output_index'],
                     [segments(r,mode,same_instance,load) for r in group]))
        if frame['output_index']==position-1:
            return mode,size,rows
    raise ValueError('图轨迹没有目标接受步')


def compare(left,right,position,same_instance,load):
    if layout(left,position,same_instance,load)!=layout(right,position,same_instance,load):
        raise ValueError('目标步之前的调度、执行模式或有序子图结构不同')
    return {'mode':left['requested_mode'],'tp_size':left['tp_size'],'position':position,
            'relation':'same_graph_instances' if same_instance else 'recaptured_matching_replay_structure'}
