"""按已读取的 GDN 状态值匹配重放，另外保存每次真实的物理槽位与完整输入摘要。"""
from ...diagnostic.snapshots import input_digest

SELECTORS = {'ascend.gdn_conv':4,'ascend.gdn_recurrent':8,'ascend.gdn_chunk':8}


def match_input(operator, args, kwargs):
    index = SELECTORS[operator]
    items = list(args['items'])
    slot = items[index]
    if slot['kind']!='tensor' or slot['shape']!=[1] or slot['dtype'] not in ('int32','int64'):
        raise ValueError('GDN 状态地址必须是一个真实整数行')
    items[index] = 'resolved_request_state_row:'+slot['dtype']
    return input_digest({'kind':'tuple','items':items},kwargs)


def binding(operator, args):
    index = SELECTORS[operator]
    slot,capacity = int(args[index].item()),args[index+1]
    if not 0<=slot<capacity:
        raise ValueError('GDN 物理状态地址超出实际缓存')
    return {'operator':operator,'argument':index,'physical_row':slot,'capacity':capacity}
