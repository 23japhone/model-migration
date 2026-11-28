"""在一个实际出词前向观察模块入出参元数据；观察失败仅影响第三遍可用范围。"""
from contextlib import ExitStack, contextmanager

from .. import state
from .linear_inventory import Inventory
from .manifest import runtime_versions


def first_output(rec):
    frame = rec.frame
    if frame.get('profile') != 'token_prediction' or frame.get('output_index') != 0:
        return False
    request = rec.runner.requests.get(frame['internal_id'])
    positions = frame.get('positions')
    return bool(positions and request and request.prompt_token_ids
                and positions[-1] == len(request.prompt_token_ids) - 1)


@contextmanager
def observe(rec):
    frame = rec.frame
    if not first_output(rec):
        yield
        return
    inventory = None
    record = {'forward_id':frame['forward_id'], 'internal_id':frame['internal_id'], 'rank':rec.rank,
              'world_size':rec.world_size, 'calls':[], 'uncovered':[]}
    with ExitStack() as stack:
        try:
            inventory = Inventory(rec.runner.get_model(), rec.rank, rec.world_size)
            inventory.observe(stack)
            record['versions'] = runtime_versions()
        except (ImportError, AttributeError, ValueError, TypeError, RuntimeError) as error:
            record['uncovered'].append('TP 模块清单不可用：' + str(error))
        yield
    if inventory is not None:
        record['calls'] = inventory.calls
        record['uncovered'].extend(inventory.uncovered)
    try:
        name = 'observed-rank0-inventory.json' if rec.world_size == 1 else 'observed-inventory.json'
        state.write(rec.folder / name, record)
    except OSError as error:
        frame['inventory_error'] = str(error)
