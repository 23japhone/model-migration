"""按实际方法契约挂接运行进程，记录真实加载的实现。"""
from importlib.machinery import PathFinder
import sys

from . import engine, frontend, parallel, state, worker
from .bindings import capabilities as caps


def install(role, module, cls):
    if role == caps.INPUT:
        engine.input_processor(cls)
    elif role == caps.SCHEDULER:
        if not (state.root() / 'quant-only.json').is_file():
            engine.scheduler(cls)
        if state.tracing_requests():
            from .aclgraph.trace_events import install_scheduler
            install_scheduler(cls)
        if (state.root() / 'async-batch.json').is_file():
            from .async_batch.retire import watch_aborts
            watch_aborts(cls)
    elif role == caps.RUNNER:
        graph = (state.root() / 'graph.json').is_file()
        if not (state.root() / 'quant-only.json').is_file():
            worker.install(cls, graph=graph)
        if (state.root() / 'quantization.json').is_file():
            from .quantization import worker as quant_worker
            quant_worker.install(cls)
        if (state.root() / 'async-batch.json').is_file():
            from .async_batch import bindings
            bindings.install(cls)
        if graph:
            from .aclgraph.hooks import install_calibration
            install_calibration(cls)
    elif role == caps.EXECUTOR:
        parallel.executor(cls)
    elif role == caps.CORE:
        from .async_batch import engine as async_engine
        async_engine.install(cls, asynchronous=(state.root() / 'async-batch.json').is_file())
    elif role == caps.GRAPH:
        from .aclgraph import hooks
        hooks.install(module, cls)
        if (state.root() / 'quantization.json').is_file():
            from .quantization import capture
            capture.install(module.torch.npu.NPUGraph)
    else:
        frontend.install(cls, caps.EVENTS[role][1][0])


def attach(module, role=None):
    role = role or module.__name__
    try:
        cls = caps.owner(module, role)
        identity = caps.hook_record(module, role, cls)
        previous = vars(cls).get('_verify_capture_hook')
        if previous == identity:
            return
        if previous is not None:
            raise ValueError('已安装挂点的来源发生变化 ' + role)
        owners = (cls, module.torch.npu.NPUGraph) if role == caps.GRAPH else (cls,)
        with caps.installation(*owners):
            install(role, module, cls)
            path = state.root() / ('hook-' + role + '.json')
            try:
                state.publish(path, identity)
            except FileExistsError:
                if state.read(path) != identity:
                    raise ValueError('多个不同实现争用同一个采集身份 ' + role) from None
            cls._verify_capture_hook = identity
    except Exception as error:
        if role in (caps.CHAT, caps.TEXT) or (role == caps.CORE and not (state.root() / 'async-batch.json').is_file()):
            state.write(state.root() / ('unavailable-' + role + '.json'), {'error': str(error)})
        else:
            state.fail(state.root(), error)


class Hooks:
    def __init__(self):
        self.roles = caps.enabled(state.root())

    def imported(self, module):
        name = module.__name__
        role = caps.role_for(name, self.roles)
        if role is None:
            for observed in caps.discover(module, self.roles):
                attach(module, observed)
        elif name == role or caps.EVENTS[role][0] in vars(module):
            attach(module, role)
        else:
            attach_candidate(module, role)

    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith(('vllm.', 'vllm_ascend.')):
            return None
        spec = PathFinder.find_spec(fullname, path)
        if not spec or not spec.origin or not spec.origin.endswith(('.py', '.pyc')):
            return None
        execute = spec.loader.exec_module
        def run(module):
            execute(module)
            self.imported(module)
        spec.loader.exec_module = run
        return spec


def attach_candidate(module, role):
    try:
        caps.implementation(module, role)
    except ValueError:
        return
    attach(module, role)


def enable():
    if any(isinstance(entry, Hooks) for entry in sys.meta_path):
        return
    hooks = Hooks()
    index = sys.meta_path.index(PathFinder) if PathFinder in sys.meta_path else len(sys.meta_path)
    sys.meta_path.insert(index, hooks)
    for name, module in list(sys.modules.items()):
        if name.startswith(('vllm.', 'vllm_ascend.')) and module is not None:
            hooks.imported(module)
