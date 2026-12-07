"""按线程和运行实例记录动态父子调用。"""
from threading import get_ident


class Calls:
    def __init__(self):
        self.active = {}

    def enter(self, name, module, ordinal):
        stack = self.active.setdefault(get_ident(), [])
        relation = {}
        if stack:
            _, parent, parent_ordinal = stack[-1]
            role = edge(parent, module)
            relation = {'parent': parent_ordinal, 'role': role}
        stack.append((name, module, ordinal))
        return relation

    def leave(self, name):
        stack = self.active.get(get_ident(), [])
        if stack and stack[-1][0] == name:
            stack.pop()


def edge(parent, child):
    for name, value in parent._modules.items():
        if value is child:
            return name
        if name == 'layers':
            for index, layer in getattr(value, '_modules', {}).items():
                if index.isdecimal() and layer is child:
                    return 'layers.' + index
    return None
