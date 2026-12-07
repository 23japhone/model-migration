"""单机 BF16 合并门控投影的融合舍入语义。"""


def gated(x):
    import torch
    gate, up = x.float().chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate) * up).to(x.dtype)
