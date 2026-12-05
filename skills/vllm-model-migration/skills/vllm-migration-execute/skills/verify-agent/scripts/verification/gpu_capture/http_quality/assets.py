"""限定允许省略的发布附属文件，保留 GPU 模型执行所需原件。"""
from hashlib import sha256
import re

# 已核实的两份 ModelScope 文件只声明框架和任务；同名文件可能携带其他配置。
METADATA_DIGESTS = {
    sha256(b'{"framework":"Pytorch","task":"text-generation"}').hexdigest(),
    sha256(b'{"framework":"Pytorch","task":"image-text-to-text"}').hexdigest(),
}


def ancillary(name, digest, indexed_safetensors):
    if name == 'README.md':
        return True
    if name == 'configuration.json':
        return digest in METADATA_DIGESTS
    return indexed_safetensors and re.fullmatch(r'original/consolidated\.[0-9]{2}\.pth', name) is not None


def validate_runtime_files(declared, actual):
    if not actual or any(declared.get(k) != v for k, v in actual.items()):
        raise ValueError('当前模型文件必须逐项匹配原样本的文件名和摘要')
    indexed = 'model.safetensors.index.json' in actual and any(name.endswith('.safetensors') for name in actual)
    omissions = sorted(name for name in declared.keys()-actual.keys() if not ancillary(name, declared[name], indexed))
    if omissions:
        raise ValueError('GPU 清单缺少执行所需或用途未知的原模型文件：' + ', '.join(omissions))
