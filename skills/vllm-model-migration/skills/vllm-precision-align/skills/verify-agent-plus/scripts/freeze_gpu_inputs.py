"""在首轮 EvalScope 环境中用原始模板渲染已选题，输出可离线复制的请求。"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "scripts"))
from precision.evidence import load, verify_files
from precision.inputs import canonical, checked_model_file
from precision.quality import gpu_generation
from precision.quality.budget import prompt_ids, tokenizer_settings
from precision.quality.runtime import tokenizer_files


def render(request):
    model = request['model']
    files = model['files']
    protocol = request['protocol']
    if canonical(files) != protocol['model_identity']:
        raise ValueError('模型文件清单与首轮协议身份不同')
    # tokenizer 会读取本地配置；核对这些资源，不在此加载模型权重。
    for name, digest in files.items():
        if name not in model['weight_files']:
            checked_model_file(Path(model['root']), name, digest)
    if not tokenizer_files(files):
        raise ValueError('缺少已绑定的 tokenizer 文件')
    settings = {'handoff': {'model': model}, 'service_snapshot': {'generation': request['server_generation']}}
    raw = {'generation_config': protocol['generation_config'], 'chat_template': protocol.get('prompt_config', {}).get('chat_template')}
    tokenizer, template, kwargs = tokenizer_settings(raw, settings)
    defaults = gpu_generation.defaults(request)
    card = request['model_card']
    cases = []
    for group in request['groups']:
        source = group['snapshot']
        verify_files({source['path']: source['sha256']})
        samples = load(source['path'])
        for case in group['selected']:
            ids = prompt_ids(samples[case['index']], tokenizer, template, kwargs)
            generation = gpu_generation.effective(protocol['generation_config'], defaults, len(ids),
                                                  card.get('max_model_len'), card.get('version'))
            cases.append({'subset': group['subset'], 'sample_id': case['sample_id'],
                          'prompt_token_ids': ids, 'generation_config': generation})
        verify_files({source['path']: source['sha256']})
    return {'format': 'gpu-token-collection-request-v1', 'quality_report_sha256': request['quality_report_sha256'],
            'model_identity': protocol['model_identity'], 'model_files': files, 'cases': cases}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    request = load(args.request)
    target = args.output.absolute()
    roots = (Path(__file__).resolve().parents[5], Path(request['model']['root']).resolve())
    if target.resolve() != target or any(target.is_relative_to(root) for root in roots):
        parser.error('GPU 请求须写入技能和模型以外的新文件')
    data = json.dumps(render(request), ensure_ascii=False, indent=2, allow_nan=False)
    with target.open('x', encoding='utf-8') as stream:
        stream.write(data + '\n')
