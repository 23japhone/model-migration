import os
import json
from pathlib import Path
import sys

root = Path(os.environ['L0_FIXTURE'])
if sys.argv[1] == 'inspect':
    entries = json.loads((root/'inspect.json').read_bytes())
    if os.environ.get('FIXTURE_MODE') == 'restart':
        entries[0]['State']['StartedAt'] = 'later'
    print(json.dumps(entries))
else:
    assert sys.argv[1:3] == ['exec','-i'] and 'a'*64 in sys.argv
    start = sys.argv.index('module-cpu') + 2
    argv = sys.argv[start:]
    if os.environ.get('FIXTURE_MODE') == 'corrupt':
        for path in (root/'target').rglob('*.pt'):
            path.write_bytes(b'damaged')
    env = os.environ.copy()
    env.pop('PYTHONPATH')
    os.execve(argv[0], argv, env)
