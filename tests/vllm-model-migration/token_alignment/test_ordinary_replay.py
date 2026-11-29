"""普通子集各自冻结部署、原始输入与评价条件，同名题号不能串用。"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ALIGN = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration/skills/vllm-precision-align'
sys.path.insert(0, str(ALIGN/'scripts'))
sys.path.insert(0, str(ALIGN/'skills/verify-agent-plus/scripts'))
from alignment.evidence import bound, ref, write
from token_stage import frozen, measurement
from token_stage.native import NativeScores
from token_stage.selection import select_rows
from precision.token_run.run import replay_measurement


class OrdinaryReplay(unittest.TestCase):
    def store(self, name, value):
        path = self.root/name
        write(path, value)
        return ref(path)

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.receipts, self.specs, self.static = {}, {}, {}
        for subset in ('a', 'b'):
            proto = {'dataset':'exam', 'model_identity':'same-model', 'subsets':[subset],
                     'generation_config': {'seed':len(self.receipts)}}
            inputs = {'deployment': {'path':'/model', 'sha256':'f'*64}, 'evaluator': {'python':sys.executable}}
            self.specs[subset] = {'schema_version':'1.0', 'protocol':proto, 'measurement':inputs}
            self.static[subset] = {'server_generation': {'seed':len(self.receipts)}}
            sample = self.store(subset+'-snapshot.json', {'sample': subset})
            task = {'subset':subset, 'sample_snapshot':sample, 'sample_ids':[0]}
            details = {'context_validation':'pass', 'conditions':{'server_generation':self.static[subset]},
                       'tasks':[task], 'files':{sample['path']:sample['sha256']}}
            self.receipts[subset] = self.store(subset+'.json', {'task_id':'verify-agent-plus', 'operation':'run',
                                              'status':'completed', 'inputs':inputs, 'detailed_report': details})
        projected = self.store('projected.json', {'hardware':'npu','format':'task-quality-native-v1',
                              'ordinary_sources':self.receipts, 'protocol':{'dataset':'exam','subsets':['a','b']}})
        self.refs = {'measurement':projected, 'ordinary_sources':self.receipts,
            'verification':self.store('verified.json', {'task_id':'verify-agent-plus','operation':'quality-analyze',
                'status':'completed','conclusions':{'evaluation_validity':'pass'}, 'inputs':{'ordinary_sources': self.receipts},
                'detailed_report':{'hardware':'npu','ordinary_sources':self.receipts, 'native_requests':self.specs,
                                   'stable_samples':{'a':[17],'b':[17]}, 'static_by_subset':self.static},
                'evidence':{'quality_evidence':projected}})}
        self.quality = {'baseline':{'dataset':'exam'}, 'evidence':self.refs}
        self.quality_ref = self.store('quality.json', self.quality)
        self.native = NativeScores(self.quality, True)
        self.selection = {'cases':[{'subset': s, 'sample_id':17} for s in 'ab']}
        self.request = {'quality_report':self.quality_ref}

    def test_merge_gpu_request_uses_the_original_subset_configuration(self):
        def render(args, _timeout, child, _label):
            data = json.loads((child/'render-gpu-inputs.json').read_text())
            group, = data['groups']
            subset = group['subset']
            self.assertEqual(data['protocol'], self.specs[subset]['protocol'])
            self.assertEqual(group['selected'], [{'sample_id':17,'index':0}])
            self.assertEqual(data['server_generation'], self.static[subset])
            path = Path(args[args.index('--output') + 1])
            write(path, {'format':'gpu-token-collection-request-v1', 'model_identity':'same-model', 'model_files':{},
                         'quality_report_sha256':self.quality_ref['sha256'], 'cases':[{'subset':subset, 'sample_id':17}]})
            return 0, ''
        with patch('token_stage.cpu_model.model_binding', return_value={}), patch.object(frozen, 'call', side_effect=render):
            offer = frozen.offer(self.root, self.request, self.quality, self.selection, self.native)
        self.assertEqual(bound(offer['gpu_request'])['cases'], self.selection['cases'])

    def test_only_requested_subset_can_supply_the_npu_replay_configuration(self):
        seen = []
        def run(request, _directory, _run_id):
            rows = bound(request['selection'])['cases']
            subset = rows[0]['subset']
            first = replay_measurement(self.quality, request, rows)
            self.assertEqual(first['static_conditions'], self.static[subset])
            seen.append(subset)
            return {'status':'completed'}
        indexed = {('gpu',(s,17)):{'record':'imported'} for s in 'ab'}
        with patch.object(measurement, 'run_measurement', side_effect=run):
            result = measurement.collect_measurements(self.request, self.selection, self.store('selection.json', self.selection),
                        indexed, self.root, 'run', self.native, self.quality)
        self.assertEqual(seen, ['a','b'])
        self.assertEqual([item['subset'] for item in result], seen)
        with self.assertRaises(ValueError):
            replay_measurement(self.quality, {'native_request':self.specs['a']}, [self.selection['cases'][1]])

    def test_frozen_roster_and_confirmed_individual_failures_limit_selection(self):
        sample = lambda identifier, state: {'subset':'a','sample_id':identifier,'gpu_score':1, 'npu_score':0.99,
                                            'precision_target':state}
        row = {'subset':'a', 'metric':'metric', 'direction':'higher',
               'sample_comparison':{'status':'completed', 'items':[sample(17,'fail'), sample(13,'pass')]}}
        selected = select_rows([row], self.native, self.quality_ref, 'exam')
        self.assertEqual([r['sample_id'] for r in selected['cases']], [17])
        row['sample_comparison']['items'] = [sample(18,'fail')]
        invalid = select_rows([row], self.native, self.quality_ref, 'exam')
        self.assertFalse(invalid['cases'])
        self.assertIn('冻结名册', invalid['pending_scopes'][0]['reason'])
