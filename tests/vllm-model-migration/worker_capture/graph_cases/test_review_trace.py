"""图查询接受语义复核部署，沿用原始 verify 的 worker 交接。"""
import json
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
VERIFY = ROOT / 'skills/vllm-model-migration/skills/vllm-migration-execute/skills/verify-agent/scripts'
sys.path.insert(0, str(VERIFY))
sys.path.insert(0, str(ROOT / 'skills/vllm-model-migration/scripts'))
from verification.evidence import read_bound, sha256, write_json
from verification.runtime.capture.aclgraph.trace import lookup
from migration_contracts.review import snapshot


class SemanticTrace(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        paths = {k:str(self.folder/k) for k in ('body','raw','cases','inputs','handoff')}
        for path in paths.values():
            Path(path).write_text('{}')
        response = dict(path=paths['body'], sha256=sha256(paths['body']), raw_path=paths['raw'], raw_sha256=sha256(paths['raw']))
        case = dict(id='chat', kind='chat', required=True, semantic='review_required', protocol='pass', response=response)
        Path(paths['cases']).write_text(json.dumps([case]))
        self.judgments = {'chat':dict(verdict='pass',reason='answer correct',response_sha256=response['sha256'])}
        self.raw = dict(schema_version='1.0', task_id='verify-agent', operation='verify', status='completed',
                        run_id='deploy', inputs={'cases':[case]}, evidence=paths, detailed_report={'cases':[case],
                        'handoff_sha256':sha256(paths['handoff'])}, conclusions={'semantic':'review_required',
                        **dict.fromkeys(('inputs','runtime','registration','workers','functional_protocol','lifecycle'),'pass')})
        self.origin = self.bound('verify.json',self.raw)
        self.review = dict(schema_version='1.0',task_id='verify-agent',operation='review',status='completed',
                           success=True, conclusions={**self.raw['conclusions'],'semantic':'pass'},
                           inputs={'source':self.origin,'cases':self.judgments},evidence={**paths,'source':self.origin['path']},
                           detailed_report={'review':self.judgments,'source_sha256':self.origin['sha256'],
                                            'evidence_binding':snapshot(self.raw,self.judgments)})

    def bound(self, name, data):
        path = self.folder/name
        write_json(path,data)
        return {'path':str(path),'sha256':sha256(path)}

    def test_public_lookup_preserves_review_and_validates_original(self):
        review = self.bound('review.json',self.review)
        request = {'operation':'graph-trace','source':review,'response_id':'chat-test'}
        prep = {'graph':True,'config':{'path':str(self.folder/'config')},'expected_ranks':1}
        with patch('verification.runtime.capture.session.deployment', return_value=({}, {}, prep)) as service, \
             patch('verification.runtime.capture.session.live'), \
             patch('verification.runtime.capture.session.probe_directory', return_value=self.folder), \
             patch('verification.runtime.capture.generation.token_prediction.check_scheduling'), \
             patch('verification.runtime.capture.aclgraph.trace.read_trace',return_value={
                    'status':'completed','output_ids':[3],'requested_mode':'FULL','response_id':'chat-test',
                    'tp_size':1,'forwards':[{'ranks':[{'rank':0,'mode':'FULL','replays':[{'ordinal':1}]}]}]}):
            code, result = lookup(request,self.folder)
            self.assertEqual(code,0,result)
            service.assert_called_once_with(self.origin)
            self.assertEqual(read_bound(result['graph_trace'])['deployment'],review)
            self.assertEqual(read_bound(result['graph_observation'])['status'],'verified')

    def test_invalid_review_or_changed_raw_evidence_blocks_before_worker_check(self):
        from copy import deepcopy
        for mutation in (('status','blocked'),('success',False),('conclusions',{'semantic':'fail'})):
            review = deepcopy(self.review)
            review[mutation[0]] = mutation[1]
            self.check_blocked(review)
        mismatched = deepcopy(self.review)
        mismatched['detailed_report']['source_sha256'] = 'f'*64
        self.check_blocked(mismatched)
        Path(self.raw['evidence']['raw']).write_text('changed')
        self.check_blocked(self.review)

    def check_blocked(self, review):
        request = {'operation':'graph-trace','source':self.bound('review.json',review),'response_id':'chat-test'}
        with patch('verification.runtime.capture.session.deployment') as service:
            self.assertEqual(lookup(request,self.folder)[0],3)
            service.assert_not_called()
